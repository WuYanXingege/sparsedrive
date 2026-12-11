"""Evaluate three locked checkpoints on the preregistered H1 recording holdout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from reproduction.pnp_diagnosis_manifest import artifact
from reproduction.run_pnp_result_diagnosis import read, write, OFFICIAL_SHA

BASE = "aafe80c0c301aaf6f104dfb79945cddc95009515"
REPORT = Path("docs/research/pnp_recording_holdout_v1")
WORK = Path("work_dirs/pnp_recording_holdout_v1")
ASSETS = Path("../reproduction_assets/pnp_recording_holdout_v1")
LOCK = REPORT/"holdout_manifest.json"
CONFIG = Path("projects/configs/pnp_recording_holdout/h1.py")
PREVIOUS = Path("docs/research/pnp_state_protocol_v1/experiment_manifest.json")
ARMS = {"A0_H1": "A0_SCENE", "A384_S0_H1": "A384_S0_SCENE", "A384_S1_H1": "A384_S1_SCENE"}
SCOPE = "RECORDING_HOLDOUT_RESULTS"
TEMPORAL_BANKS = {"head.det_head.instance_bank", "head.map_head.instance_bank",
                  "head.motion_plan_head.instance_queue"}
DN_SAMPLERS = {"head.det_head.sampler", "head.map_head.sampler"}


def git_bytes(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"])


def sources():
    runs = json.loads(git_bytes(BASE, PREVIOUS))["runs"]
    selected = {n: {k:runs[old][k] for k in ("source_checkpoint","training_seed","inference_rng_seed")}
                for n,old in ARMS.items()}
    if selected["A0_H1"]["source_checkpoint"]["sha256"] != OFFICIAL_SHA:
        raise ValueError("Unexpected official weight digest")
    return selected


def freeze_models():
    records = sources()
    for entry in records.values():
        expected = entry["source_checkpoint"]
        if artifact(expected["path"]) != expected:
            raise ValueError(f"Local checkpoint differs from frozen source {expected['path']}")
    write(REPORT/"model_lock.json",dict(base=BASE,models=records,config=artifact(CONFIG),
        role="frozen inference only",bn="unchanged checkpoint buffers",primary_metric="(car_EPA + pedestrian_EPA)/2",
        deltas=list(ARMS)[1:],reference="A0_H1"))


def preregistration():
    if not LOCK.exists() or read(LOCK).get("status")!="DATA_ACCEPTED":
        raise ValueError("H1 data acceptance is required before any model run")
    frozen_paths=[LOCK,REPORT/"model_lock.json",CONFIG,Path("reproduction/h1_stats.py"),
                  Path("scripts/eval_nuscenes_keyframe_subset.py"),Path("reproduction/run_h1.py")]
    commits=subprocess.check_output(["git","rev-list","--reverse",BASE+"..HEAD","--",str(LOCK)],text=True).splitlines()
    for commit in commits:
        if all(git_bytes(commit,path)==path.read_bytes() for path in frozen_paths):
            previous=git_bytes(commit,REPORT/"protocol.md")
            if (REPORT/"protocol.md").read_bytes().startswith(previous):
                return commit
    raise ValueError("The accepted H1 data, model lock, protocol and evaluation code must be committed before inference")


def validate(name,stage):
    h=read(LOCK)
    val=h["splits"]["val"]
    base=WORK/name
    outcome=read(base/stage/"subset_provenance.json")
    ck=sources()[name]
    if (outcome["scope"]!=SCOPE or outcome["sample_count"]!=val["sample_count"]
            or outcome["infos_sha256"]!=val["infos_sha256"] or outcome["scene_count"]!=val["scene_count"]
            or outcome["checkpoint_sha256"]!=ck["source_checkpoint"]["sha256"]
            or outcome["seed"]!=ck["inference_rng_seed"] or Path(outcome["config"])!=CONFIG.resolve()
            or not outcome.get("predictions_sha256")):
        raise ValueError(f"{name}: provenance differs from lock")
    trace=read(base/"inference/actual_sample_order.json")
    tokens=trace["tokens"]
    digest=hashlib.sha256("\n".join(tokens).encode()).hexdigest()
    scene=read(base/"inference/scene_audit.json")
    scene_for={t:s["token"] for s in val["scenes"] for t in s["sample_tokens"]}
    expected=[(i,t,scene_for[t]) for i,t in enumerate(tokens) if not i or scene_for[t]!=scene_for[tokens[i-1]]]
    events=scene["events"]
    if (digest!=h["sample_sequence_sha256"] or digest != trace["sequence_sha256"]
            or scene["frames"]!=val["sample_count"] or scene["scene_count"]!=val["scene_count"]
            or len(tokens)!=len(set(tokens)) or len(tokens)!=val["sample_count"]
            or set(tokens)!=set(scene_for) or scene["switches"]!=val["scene_count"]-1 or scene["policy"]!="scene_reset"
            or scene["sequence_sha256"]!=digest or len(expected)!=val["scene_count"]
            or [(e["frame_index"],e["sample_token"],e["scene_token"]) for e in events]!=expected
            or set(scene["component_resets"]) != TEMPORAL_BANKS
            or set(scene["temporal_dn"]) != DN_SAMPLERS
            or not all(set(e["empty_fields_after"]) == TEMPORAL_BANKS | DN_SAMPLERS
                       and all(fields and all(fields.values()) for fields in e["empty_fields_after"].values())
                       for e in events)
            or (base/"inference/bn_audit.json").exists()):
        raise ValueError(f"{name}: invalid input sequence or runtime-state protocol")
    if stage=="inference" and artifact(base/stage/"predictions.pkl")["sha256"]!=outcome["predictions_sha256"]:
        raise ValueError(f"{name}: frozen prediction artifact does not match its receipt")
    if stage=="evaluation":
        score=read(base/"evaluation/metrics.json")
        if (not score["metrics"] or score["predictions_sha256"]!=read(base/"inference/subset_provenance.json")["predictions_sha256"]
                or list(read(base/"evaluation/results_nusc.json")["results"])!=tokens):
            raise ValueError(f"{name}: native scores not linked to the delivered predictions")
    return outcome


def run_one(name,stage,commit):
    root=WORK/name
    root.mkdir(parents=True,exist_ok=True)
    marker=root/(stage+"_run.json")
    lock=WORK/"one_gpu.lock" if stage=="inference" else root/"evaluation.lock"
    with lock.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if marker.is_file():
            if read(marker)["preregistration"]!=commit:
                raise ValueError(f"Different preregistration in {marker}")
            validate(name,stage)
            return
        directory=root/stage
        started=root/(stage+"_started.json")
        if directory.exists():
            successful_artifact=directory/("predictions.pkl" if stage=="inference" else "metrics.json")
            if successful_artifact.is_file() and started.is_file():
                # An interrupted parent can lose its final run receipt after the child finished.
                # Adopt only a self-consistent result and never redo a completed model forward.
                validate(name,stage)
                record=read(started)
                if record["preregistration"]!=commit:
                    raise ValueError(f"Cannot adopt an output from another preregistration in {directory}")
                finished=datetime.fromtimestamp(max((directory/"subset_provenance.json").stat().st_mtime,
                                                    successful_artifact.stat().st_mtime),timezone.utc)
                record.update(exit_code=0,elapsed_s=(finished-datetime.fromisoformat(record["started_utc"])).total_seconds(),
                              finished_utc=finished.isoformat(),recovered_receipt=True,
                              recovery_evidence="Validated completed files; finish time from last artifact mtime",
                              free_bytes_after=shutil.disk_usage(".").free)
                write(marker,record)
                return
            if not list(root.glob(stage+"_failed_*.json")):
                raise RuntimeError(f"Inspect interrupted stage {directory} before retry")
            attempt=root/"attempts"/f"{stage}_{time.time_ns()}"
            attempt.mkdir(parents=True)
            directory.rename(attempt/stage)
            for previous in (root/(stage+".console.log"),started):
                if previous.exists():
                    previous.rename(attempt/previous.name)
        h=read(LOCK)
        model=sources()[name]
        checkpoint=model["source_checkpoint"]
        if stage=="evaluation":
            validate(name,"inference")
        # At most one additional formatted score and one prediction can be in progress.
        initial=read(WORK/"start.json")
        floor=max(initial["free_floor_bytes"], initial["first_free_bytes"]-initial["disk_limit_bytes"])
        if shutil.disk_usage(".").free < floor+800*2**20:
            raise RuntimeError("Insufficient disk headroom for the current scoring/inference stages")
        args=[sys.executable,"scripts/eval_nuscenes_keyframe_subset.py",str(CONFIG),checkpoint["path"],
              "--manifest",str(LOCK),"--dataset-root",str(h["dataset_root"]),"--val-infos",str(h["val_infos"]),
              "--seed",str(model["inference_rng_seed"]),"--strict-checkpoint",
              "--trusted-checkpoint-sha256",checkpoint["sha256"],"--work-dir",str(root/stage)]
        env=dict(os.environ,PYTHONPATH=str(Path.cwd()),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                 MKL_NUM_THREADS="1",OPENCV_FOR_THREADS_NUM="1",MPLCONFIGDIR=str(Path(".build/matplotlib").resolve()))
        if stage=="inference":
            args.append("--inference-only")
            env["SPARSEDRIVE_EVAL_TOKEN_TRACE"]=str((root/"inference/actual_sample_order.json").resolve())
        else:
            args+=["--predictions",str(root/"inference/predictions.pkl")]
            env["CUDA_VISIBLE_DEVICES"]=""
        start=time.monotonic()
        record=dict(argv=args,preregistration=commit,started_utc=datetime.now(timezone.utc).isoformat(),
                    free_bytes_before=shutil.disk_usage(".").free)
        write(started,record)
        with (root/(stage+".console.log")).open("w") as log:
            status=subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        record.update(exit_code=status,elapsed_s=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat(),
                      free_bytes_after=shutil.disk_usage(".").free)
        if status:
            write(root/f"{stage}_failed_{time.time_ns()}.json",record)
            raise RuntimeError(f"{name}/{stage} failed: see {root/stage/'eval.log'}")
        validate(name,stage)
        write(marker,record)
        print(name,stage,"complete",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("models","suite","inference","evaluation","analysis"),default="suite")
    p.add_argument("--model",choices=ARMS)
    a=p.parse_args()
    if a.stage=="models":
        freeze_models()
        return
    commit=preregistration()
    if a.stage in ("inference","evaluation"):
        if not a.model:
            p.error("--model is required for a single stage")
        run_one(a.model,a.stage,commit)
        return
    if a.model:
        p.error("--model applies only to a single stage")
    if a.stage=="suite":
        with ThreadPoolExecutor(max_workers=1) as pool:
            jobs=[]
            for n in ARMS:
                run_one(n,"inference",commit)
                jobs.append(pool.submit(run_one,n,"evaluation",commit))
            for job in jobs: job.result()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MPLCONFIGDIR=str(Path(".build/matplotlib").resolve()))
    analysis_start=time.monotonic()
    analysis_utc=datetime.now(timezone.utc).isoformat()
    subprocess.run([sys.executable,"-m","reproduction.h1_stats"],env=env,check=True)
    write(WORK/"analysis_run.json",dict(preregistration=commit,started_utc=analysis_utc,
          finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_s=time.monotonic()-analysis_start))


if __name__=="__main__":
    main()
