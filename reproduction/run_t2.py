"""Run the one smoke check, two T2 seeds and four final evaluations with recoverable receipts."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from reproduction.t2_select import ROOT, REPORT, WORK, BASE
from reproduction.h1_fetch import read_changing_json as read
from reproduction.checkpoints import sha256 as digest
from reproduction.pnp_diagnosis_manifest import artifact

CONFIG=Path("projects/configs/pnp_expanded_training/train.py")
PYTHON=str(Path(".venv/bin/python").resolve())


def write(path,record):
    path.write_text(json.dumps(record,indent=2)+"\n")


def execute(command,log,context=None):
    started=datetime.now(timezone.utc).isoformat()
    begin=time.monotonic()
    env=dict(os.environ,PYTHONPATH=str(Path.cwd()),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1",OPENCV_FOR_THREADS_NUM="1",MPLCONFIGDIR=str(Path(".build/matplotlib").resolve()))
    with log.open("w") as stream:
        result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
    record=dict(argv=command,started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_s=time.monotonic()-begin,returncode=result.returncode,log=artifact(log))
    record.update(context or {})
    write(log.with_suffix(".run.json"),record)
    if result.returncode:
        raise RuntimeError(f"Failed stage, inspect {log}")
    return record


def train(seed,smoke=False):
    directory=WORK/("smoke" if smoke else f"seed{seed}")
    directory.mkdir(exist_ok=True)
    completed=directory/"completed.json"
    if completed.exists():
        return read(completed)
    frozen=read(WORK/"protocol_freeze.json")
    for entry in (frozen["dataset"],frozen["configuration"]):
        assert digest(entry["path"])==entry["sha256"]
    config="projects/configs/pnp_expanded_training/smoke.py" if smoke else str(CONFIG)
    command=[PYTHON,"-u","-m","torch.distributed.run","--standalone","--nproc-per-node=1",
             "tools/train.py",config,"--launcher","pytorch","--deterministic","--seed",str(seed),
             "--no-validate","--work-dir",str(directory)]
    checkpoint=directory/"latest_checkpoint.json"
    resume_record=read(checkpoint) if checkpoint.exists() else None
    if resume_record:
        assert digest(resume_record["path"])==resume_record["sha256"]
        command+=["--resume-from",resume_record["path"]]
    attempt=len(list(directory.glob("train-*.run.json")))
    record=execute(command,directory/f"train-{attempt}.log",
                   context=dict(seed=seed,smoke=smoke,resume_checkpoint=resume_record,
                                configuration=artifact(config),protocol_freeze=frozen))
    audit=read(directory/"training_state_audit.json")
    expected=192 if smoke else 40320
    assert audit["state"]["micro_iters"]==expected
    assert audit["state"]["optimizer_attempts"]==expected//48
    assert audit["state"]["successful_updates"]>0
    assert audit["motion_gradient"] and audit["pretrained_backbone_bn_running_statistics_unchanged"]
    record.update(actual_microsteps=expected,state_audit=artifact(directory/"training_state_audit.json"),
                  actual_successful_updates=audit["state"]["successful_updates"],
                  amp_skipped_updates=audit["state"]["optimizer_attempts"]-audit["state"]["successful_updates"],
                  checkpoint=None if smoke else read(checkpoint))
    write(completed,record)
    print("T2 completed",directory,flush=True)
    return record


def evaluate(seed,split,checkpoint):
    directory=WORK/f"seed{seed}"/split
    directory.mkdir(exist_ok=True)
    if split=="S1":
        manifest="docs/research/eb_pnp_v1/dataset_manifest.json"
        data_root="../reproduction_assets/trainval06_eb_pnp_s1/nuscenes"
        infos="../reproduction_assets/trainval06_eb_pnp_s1/infos/nuscenes_infos_val.pkl"
        selector=["--stage","S1"]
    else:
        manifest="docs/research/pnp_recording_holdout_v1/holdout_manifest.json"
        data_root="../reproduction_assets/pnp_recording_holdout_v1/nuscenes"
        infos="../reproduction_assets/pnp_recording_holdout_v1/infos/nuscenes_infos_val.pkl"
        selector=[]
    args=[PYTHON,"scripts/eval_nuscenes_keyframe_subset.py",str(CONFIG),checkpoint["path"],
          "--manifest",manifest,*selector,"--dataset-root",data_root,"--val-infos",infos,
          "--seed",str(seed),"--strict-checkpoint","--trusted-checkpoint-sha256",checkpoint["sha256"]]
    for stage in ("inference","evaluation"):
        marker=directory/(stage+"_completed.json")
        if marker.exists():
            continue
        target=directory/stage
        if target.exists():
            raise RuntimeError(f"Inspect interrupted output before resuming {target}")
        budget=read(WORK/"start.json")
        floor=max(budget["free_floor_bytes"],budget["first_free_bytes"]-budget["disk_limit_bytes"])
        reserve=(400 if stage=="inference" else 160)*2**20
        if shutil.disk_usage(".").free-reserve<floor:
            raise RuntimeError(f"Insufficient T2 disk headroom for {seed}/{split}/{stage}")
        command=args+["--work-dir",str(target)]
        if stage=="inference":
            command+=["--inference-only"]
            os.environ["SPARSEDRIVE_EVAL_TOKEN_TRACE"]=str((target/"actual_sample_order.json").resolve())
        else:
            command+=["--predictions",str(directory/"inference/predictions.pkl")]
            os.environ.pop("SPARSEDRIVE_EVAL_TOKEN_TRACE",None)
            os.environ["CUDA_VISIBLE_DEVICES"]=""
        record=execute(command,directory/(stage+".console.log"))
        os.environ.pop("CUDA_VISIBLE_DEVICES",None)
        write(marker,record)
        print("T2 completed",seed,split,stage,flush=True)


def main():
    manifest=REPORT/"dataset_manifest.json"
    while read(manifest).get("status")!="DATA_ACCEPTED":
        time.sleep(15)
    accepted=read(manifest)
    assert subprocess.check_output(["git","branch","--show-current"],text=True).strip()=="research/pnp-expanded-training-v1"
    assert subprocess.check_output(["git","merge-base",BASE,"HEAD"],text=True).strip()==BASE
    assert accepted["sample_count"]==4034 and accepted["scene_count"]==100
    assert digest(accepted["train_infos"])==accepted["train_infos_sha256"]
    frozen=WORK/"protocol_freeze.json"
    if not frozen.exists():
        paths=[*sorted(Path("reproduction").glob("t2_*.py")),Path("reproduction/run_t2.py"),
               *sorted(Path("projects/configs/pnp_expanded_training").glob("*.py")),
               *sorted(REPORT.glob("*")),Path("reproduction/h1_fetch.py")]
        subprocess.run(["git","add","--",*map(str,paths)],check=True)
        subprocess.run(["git","diff","--cached","--check"],check=True)
        subprocess.run(["git","commit","-m","Freeze recording-isolated T2 data and original Stage-1 initialized training protocol"],check=True)
        write(frozen,dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            dataset=artifact(manifest),configuration=artifact(CONFIG)))
    train(0,smoke=True)
    for seed in (0,1):
        train(seed)
    for split in ("S1","H1"):
        for seed in (0,1):
            evaluate(seed,split,read(WORK/f"seed{seed}/completed.json")["checkpoint"])
    subprocess.run([PYTHON,"-m","reproduction.t2_results"],check=True)


if __name__=="__main__":
    main()
