"""Reproduce the frozen S1 diagnosis from the SparseDrive repository root."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

WORK = Path("work_dirs/pnp_result_diagnosis_v1")
OFFICIAL = WORK / "official"
REPORT = Path("docs/research/pnp_result_diagnosis_v1")
ASSETS = Path("../reproduction_assets/trainval06_eb_pnp_s1")
CHECKPOINT = Path("ckpt/sparsedrive_stage2.pth")
OFFICIAL_SHA = "a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad"
BASE = "5d9066cae37b3ad57fb0251fc34600828ef93935"
INFERENCE = OFFICIAL / "inference"
EVALUATION = OFFICIAL / "evaluation"
TRACE = INFERENCE / "actual_sample_order.json"
PREDICTIONS = INFERENCE / "predictions.pkl"
CONFIG = "projects/configs/pnp_joint_refinement/a_long.py"
SELECTION = "docs/research/eb_pnp_v1/dataset_manifest.json"
JOINT = Path("docs/research/pnp_joint_refinement_v1/experiment_manifest.json")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def official_command(stage):
    args = [sys.executable, "scripts/eval_nuscenes_keyframe_subset.py", CONFIG, str(CHECKPOINT),
            "--manifest", SELECTION, "--stage", "S1", "--dataset-root", str(ASSETS / "nuscenes"),
            "--val-infos", str(ASSETS / "infos/nuscenes_infos_val.pkl"), "--seed", "0",
            "--strict-checkpoint", "--trusted-checkpoint-sha256", OFFICIAL_SHA]
    if stage == "inference":
        return args + ["--work-dir", str(INFERENCE), "--inference-only"]
    return args + ["--work-dir", str(EVALUATION), "--predictions", str(PREDICTIONS)]


def validate_order():
    import hashlib

    trace = read(TRACE)
    digest = hashlib.sha256("\n".join(trace["tokens"]).encode()).hexdigest()
    frozen = read(JOINT)["runs"]
    previous = [r["scored_sample_sequence_sha256"] for seed in frozen.values() for r in seed.values()]
    if (len(previous) != 6 or set(previous) != {digest} or trace["sequence_sha256"] != digest
            or len(trace["tokens"]) != 765 or len(set(trace["tokens"])) != 765):
        raise ValueError("Delivered token sequence differs from the six frozen runs")
    return digest


def record_hardware():
    output = WORK / "hardware.json"
    if output.is_file():
        return
    query = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]
    record = dict(os=platform.platform(), sampled_at=datetime.now(timezone.utc).isoformat())
    record["cpu"] = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name"))
    record["ram_kib"] = {line.split(":")[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith(("MemTotal:", "MemAvailable:"))}
    hardware = subprocess.check_output(query, text=True).strip().splitlines()[0]
    name, driver, total = hardware.split(", ")
    write(output, dict(record, gpu=name, driver=driver, gpu_total_mib=int(total), gpu_source=" ".join(query)))


def initialize():
    if not (WORK / "initial_resources.json").exists():
        free = shutil.disk_usage(".").free
        if free < 14 * 2**30:
            raise RuntimeError("Insufficient disk space for outputs and 12 GiB reserve")
        # Limit discovery to previous local evaluation directories and their provenance.
        audits = [p for p in Path("work_dirs").rglob("subset_provenance.json")
                  if WORK not in p.parents]
        records = [(p, read(p)) for p in sorted(audits)]
        unsigned = sorted(str(p) for p in Path("work_dirs").rglob("predictions.pkl")
                          if WORK not in p.parents and not (p.parent / "subset_provenance.json").exists())
        matches = [str(p) for p, d in records if d.get("sample_count") == 765 and
                   d.get("checkpoint_sha256") == OFFICIAL_SHA and (p.parent / "predictions.pkl").exists()]
        if matches:
            raise RuntimeError(f"Verify matching existing official predictions before inference: {matches}")
        OFFICIAL.mkdir(parents=True, exist_ok=True)
        write(WORK / "initial_resources.json", dict(free_bytes=free,
              utc=datetime.now(timezone.utc).isoformat(), existing_provenance_files=len(records),
              count_s1=sum(d.get("sample_count") == 765 for _, d in records),
              matching_official_s1_predictions=matches, other_prediction_paths=unsigned))


def evaluate(stage):
    marker = OFFICIAL / (stage + "_run.json")
    if marker.exists():
        if stage == "inference":
            validate_order()
        return
    destination = INFERENCE if stage == "inference" else EVALUATION
    if destination.exists():
        raise RuntimeError(f"Inspect incomplete {destination} before any retry")
    if stage == "inference":
        record_hardware()
    cmd = official_command(stage)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="1", PYTHONPATH=str(Path.cwd()),
               MPLCONFIGDIR=str(Path(".build/matplotlib").resolve()))
    if stage == "inference":
        env["SPARSEDRIVE_EVAL_TOKEN_TRACE"] = str(TRACE.resolve())
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    with (OFFICIAL / (stage + ".console.log")).open("w", buffering=1) as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter() - start
    write(marker, dict(argv=cmd, start_utc=started, elapsed_wall_s=elapsed,
                       finished_utc=datetime.now(timezone.utc).isoformat()))
    if stage == "inference":
        validate_order()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "inference", "evaluation", "analysis"], default="all")
    stage = parser.parse_args().stage
    if not JOINT.is_file():
        parser.error("Run from the SparseDrive repository root")
    if stage != "analysis":
        initialize()
        if stage in ("all", "inference"):
            evaluate("inference")
        if stage in ("all", "evaluation"):
            validate_order()
            evaluate("evaluation")
    if stage in ("analysis", "all"):
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", MPLCONFIGDIR=str(Path(".build/matplotlib").resolve()))
        for module in ("pnp_diagnosis_metrics", "pnp_diagnosis_pairs", "pnp_diagnosis_report",
                       "pnp_diagnosis_manifest"):
            subprocess.run([sys.executable, "-m", "reproduction." + module], check=True, env=env)


if __name__ == "__main__":
    main()
