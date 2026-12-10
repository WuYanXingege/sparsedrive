"""Run the five frozen S1 state interventions from the SparseDrive repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from reproduction.run_pnp_result_diagnosis import ASSETS, OFFICIAL_SHA, SELECTION, read, write

BASE = "502b12afc7dc34e81dc34eb9b9db540c98ea89ab"
ORDER = "7c86a5f810337452e8bfcf4dda48cf3716a301d7d90a4b4d4337fa9544b82aff"
PREVIOUS = Path("docs/research/pnp_result_diagnosis_v1")
WORK = Path("work_dirs/pnp_state_protocol_v1")
REPORT = Path("docs/research/pnp_state_protocol_v1")
CONFIGS = Path("projects/configs/pnp_state_protocol")
MATRIX = {
    "A0_SCENE": ("A_official_0update", "scene"),
    "A384_S0_SCENE": ("A_384_seed0", "scene"),
    "A384_S1_SCENE": ("A_384_seed1", "scene"),
    "A384_S0_SCENE_BN0": ("A_384_seed0", "scene_bn0"),
    "A384_S1_SCENE_BN0": ("A_384_seed1", "scene_bn0"),
}


def init():
    WORK.mkdir(parents=True, exist_ok=True)
    if not (WORK / "start.json").exists():
        free = shutil.disk_usage(".").free
        write(WORK / "start.json", dict(free_bytes_first_check=free,
              free_bytes_at_initialization=free, utc=datetime.now(timezone.utc).isoformat(),
              prior_run_results_in_dedicated_directory=[n for n in MATRIX if (WORK/n).is_dir()]))
    if shutil.disk_usage(".").free < 12 * 2**30:
        raise RuntimeError("Work volume below the requested reserve")


def spec(name):
    label, config = MATRIX[name]
    archived = read(PREVIOUS / "experiment_manifest.json")["native_result_sources"][label]
    checkpoint = archived["checkpoint"]
    if label == "A_official_0update" and checkpoint["sha256"] != OFFICIAL_SHA:
        raise ValueError("Official checkpoint digest differs from the required source")
    return checkpoint, archived["inference_rng_seed"], CONFIGS / (config + ".py")


def record_hardware():
    path = WORK/"hardware.json"
    if path.exists():
        return
    cmd = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]
    name, driver, memory = subprocess.check_output(cmd, text=True).strip().splitlines()[0].split(", ")
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    ram = int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal:")))
    write(path,dict(sampled_utc=datetime.now(timezone.utc).isoformat(),gpu=name,driver=driver,
                    gpu_total_mib=int(memory),os=platform.platform(),cpu=cpu,system_ram_kib=ram))


def run_command(name, stage):
    ckpt, seed, config = spec(name)
    base = WORK/name
    command = [sys.executable, "scripts/eval_nuscenes_keyframe_subset.py", str(config), ckpt["path"],
               "--manifest", SELECTION, "--stage", "S1", "--dataset-root", str(ASSETS/"nuscenes"),
               "--val-infos", str(ASSETS/"infos/nuscenes_infos_val.pkl"), "--seed", str(seed),
               "--strict-checkpoint", "--trusted-checkpoint-sha256", ckpt["sha256"],
               "--work-dir", str(base/stage)]
    if stage == "inference":
        return command + ["--inference-only"]
    return command + ["--predictions", str(base/"inference/predictions.pkl")]


def verify_stage(name, stage):
    root = WORK/name
    directory = root/stage
    p = read(directory/"subset_provenance.json")
    ckpt, seed, config = spec(name)
    if (Path(p["checkpoint"]) != Path(ckpt["path"]).resolve() or p["checkpoint_sha256"] != ckpt["sha256"]
            or p["seed"] != seed or Path(p["config"]) != config.resolve() or p["sample_count"] != 765
            or p["scene_count"] != 19 or not p.get("predictions_sha256")):
        raise ValueError(f"Unexpected provenance in {directory}")
    trace = read(root/"inference/actual_sample_order.json")
    tokens = trace["tokens"]
    if (len(tokens) != len(set(tokens)) or len(tokens) != 765
            or trace["sequence_sha256"] != ORDER or hashlib.sha256("\n".join(tokens).encode()).hexdigest() != ORDER):
        raise ValueError(f"Unexpected input order in {name}")
    if stage == "inference":
        files = ["predictions.pkl", "inference_timing.json", "scene_audit.json"]
        if name.endswith("_BN0"):
            files.append("bn_audit.json")
        if not all((directory/f).stat().st_size for f in files):
            raise ValueError(f"Missing inference outputs in {directory}")
    else:
        raw = read(directory/"metrics.json")
        if not raw.get("metrics") or raw["predictions_sha256"] != read(root/"inference/subset_provenance.json")["predictions_sha256"]:
            raise ValueError(f"Missing native scoring evidence in {directory}")
        if list(read(directory/"results_nusc.json")["results"]) != tokens:
            raise ValueError(f"Scoring order differs in {directory}")


def run_one(name, stage):
    base = WORK/name
    base.mkdir(parents=True, exist_ok=True)
    marker = base/(stage+"_run.json")
    lock_path = WORK/"single_gpu.lock" if stage == "inference" else base/"scoring.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            verify_stage(name, stage)
            return
        if (base/stage).exists():
            raise RuntimeError(f"Inspect existing {base/stage} before any retry; completed inference must be preserved")
        if stage == "evaluation":
            verify_stage(name, "inference")
        elif not (WORK/"probe/boundary_probe.json").is_file():
            raise RuntimeError("Run the finite real first-boundary A0 probe before the five full evaluations")
        if stage == "inference":
            record_hardware()
        free = shutil.disk_usage(".").free
        if free < 12 * 2**30 + 400 * 2**20:
            raise RuntimeError("Insufficient free space for another stage and the requested reserve")
        command = run_command(name, stage)
        env = dict(os.environ, PYTHONPATH=str(Path.cwd()), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="1", MPLCONFIGDIR=str(Path(".build/matplotlib").resolve()))
        if stage == "inference":
            env["SPARSEDRIVE_EVAL_TOKEN_TRACE"] = str((base/"inference/actual_sample_order.json").resolve())
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        start = time.perf_counter()
        record = dict(argv=command, started_utc=datetime.now(timezone.utc).isoformat(), free_bytes_before=free)
        with (base/(stage+".console.log")).open("w") as log:
            code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        record.update(elapsed_wall_s=time.perf_counter()-start, exit_code=code,
                      finished_utc=datetime.now(timezone.utc).isoformat(), free_bytes_after=shutil.disk_usage(".").free)
        if code:
            write(base/(stage+"_failure_"+str(time.time_ns())+".json"), record)
            raise RuntimeError(f"{name} {stage} failed: inspect {base/stage/'eval.log'}")
        write(marker, record)
        verify_stage(name, stage)
        print(name, stage, "complete", round(record["elapsed_wall_s"], 1), "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("suite", "inference", "evaluation", "analysis"), default="suite")
    parser.add_argument("--run", choices=MATRIX)
    args = parser.parse_args()
    init()
    if args.stage in ("inference","evaluation"):
        if args.run is None:
            parser.error("--run is required for a single stage")
        run_one(args.run, args.stage)
        return
    if args.run:
        parser.error("--run applies only to a single stage")
    if args.stage == "suite":
        if not (WORK/"probe/boundary_probe.json").exists():
            subprocess.run([sys.executable, "-m", "reproduction.pnp_state_probe"], check=True)
        # Exactly one GPU inference at a time. CPU native scoring can overlap the next model.
        with ThreadPoolExecutor(max_workers=2) as scorers:
            jobs = []
            for name in MATRIX:
                for job in jobs:
                    if job.done():
                        job.result()
                run_one(name, "inference")
                jobs.append(scorers.submit(run_one, name, "evaluation"))
            for job in jobs:
                job.result()
    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MPLCONFIGDIR=str(Path(".build/matplotlib").resolve()))
    for module in ("pnp_state_stats", "pnp_state_archive"):
        subprocess.run([sys.executable, "-m", "reproduction."+module], check=True, env=cpu_env)


if __name__ == "__main__":
    main()
