"""Evaluate a fixed scene-level split using unchanged SparseDrive metrics."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

from nuscenes.utils import splits


SCOPE = "DEVELOPMENT_SUBSET_RESULTS"
HOLDOUT_SCOPE = "RECORDING_HOLDOUT_RESULTS"


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_split(raw_root, infos_path, selection):
    holdout = selection["scope"] == HOLDOUT_SCOPE
    if holdout:
        if (selection.get("dataset_name") != "H1_recording_holdout_v1"
                or selection.get("status") != "DATA_ACCEPTED" or selection["version"] != "v1.0-trainval"
                or selection["splits"]["train"]["sample_count"] != 0):
            raise ValueError("H1 requires an accepted, val-only official trainval subset")
    elif selection["scope"] != SCOPE:
        raise ValueError("Unknown subset data role")
    version = selection["version"]
    official = {"v1.0-mini": set(splits.mini_val), "v1.0-trainval": set(splits.val)}
    val = selection["splits"]["val"]
    expected = {scene["token"]: (scene["name"], set(scene["sample_tokens"]))
                for scene in val["scenes"]}
    if not expected or len(expected) != val["scene_count"]:
        raise ValueError("Validation scene count does not match the manifest")
    scene_names = {name for name, _ in expected.values()}
    if not scene_names <= official[version]:
        raise ValueError("The manifest includes scenes from outside the official validation split")
    if version == "v1.0-trainval" and scene_names == official[version]:
        raise ValueError("Use the official evaluation entry point for complete trainval validation")
    table_root = raw_root / version
    actual_scenes = {row["token"]: (row["name"], set()) for row in read_json(table_root / "scene.json")
                     if row["name"] in official[version]}
    for row in read_json(table_root / "sample.json"):
        if row["scene_token"] in actual_scenes:
            actual_scenes[row["scene_token"]][1].add(row["token"])
    if actual_scenes != expected:
        raise ValueError("Raw metadata validation scenes or samples do not match the manifest")
    expected_samples = {token: scene for scene, (_, tokens) in expected.items() for token in tokens}
    with infos_path.open("rb") as source:
        # This is an explicit path to trusted local converter output.
        infos = pickle.load(source)
    actual_samples = {item["token"]: item["scene_token"] for item in infos["infos"]}
    if (actual_samples != expected_samples or len(infos["infos"]) != val["sample_count"]
            or len(actual_samples) != val["sample_count"] or infos["metadata"]["version"] != version):
        raise ValueError("Validation infos have missing, extra, or duplicate samples or the wrong version")
    digest = sha256(infos_path)
    if val.get("infos_sha256", digest) != digest:
        raise ValueError("Validation infos SHA256 does not match the manifest")
    if holdout:
        rows = sorted(infos["infos"], key=lambda r: r["timestamp"])
        order = hashlib.sha256("\n".join(r["token"] for r in rows).encode()).hexdigest()
        blocks = [r["scene_token"] for i, r in enumerate(rows)
                  if not i or r["scene_token"] != rows[i - 1]["scene_token"]]
        scene_logs = {s["token"]: s["log_token"] for s in val["scenes"]}
        official_logs = {s["token"]: s["log_token"] for s in read_json(table_root / "scene.json")}
        historical_logs = set(selection["selection_audit"]["used_log_tokens"])
        if (digest != val["infos_sha256"] or order != selection["sample_sequence_sha256"]
                or len(blocks) != len(expected) or set(blocks) != set(expected)
                or scene_logs != official_logs or historical_logs.intersection(scene_logs.values())
                or selection["previously_used_log_overlap"]
                or any(b["timestamp"] <= a["timestamp"] for a, b in zip(rows, rows[1:]))):
            raise ValueError("H1 raw scene logs, ordered blocks or timestamps disagree with the lock")
    return version, val["sample_count"], sorted(scene["name"] for scene in val["scenes"]), digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage", choices=("S0", "S1"), help="Select a stage from the aggregate manifest")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--val-infos", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--trusted-checkpoint-sha256")
    parser.add_argument("--strict-checkpoint", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--inference-only", action="store_true")
    mode.add_argument("--predictions", type=Path, help="Score trusted local output from --inference-only on CPU.")
    args = parser.parse_args()
    selection = read_json(args.manifest)
    if args.stage:
        selection = selection[args.stage]
    if "validation" in selection:
        selection = selection["validation"]
    version, sample_count, scenes, digest = verify_split(args.dataset_root, args.val_infos, selection)
    provenance = {
        "scope": selection["scope"], "version": version, "scene_count": len(scenes), "scenes": scenes,
        "sample_count": sample_count, "infos_sha256": digest, "manifest": str(args.manifest.resolve()),
    }
    print(json.dumps(provenance), flush=True)
    if args.verify_only:
        return

    repo = Path(__file__).resolve().parents[1]
    checkpoint = args.checkpoint.resolve(strict=True)
    digest = sha256(checkpoint)
    if args.trusted_checkpoint_sha256 and digest != args.trusted_checkpoint_sha256.lower():
        raise ValueError("Checkpoint SHA256 does not match the trusted hash")
    config = args.config.resolve(strict=True)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=False)
    provenance.update(checkpoint=str(checkpoint), checkpoint_sha256=digest, config=str(config),
                      seed=args.seed, loader_workers=args.workers)
    (work_dir / "subset_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    metrics = work_dir / "metrics.json"
    command = [sys.executable, "-u"]
    if not args.predictions:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1"]
    command += ["tools/test.py", str(config), str(checkpoint), "--seed", str(args.seed),
                "--deterministic", "--resolved-config", str(work_dir / "resolved_config.py")]
    if args.predictions:
        original = read_json(args.predictions.parent / "subset_provenance.json")
        for key in ("scope", "version", "sample_count", "infos_sha256", "checkpoint_sha256", "config", "seed"):
            if original.get(key) != provenance.get(key):
                raise ValueError(f"Prediction provenance differs at {key}")
        prediction_digest = sha256(args.predictions)
        if prediction_digest != original.get('predictions_sha256'):
            raise ValueError("Prediction file differs from the inference artifact")
        provenance['predictions'] = str(args.predictions.resolve())
        provenance['predictions_sha256'] = prediction_digest
        (work_dir / "subset_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        command += ["--result_file", str(args.predictions.resolve())]
    else:
        command += ["--launcher", "pytorch", "--out", str(work_dir / "predictions.pkl")]
    if not args.inference_only:
        command += ["--eval", "bbox", "--metrics-out", str(metrics)]
    if args.strict_checkpoint or args.trusted_checkpoint_sha256:
        command.append("--strict-checkpoint")
    if args.trusted_checkpoint_sha256:
        command += ["--trusted-checkpoint-sha256", args.trusted_checkpoint_sha256]
    command += ["--cfg-options", f"work_dir={work_dir}", f"data.workers_per_gpu={args.workers}",
                "data.test.samples_per_gpu=1"]
    for key in ("data.test", "data.test.eval_config"):
        command += [f"{key}.data_root={args.dataset_root.resolve()}", f"{key}.ann_file={args.val_infos.resolve()}",
                    f"{key}.version={version}", f"{key}.load_interval=1"]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo), env.get("PYTHONPATH"))))
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    env.setdefault("OPENCV_FOR_THREADS_NUM", "1")
    env.setdefault("MPLCONFIGDIR", str(repo / ".build/matplotlib"))
    print(f"Evaluation log is written to {work_dir / 'eval.log'}", flush=True)
    with (work_dir / "eval.log").open("w") as log:
        subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if args.inference_only:
        provenance['predictions_sha256'] = sha256(work_dir / 'predictions.pkl')
        (work_dir / "subset_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    else:
        metrics.write_text(json.dumps({**provenance, "metrics": read_json(metrics)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
