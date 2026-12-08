"""Audit release state dictionaries and recover constructor arrays for local checks."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch


ANCHORS = (
    ("head.det_head.instance_bank.anchor", "kmeans_det_900.npy", (900, 11)),
    ("head.map_head.instance_bank.anchor", "kmeans_map_100.npy", (100, 40)),
    ("head.motion_plan_head.motion_anchor", "kmeans_motion_6.npy", (10, 6, 12, 2)),
    ("head.motion_plan_head.plan_anchor", "kmeans_plan_6.npy", (3, 6, 6, 2)),
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_file(path, trusted_sha256=None):
    if trusted_sha256 and sha256(path) != trusted_sha256.lower():
        raise ValueError(f"SHA256 mismatch for {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        if not trusted_sha256:
            raise
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError(f"Expected a tensor state_dict in {path}")
    return checkpoint, state


def load_strict_model(model, path, trusted_sha256=None):
    checkpoint, state = load_checkpoint_file(path, trusted_sha256)
    expected = model.state_dict()
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    mismatched = {
        key: [list(state[key].shape), list(expected[key].shape)]
        for key in sorted(state.keys() & expected.keys())
        if state[key].shape != expected[key].shape
    }
    print(f"Checkpoint audit {path}: {len(state)} tensors; missing={missing}; "
          f"unexpected={unexpected}; shapes={mismatched}", flush=True)
    if missing or unexpected or mismatched:
        raise ValueError("Checkpoint does not match the complete evaluation model")
    model.load_state_dict(state, strict=True)
    return checkpoint


def state_manifest(checkpoint, state, path):
    return {
        "path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path),
        "checkpoint_keys": sorted(checkpoint), "tensor_count": len(state),
        "tensors": {key: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                    for key, tensor in sorted(state.items())},
    }


def recover(output, stage2, stage2_path, stage1=None, stage1_path=None):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for index, (key, name, expected_shape) in enumerate(ANCHORS):
        state, source = (stage1, stage1_path) if stage1 is not None and index < 2 else (stage2, stage2_path)
        value = state[key].numpy()
        if expected_shape != value.shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Unexpected {key} from {source}: shape={value.shape}, dtype={value.dtype}")
        path = output / name
        np.save(path, value, allow_pickle=False)
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), value)
        manifest[name] = {"source": str(source), "key": key, "shape": list(value.shape), "sha256": sha256(path)}
    purpose = "stage2_evaluation" if stage1 is None else "stage1_mini_engineering_smoke"
    (output / "manifest.json").write_text(json.dumps({"purpose": purpose, "arrays": manifest}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage2", type=Path)
    parser.add_argument("--stage2-sha256")
    parser.add_argument("--stage1", type=Path)
    parser.add_argument("--stage1-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stage2_checkpoint, stage2 = load_checkpoint_file(args.stage2, args.stage2_sha256)
    (args.output / "stage2_state.json").write_text(json.dumps(state_manifest(stage2_checkpoint, stage2, args.stage2), indent=2) + "\n")
    recover(args.output / "stage2_anchors", stage2, args.stage2)
    if args.stage1 is not None:
        stage1_checkpoint, stage1 = load_checkpoint_file(args.stage1, args.stage1_sha256)
        (args.output / "stage1_state.json").write_text(json.dumps(state_manifest(stage1_checkpoint, stage1, args.stage1), indent=2) + "\n")
        recover(args.output / "stage1_smoke_anchors", stage2, args.stage2, stage1, args.stage1)
