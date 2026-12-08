"""Check EB-PnP engineering gates on real consecutive nuScenes frames.

The default CUDA check uses SparseDrive's grid_sample reference in every arm.
Use --aggregation cuda_ext --repeat-native for a production operator comparison
and repeatability control. Save each backend's report to a separate path.
"""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest.mock import patch

from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import wrap_fp16_model
from mmdet.apis import set_random_seed
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
import torch

import projects.mmdet3d_plugin  # noqa: F401
from projects.mmdet3d_plugin.ops import feature_maps_format
from reproduction.checkpoints import load_checkpoint_file


TASK_FIELDS = {
    "detection": ("classification", "prediction", "quality", "instance_id"),
    "mapping": ("classification", "prediction"),
    "motion": ("classification", "prediction"),
    "planning": ("classification", "prediction", "status"),
}


def load_real_frames(cfg, count, seed):
    set_random_seed(seed, deterministic=True)
    dataset = build_dataset(cfg.data.train)
    scenes = defaultdict(list)
    for index, frame in enumerate(dataset.data_infos):
        scenes[frame["scene_token"]].append(index)
    primary = next(indices for indices in scenes.values() if len(indices) >= count)
    transition = next(indices[0] for indices in scenes.values() if indices is not primary)
    indices = primary[:count] + [transition]
    augmentations = {}
    batches, manifest = [], []
    for index in indices:
        frame = dataset.data_infos[index]
        scene = frame["scene_token"]
        if scene not in augmentations:
            augmentations[scene] = dataset.get_augmentation()
        sample = dataset[dict(idx=index, aug_config=deepcopy(augmentations[scene]))]
        batches.append(collate([sample], samples_per_gpu=1))
        manifest.append({
            "dataset_index": index, "scene_token": scene,
            "sample_token": frame["token"], "timestamp_us": frame["timestamp"],
        })
    for prev, current in zip(manifest[:count - 1], manifest[1:count]):
        dt = (current["timestamp_us"] - prev["timestamp_us"]) / 1e6
        if not 0 < dt <= 1.5:
            raise ValueError(f"Invalid timing in requested consecutive frames: {dt}s")
    return batches, manifest


def build_model(cfg, state, seed, native=False, aggregation="grid_sample"):
    set_random_seed(seed, deterministic=True)
    model_cfg = deepcopy(cfg.model)
    if native:
        model_cfg.head.type = "SparseDriveHead"
        model_cfg.head.pop("belief_config")
    if aggregation == "grid_sample":
        # Stock CUDA forward uses atomicAdd. Select the stock grid_sample path
        # in both models to compare live outputs with fixed-order reductions.
        model_cfg.use_deformable_func = False
        model_cfg.head.det_head.deformable_model.use_deformable_func = False
        model_cfg.head.map_head.deformable_model.use_deformable_func = False
    model = build_detector(model_cfg, test_cfg=cfg.get("test_cfg"))
    variant = model_cfg.head.get("belief_config", {}).get("variant", "A")
    if variant == "A":
        model.load_state_dict(state, strict=True)
        extra = []
    else:
        incompatible = model.load_state_dict(state, strict=False)
        extra = sorted(incompatible.missing_keys)
        expected = sorted(key for key in model.state_dict() if key.startswith("head.belief_"))
        if extra != expected or incompatible.unexpected_keys:
            raise ValueError(f"Unexpected Stage 2 weight mapping: {incompatible}")
    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)
    return model.cuda(), extra


def tensor_fields(outputs):
    snapshot = {}
    for (task, wanted), result in zip(TASK_FIELDS.items(), outputs):
        for name in wanted:
            value = result[name]
            layers = value if isinstance(value, (list, tuple)) else [value]
            for layer, tensor in enumerate(layers):
                if tensor is not None:
                    snapshot[f"{task}.{name}.{layer}"] = tensor.detach().cpu()
    return snapshot


def change_future_labels(batch):
    def transform(label, function):
        return [transform(part, function) for part in label] if isinstance(label, list) else function(label)

    for name in ("gt_agent_fut_trajs", "gt_ego_fut_trajs"):
        batch[name] = transform(batch[name], lambda label: label.neg() + 37)
    for name in ("gt_agent_fut_masks", "gt_ego_fut_masks"):
        batch[name] = transform(batch[name], lambda label: label.logical_not().to(label.dtype))
    # Keep gt_ego_fut_cmd fixed. The native planner accepts it as its route command.


@torch.no_grad()
def run_frames(cfg, state, batches, seed, *, native=False, training=False,
               intervention=None, aggregation="grid_sample"):
    model, extra = build_model(cfg, state, seed, native, aggregation)
    model.train(training)
    bank = model.head.det_head.instance_bank
    memory = getattr(model.head, "belief_memory", None)
    if memory is not None and intervention == "mode_permutation":
        model.head.belief_intervention = ("mode_permutation", 0)
    cache_commits, priors = [], []
    outputs = None

    def store_outputs(module, args, result):
        nonlocal outputs
        outputs = result

    def observe_prior(prior):
        if prior is None:
            return {"valid_modes": 0, "instances": 0}
        valid = prior["valid"]
        return {
            "valid_modes": int(valid.sum().item()),
            "instances": valid.shape[1],
            "normalized": bool(torch.allclose(prior["mode_probs"].sum(-1), valid.any(-1).float())),
            "detached": not any(value.requires_grad for value in prior.values()),
        }

    captured = model.head.register_forward_hook(store_outputs)
    snapshots = []
    pack_for_planning = nullcontext()
    if aggregation == "grid_sample":
        # InstanceQueue's native planning branch expects packed maps even
        # though the detector and map sampler can consume unpacked levels.
        queue = model.head.motion_plan_head.instance_queue
        original_planning = queue.prepare_planning

        def prepare_planning(levels, mask, batch_size):
            return original_planning(feature_maps_format(levels), mask, batch_size)

        pack_for_planning = patch.object(queue, "prepare_planning", new=prepare_planning)
    read_memory = nullcontext()
    if memory is not None:
        original_read = memory.propagate

        def record_memory_read(metas):
            prior = original_read(metas)
            priors.append(observe_prior(prior))
            return prior

        read_memory = patch.object(memory, "propagate", side_effect=record_memory_read)
    try:
        with patch.object(bank, "cache", wraps=bank.cache) as cache, read_memory as reads, pack_for_planning:
            for cpu_batch in batches:
                cache.reset_mock()
                if reads is not None:
                    reads.reset_mock()
                batch = scatter(deepcopy(cpu_batch), [torch.cuda.current_device()])[0]
                if intervention == "alter_future_gt":
                    change_future_labels(batch)
                output = model(**batch)
                if cache.call_count != 1:
                    raise AssertionError(f"Expected one final InstanceBank.cache call, got {cache.call_count}")
                cache_commits.append(cache.call_count)
                feature, anchor, logits = cache.call_args.args[:3]
                detection = outputs[0]
                for actual, expected in (
                    (feature, detection["instance_feature"]),
                    (anchor, detection["prediction"][-1]),
                    (logits, detection["classification"][-1]),
                ):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if reads is not None:
                    if reads.call_count != 1:
                        raise AssertionError(f"Expected one history read, got {reads.call_count}")
                    if priors[-1]["instances"] > memory.per_frame * memory._history.maxlen:
                        raise AssertionError("Memory exceeds the active instance budget")
                snapshot = tensor_fields(outputs)
                if training:
                    snapshot.update({
                        f"loss.{key}": value.detach().cpu()
                        for key, value in output.items()
                    })
                else:
                    ids = output[0]["img_bbox"].get("instance_ids")
                    if ids is not None:
                        snapshot["decoded.instance_ids"] = ids.detach().cpu()
                snapshots.append(snapshot)
    finally:
        captured.remove()
    return snapshots, cache_commits, priors, extra


def compare(left, right, rtol, atol):
    if len(left) != len(right):
        raise ValueError("Comparisons must use the same frame sequence")
    worst = {}
    violating = []
    equal = True
    for frame, (expected, actual) in enumerate(zip(left, right)):
        if expected.keys() != actual.keys():
            raise ValueError(f"Different raw tensor fields on frame {frame}")
        for field, reference in expected.items():
            measured = actual[field]
            if reference.shape != measured.shape or reference.dtype != measured.dtype:
                equal = False
                violating.append({
                    "frame": frame, "field": field,
                    "expected_shape": list(reference.shape), "actual_shape": list(measured.shape),
                    "expected_dtype": str(reference.dtype), "actual_dtype": str(measured.dtype),
                })
                continue
            equal &= torch.equal(reference, measured)
            if measured.is_floating_point():
                if not (torch.isfinite(reference).all() and torch.isfinite(measured).all()):
                    raise ValueError(f"Nonfinite {field} on frame {frame}")
                error = float((reference.float() - measured.float()).abs().max().item()) if reference.numel() else 0.0
                matches = torch.allclose(reference, measured, rtol=rtol, atol=atol)
            else:
                matches = torch.equal(reference, measured)
                error = 0 if matches else int((reference != measured).sum().item())
            if not matches:
                violating.append({"frame": frame, "field": field, "error": error})
            group = field.split(".", 1)[0]
            worst[group] = max(worst.get(group, 0), error)
    return {"passed": not violating, "bitwise_equal": equal, "worst_abs_error": worst, "violating": violating}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--a-config", default="projects/configs/eb_pnp_v1/a_baseline.py")
    parser.add_argument("--d-config", default="projects/configs/eb_pnp_v1/d_full.py")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=3, help="consecutive frames before a scene transition")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=3e-4)
    parser.add_argument(
        "--aggregation", choices=("grid_sample", "cuda_ext"), default="grid_sample",
        help="Use a common fixed-order stock grid_sample reference or the production CUDA extension",
    )
    parser.add_argument("--repeat-native", action="store_true", help="Run a fresh native inference control")
    args = parser.parse_args()
    if args.frames < 3:
        parser.error("need at least three consecutive frames to exercise two-slot history")
    if args.aggregation == "grid_sample":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("This verifier requires CUDA")

    a = Config.fromfile(args.a_config)
    d = Config.fromfile(args.d_config)
    if a.load_from != d.load_from:
        raise ValueError("A and D must initialize from the same checkpoint")
    trusted = a.single_gpu_stage2.get("stage2_sha256")
    checkpoint, state = load_checkpoint_file(a.load_from, trusted)
    del checkpoint
    batches, sequence = load_real_frames(a, args.frames, args.seed)
    report = {
        "seed": args.seed,
        "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "checkpoint": a.load_from,
        "checkpoint_sha256": trusted,
        "official_tensors_strictly_loaded": len(state),
        "configs": {"a": args.a_config, "d": args.d_config},
        "aggregation": args.aggregation,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "rtol": args.rtol,
        "atol": args.atol,
        "dataset": a.data.train.ann_file,
        "consecutive_frames": sequence,
    }

    def run(cfg, **kwargs):
        return run_frames(cfg, state, batches, args.seed, aggregation=args.aggregation, **kwargs)

    try:
        print("Comparing native and variant A inference", flush=True)
        native_eval, _, _, _ = run(a, native=True)
        if args.repeat_native:
            duplicate, _, _, _ = run(a, native=True)
            report["native_inference_repeatability"] = compare(native_eval, duplicate, args.rtol, args.atol)
        a_eval, _, _, _ = run(a)
        report["baseline_inference"] = compare(native_eval, a_eval, args.rtol, args.atol)
        print("Comparing native and variant A training losses", flush=True)
        native_loss, _, _, _ = run(a, native=True, training=True)
        a_loss, _, _, _ = run(a, training=True)
        report["baseline_training"] = compare(native_loss, a_loss, args.rtol, args.atol)
        print("Checking D scene transition, intervention invariance and final cache commit", flush=True)
        original, commits, priors, missing = run(d)
        gt_changed, _, _, _ = run(d, intervention="alter_future_gt")
        permuted, _, permutation_priors, _ = run(d, intervention="mode_permutation")
        report["newly_initialized_d_tensors"] = len(missing)
        report["final_cache_commits_per_frame"] = commits
        report["memory"] = priors
        report["future_gt_invariance"] = compare(original, gt_changed, args.rtol, args.atol)
        report["mode_permutation"] = compare(original, permuted, args.rtol, args.atol)
        report["memory_passed"] = (
            priors[0]["valid_modes"] == 0
            and all(frame["valid_modes"] > 0 for frame in priors[1:-1])
            and priors[-1]["valid_modes"] == 0
            and all(frame.get("detached", True) and frame.get("normalized", True) for frame in priors)
            and any(frame["valid_modes"] > 0 for frame in permutation_priors)
        )
        gates = ("baseline_inference", "baseline_training", "future_gt_invariance", "mode_permutation")
        if args.repeat_native and args.aggregation == "grid_sample":
            gates += ("native_inference_repeatability",)
        report["passed"] = report["memory_passed"] and all(report[gate]["passed"] for gate in gates)
    except Exception as exc:
        report.update(passed=False, execution_error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {args.out}", flush=True)
    if not report["passed"]:
        raise SystemExit("At least one EB-PnP engineering check failed")


if __name__ == "__main__":
    main()
