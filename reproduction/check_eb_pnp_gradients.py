"""Probe training loss gradients of a trained variant D on real nuScenes frames."""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path

from mmcv import Config
from mmcv.parallel import scatter
from mmcv.runner import wrap_fp16_model
from mmdet.apis import set_random_seed
from mmdet.models import build_detector
import torch
import torch.distributed as dist

from reproduction.check_eb_pnp import load_real_frames
from reproduction.checkpoints import load_strict_model, sha256


UPDATE = "head.belief_update"
DECODER = "head.belief_decoder"
DETECTION_FEATURE = "detection.instance_feature"
PATHS = {
    "detection_to_perception_feedback": (
        "detection", "history", (f"{UPDATE}.feedback.2.weight",),
    ),
    "motion_to_bcmd": (
        "motion", "future_with_history", (f"{DECODER}.feedback.weight", f"{DECODER}.current_encoder.weight"),
    ),
    "motion_to_current_detection_feature": (
        "motion", "future", (DETECTION_FEATURE,),
    ),
    "belief_to_observation_uncertainty": (
        "belief", "correct_history", (f"{UPDATE}.uncertainty_head.2.weight",),
    ),
    "belief_to_visual_evidence": (
        "belief", "correct_history", (f"{UPDATE}.visual_score.2.weight",),
    ),
    "association_to_identity_head": (
        "association", "correct_history", (f"{UPDATE}.association_head.2.weight",),
    ),
    "rejection_to_reliability_head": (
        "rejection", "correct_history", (f"{UPDATE}.reliability_head.2.weight",),
    ),
    "uncertainty_to_current_compression": (
        "uncertainty", "future", (f"{DECODER}.compression.0.weight",),
    ),
    "uncertainty_to_variance_head": (
        "uncertainty", "future", (f"{DECODER}.log_variance.weight",),
    ),
    "uncertainty_to_mode_probability_head": (
        "uncertainty", "future", (f"{DECODER}.mode_correction.weight",),
    ),
    "existence_to_existence_head": (
        "existence", "matched", (f"{UPDATE}.existence_head.2.weight",),
    ),
}
VISUAL_PATH = "belief_to_visual_evidence"


def finite_scalar(value):
    value = float(value)
    return value if math.isfinite(value) else None


def gradient_stats(gradient):
    if gradient is None:
        return {"present": False, "finite": None, "nonzero": None, "max_abs": None}
    gradient = gradient.detach().float()
    maximum = finite_scalar(gradient.abs().amax().item())
    return {
        "present": True,
        "finite": maximum is not None,
        "nonzero": maximum > 0 if maximum is not None else None,
        "max_abs": maximum,
    }


def count_supervision(model, data, motion, losses):
    matched = 0
    future = 0
    history_future = 0
    posterior = motion["belief_posterior"]
    valid_history = posterior["valid"].any(dim=(-2, -1))
    for batch_index, (prediction_index, gt_index) in enumerate(model.head.det_head.sampler.indices):
        if prediction_index is None or len(prediction_index) == 0:
            continue
        matches_with_future = data["gt_agent_fut_masks"][batch_index][gt_index].bool().any(dim=-1)
        matched += len(prediction_index)
        future += int(matches_with_future.sum().item())
        history_future += int((matches_with_future & valid_history[batch_index, prediction_index]).sum().item())
    return {
        "matched": matched,
        "future": future,
        "history": int(valid_history.sum().item()),
        "future_with_history": history_future,
        "available_history": int(losses["eb_candidates_available"].item()) if "eb_candidates_available" in losses else 0,
        "correct_history": int(losses["eb_candidates_recalled"].item()) if "eb_candidates_recalled" in losses else 0,
        "visual_modes": int(posterior["visual_valid"].sum().item()),
    }


def loss_names(losses, detection):
    final = len(detection["prediction"]) - 1
    names = {
        "detection": [
            name for name in losses
            if name.startswith("det_loss_") and name.endswith(f"_{final}") and "_dn_" not in name
        ],
        "motion": [name for name in losses if name.startswith("motion_loss_reg_")],
    }
    for loss, _, _ in PATHS.values():
        if loss in ("detection", "motion"):
            continue
        name = f"loss_eb_{loss}"
        names[loss] = [name] if name in losses else []
    return names


def probe_frame(model, cpu_batch, parameters):
    data = scatter(deepcopy(cpu_batch), [torch.cuda.current_device()])[0]
    captured = []

    def capture_head(module, inputs, outputs):
        captured.append(outputs)

    handle = model.head.register_forward_hook(capture_head)
    try:
        losses = model(**data)
    finally:
        handle.remove()
    (detection, _, motion, _), = captured
    inputs = {**parameters, DETECTION_FEATURE: detection["instance_feature"]}
    supervision = count_supervision(model, data, motion, losses)
    names = loss_names(losses, detection)
    probes = {}
    for name, (loss_name, supervision_key, targets) in PATHS.items():
        keys = names[loss_name]
        record = {"losses": keys, "supervision": supervision_key, "observations": supervision[supervision_key]}
        probes[name] = record
        if not record["observations"]:
            record["status"] = "no_supervision"
            continue
        if not keys:
            record["status"] = "missing_loss"
            continue
        loss = torch.stack([losses[key] for key in keys]).sum()
        record["loss_value"] = finite_scalar(loss.detach().item())
        if record["loss_value"] is None:
            record["status"] = "nonfinite_loss"
            continue
        differentiable = [target for target in targets if inputs[target].requires_grad]
        gradients = ()
        if loss.requires_grad and differentiable:
            gradients = torch.autograd.grad(
                loss, [inputs[target] for target in differentiable], retain_graph=True, allow_unused=True,
            )
        observed = dict(zip(differentiable, gradients))
        stats = {target: gradient_stats(observed.get(target)) for target in targets}
        record["gradients"] = stats
        if any(stat["finite"] is False for stat in stats.values()):
            record["status"] = "nonfinite_gradient"
        elif all(stat["nonzero"] for stat in stats.values()):
            record["status"] = "pass"
        else:
            record["status"] = "missing_or_zero_gradient"
    return {"supervision": supervision, "probes": probes}


def summarize(frames):
    summary = {}
    for name in PATHS:
        statuses = [frame["probes"][name]["status"] for frame in frames]
        if any(status.startswith("nonfinite_") for status in statuses):
            summary[name] = "nonfinite"
        elif "pass" in statuses:
            summary[name] = "pass"
        elif statuses and all(status == "no_supervision" for status in statuses):
            summary[name] = "no_supervision"
        else:
            summary[name] = "not_verified"
    return summary


def read_parameter_audit(path, completed):
    if not path.is_file():
        return {"path": str(path.resolve()), "status": "missing"}
    audit = json.loads(path.read_text())
    changes = audit["max_parameter_change"]
    sampled = audit["sampled_max_abs_scaled_gradient"]
    named_targets = {target for _, _, targets in PATHS.values() for target in targets if target != DETECTION_FEATURE}
    results = {
        target: {
            "registered_in_training_optimizer": target in changes,
            "max_abs_parameter_change": finite_scalar(changes[target]) if target in changes else None,
            "sampled_max_abs_scaled_gradient": finite_scalar(sampled[target]) if target in sampled else None,
        }
        for target in sorted(named_targets)
    }
    if audit["micro_iters"] != completed["micro_iters"] or audit["successful_updates"] != completed["successful_updates"]:
        status = "checkpoint_step_mismatch"
    elif not all(
        entry["registered_in_training_optimizer"] and (entry["max_abs_parameter_change"] or 0) > 0
        for target, entry in results.items() if target != f"{UPDATE}.visual_score.2.weight"
    ):
        status = "missing_or_unchanged_parameters"
    else:
        status = "pass"
    return {"path": str(path.resolve()), "sha256": sha256(path), "status": status, "targets": results}


def run(args, report):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for production gradient probes")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Only one rank is supported")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    own_group = "RANK" in os.environ and not dist.is_initialized()
    if own_group:
        dist.init_process_group("nccl")
    try:
        cfg = Config.fromfile(args.config)
        if cfg.model.head.belief_config.variant != "D":
            raise ValueError("A variant D configuration is required")
        report["device"] = torch.cuda.get_device_name()
        report["dataset"] = cfg.data.train.ann_file
        report["amp"] = cfg.get("fp16") is not None
        report["checkpoint_sha256"] = sha256(args.checkpoint)
        trusted = args.checkpoint_sha256
        if trusted and trusted.lower() != report["checkpoint_sha256"]:
            raise ValueError(f"SHA256 mismatch for {args.checkpoint}")

        set_random_seed(args.seed, deterministic=True)
        model = build_detector(deepcopy(cfg.model), test_cfg=cfg.get("test_cfg"))
        checkpoint = load_strict_model(model, args.checkpoint, trusted)
        completed = checkpoint["meta"]["sparsedrive_single_gpu"]
        report["training"] = {
            key: int(completed[key]) for key in ("micro_iters", "successful_updates")
        }
        del checkpoint, completed
        if report["training"]["successful_updates"] < 2:
            raise ValueError("The checkpoint must record at least two successful optimizer updates")
        audit_path = args.parameter_audit or args.checkpoint.with_name("parameter_audit.json")
        report["parameter_audit"] = read_parameter_audit(audit_path, report["training"])
        if report["amp"]:
            wrap_fp16_model(model)
        model.cuda().train()
        parameters = dict(model.named_parameters())
        batches, manifest = load_real_frames(cfg, args.frames, args.seed)
        for batch, frame in zip(batches[:args.frames], manifest[:args.frames]):
            result = {**frame, **probe_frame(model, batch, parameters)}
            report["frames"].append(result)
            print(json.dumps(result), flush=True)
            report["paths"] = summarize(report["frames"])
            if all(status == "pass" for status in report["paths"].values()):
                break
        report["passed"] = (
            report["parameter_audit"]["status"] == "pass"
            and all(status == "pass" for path, status in report["paths"].items() if path != VISUAL_PATH)
            and report["paths"].get(VISUAL_PATH) != "nonfinite"
        )
    finally:
        if own_group:
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="projects/configs/eb_pnp_v1/d_full.py")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--parameter-audit", type=Path, help="Defaults to parameter_audit.json alongside the checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, choices=range(2, 5), default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    report = {
        "config": str(Path(args.config).resolve()),
        "config_sha256": sha256(args.config),
        "checkpoint": str(args.checkpoint.resolve()),
        "torch_version": torch.__version__,
        "seed": args.seed,
        "maximum_frames": args.frames,
        "frames": [],
        "passed": False,
    }
    try:
        run(args, report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Wrote {args.out}", flush=True)
    if not report["passed"]:
        raise SystemExit("Real-data gradient checks did not pass")


if __name__ == "__main__":
    main()
