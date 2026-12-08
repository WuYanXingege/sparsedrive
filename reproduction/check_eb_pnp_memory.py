"""Check SparseDrive's real BeliefMemory with deterministic CPU fixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from projects.mmdet3d_plugin.models.belief.belief_memory import BeliefMemory


EPOCH_SECONDS = 1_535_659_227.0
MODES = 6
STEPS = 12


def metadata(time, scene="first", pose=None):
    pose = np.eye(4) if pose is None else pose
    return {
        "timestamp": torch.tensor([EPOCH_SECONDS + time], dtype=torch.float64),
        "img_metas": [{"scene_token": scene, "T_global": pose, "T_global_inv": np.linalg.inv(pose)}],
    }


def write(memory, metas, steps=None, mode_probs=None):
    steps = torch.zeros(MODES, 2) if steps is None else steps
    mode_ids = torch.arange(1, MODES + 1, dtype=torch.float32)
    mode_probs = mode_ids / mode_ids.sum() if mode_probs is None else mode_probs
    boxes = torch.zeros(1, 1, 11)
    boxes[0, 0, :3] = torch.tensor([2.0, 3.0, 1.0])
    detection = {
        "prediction": [boxes.requires_grad_()],
        "classification": [torch.ones(1, 1, 10, requires_grad=True)],
        "instance_feature": torch.ones(1, 1, 256, requires_grad=True),
        "instance_id": torch.tensor([[123]]),
    }
    motion = {
        "prediction": [steps.view(1, 1, MODES, 1, 2).repeat(1, 1, 1, STEPS, 1).requires_grad_()],
        "variance": torch.tensor([1.0, 2.0]).repeat(1, 1, MODES, 1).requires_grad_(),
        "mode_probs": mode_probs.view(1, 1, MODES).requires_grad_(),
        "motion_features": mode_ids.view(1, 1, MODES, 1).repeat(1, 1, 1, 64).requires_grad_(),
    }
    memory.update(detection, motion, metas, torch.ones(1, 1, requires_grad=True))


def check_geometry():
    memory = BeliefMemory()
    write(memory, metadata(0))
    translation = np.eye(4)
    translation[:2, 3] = [3.0, -2.0]
    rotation = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    cases = {
        "static_target": (None, [2.0, 3.0, 1.0], [1.125, 2.125]),
        "ego_translation": (translation, [-1.0, 5.0, 1.0], [1.125, 2.125]),
        "ego_rotation_90_deg": (rotation, [3.0, -2.0, 1.0], [2.125, 1.125]),
    }
    result = {}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for name, (pose, center, variance) in cases.items():
            prior = memory.propagate(metadata(0.5, pose=pose))
            assert prior["valid"].all()
            torch.testing.assert_close(prior["position"], torch.tensor(center).repeat(1, 1, MODES, 1))
            torch.testing.assert_close(prior["variance"], torch.tensor(variance).repeat(1, 1, MODES, 1))
            assert prior["variance"].dtype == torch.float32 and prior["variance"].isfinite().all()
            assert (prior["variance"] > 0).all()
            assert not any(tensor.requires_grad for tensor in prior.values())
            result[name] = {"mode0_position_m": prior["position"][0, 0, 0].tolist(),
                            "mode0_variance_m2": prior["variance"][0, 0, 0].tolist(),
                            "variance_dtype": str(prior["variance"].dtype)}
    return result


def check_separate_modes():
    memory = BeliefMemory()
    steps = torch.arange(1, MODES + 1, dtype=torch.float32)[:, None] * torch.tensor([1.0, -0.5])
    weights = torch.arange(1, MODES + 1, dtype=torch.float32) / 21
    write(memory, metadata(0), steps, weights)
    prior = memory.propagate(metadata(0.75), include_alignment_geometry=True)
    torch.testing.assert_close(prior["age"], torch.tensor([[0.75]]))
    torch.testing.assert_close(prior["position"][0, 0, :, :2], torch.tensor([2.0, 3.0]) + 1.5 * steps)
    torch.testing.assert_close(prior["endpoint_displacement"][0, 0], 10.5 * steps)
    torch.testing.assert_close(prior["remaining_seconds"], torch.tensor([[5.25]]))
    torch.testing.assert_close(prior["mode_probs"][0, 0], weights)
    torch.testing.assert_close(prior["motion_features"][0, 0, :, 0], torch.arange(1.0, MODES + 1))
    assert prior["valid"].all()
    memory.reset()
    weights[-1] = 0
    write(memory, metadata(0), steps, weights)
    masked = memory.propagate(metadata(0.75))
    assert masked["valid"][0, 0].tolist() == [True] * (MODES - 1) + [False]
    torch.testing.assert_close(masked["mode_probs"][0, 0], weights / weights.sum())
    return {"elapsed_s": prior["age"].item(), "remaining_s": prior["remaining_seconds"].item(),
            "mode_positions_m": prior["position"][0, 0].tolist(),
            "mode_probabilities": prior["mode_probs"][0, 0].tolist(),
            "mode_valid": prior["valid"][0, 0].tolist(),
            "probabilities_after_mask": masked["mode_probs"][0, 0].tolist()}


def check_history_mask():
    memory = BeliefMemory()
    assert memory.propagate(metadata(0)) is None
    write(memory, metadata(0))
    priors = {
        "future_snapshot": memory.propagate(metadata(-0.5)),
        "same_timestamp": memory.propagate(metadata(0)),
        "long_gap": memory.propagate(metadata(2.0)),
        "adjacent_frame": memory.propagate(metadata(0.5)),
        "scene_transition": memory.propagate(metadata(0.5, scene="second")),
    }
    write(memory, metadata(0.5, scene="second"))
    priors["previous_scene_revisit"] = memory.propagate(metadata(1.0))
    priors["new_scene_continuation"] = memory.propagate(metadata(1.0, scene="second"))
    expected_nonempty = {"adjacent_frame", "new_scene_continuation"}
    result = {}
    for name, prior in priors.items():
        expected = MODES if name in expected_nonempty else 0
        assert prior["valid"].sum().item() == expected
        torch.testing.assert_close(prior["mode_probs"].sum(-1), prior["valid"].any(-1).float())
        result[name] = {"valid_modes": int(prior["valid"].sum()),
                        "probability_mass": float(prior["mode_probs"].sum())}
    memory.reset()
    assert memory.propagate(metadata(1.5)) is None
    return {"empty_before_first_write": True, "empty_after_reset": True, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {"device": "cpu", "torch_version": torch.__version__, "epoch_seconds": EPOCH_SECONDS,
              "checks": {}, "passed": False}
    try:
        report["checks"].update(check_geometry())
        report["checks"]["constant_velocity_and_mode_separation"] = check_separate_modes()
        report["checks"]["causal_history_mask"] = check_history_mask()
        report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"BeliefMemory synthetic checks passed on CPU. Report {args.out}")


if __name__ == "__main__":
    main()
