"""Compare saved S1 predictions on GT first matched by low-confidence baseline A."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from mmcv import Config
from mmdet.datasets import build_dataset

from reproduction.checkpoints import sha256
from reproduction.eb_pnp_mechanisms import match
from reproduction.predictions import load_local_predictions


SCOPE = "DEVELOPMENT_SUBSET_RESULTS"
LOW_CONFIDENCE_UPPER = 0.4
METRICS = ("position_error_m", "min_ade_m", "min_fde_m", "miss_rate_2m_fde")


def relative(path):
    return os.path.relpath(path, Path.cwd())


def variant_source(directory, selection, variant):
    provenance_path = directory / "subset_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    expected = {
        "scope": SCOPE,
        "version": "v1.0-trainval",
        "scene_count": selection["scene_count"],
        "sample_count": selection["sample_count"],
        "infos_sha256": selection["infos_sha256"],
    }
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{directory} prediction provenance differs from the fixed S1 validation set")
    prediction_path = directory / "predictions.pkl"
    digest = sha256(prediction_path)
    if digest != provenance["predictions_sha256"]:
        raise ValueError(f"Prediction content changed since inference: {prediction_path}")
    resolved = directory / "resolved_config.py"
    cfg = Config.fromfile(str(resolved))
    if (cfg.model.head.belief_config.variant != variant
            or sha256(cfg.data.test.ann_file) != selection["infos_sha256"]):
        raise ValueError(f"Variant or S1 validation infos differ in {resolved}")
    cfg.data.test.pop("work_dir", None)
    return cfg.data.test, {
        "predictions": relative(prediction_path),
        "predictions_sha256": digest,
        "provenance": relative(provenance_path),
        "resolved_config": relative(resolved),
        "resolved_config_sha256": sha256(resolved),
        "checkpoint": relative(provenance["checkpoint"]),
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "seed": provenance["seed"],
        "inference_loader_workers": cfg.data.workers_per_gpu,
    }


def observations(dataset, prediction_path, wanted=None):
    print(f"Reading {prediction_path}", flush=True)
    predictions = load_local_predictions(prediction_path)
    if len(predictions) != len(dataset):
        raise ValueError(f"Prediction count and held-out GT count differ: {prediction_path}")
    matches = {}
    eligible_count = 0
    trajectory_shape = None
    for index, result in enumerate(predictions):
        sample = dataset.data_infos[index]["token"]
        annotation = dataset.get_ann_info(index)
        valid = annotation["gt_agent_fut_masks"].astype(bool)
        if valid.ndim != 2 or valid.shape[1] != 12:
            raise ValueError(f"Unexpected GT future-mask shape {valid.shape} at {sample}")
        valid = valid.all(axis=1)
        eligible_count += int(valid.sum())
        if wanted is not None and sample not in wanted:
            continue

        det = result["img_bbox"]
        centers = det["boxes_3d"].float().numpy()[:, :2]
        scores = det["scores_3d"].float().numpy()
        labels = det["labels_3d"].numpy()
        trajectories = det["trajs_3d"].float().numpy()
        if trajectories.shape != (len(centers), 6, 12, 2) or scores.shape != (len(centers),):
            raise ValueError(f"Unexpected detection or decoded trajectory shape at {sample}")
        trajectory_shape = list(trajectories.shape[1:])
        target_xy = annotation["gt_agent_fut_trajs"].cumsum(axis=-2) + annotation["gt_bboxes_3d"][:, None, :2]
        for query, gt, position_error in match(centers, labels, scores, annotation):
            if not valid[gt] or (wanted is not None and gt not in wanted[sample]):
                continue
            errors = np.linalg.norm(trajectories[query] - target_xy[gt][None], axis=-1)
            if not np.isfinite(errors).all():
                raise ValueError(f"Non-finite trajectory distance at {sample}:{gt}")
            fde = float(errors[:, -1].min())
            matches[sample, gt] = {
                "class": dataset.CLASSES[int(labels[query])],
                "score": float(scores[query]),
                "position_error_m": position_error,
                "min_ade_m": float(errors.mean(axis=-1).min()),
                "min_fde_m": fde,
                "miss_rate_2m_fde": float(fde > 2.0),
            }
    return matches, eligible_count, trajectory_shape


def averages(matches):
    return {key: float(np.mean([match[key] for match in matches])) if matches else None for key in METRICS}


def summarize(baseline, full):
    common = sorted(baseline.keys() & full.keys())
    return {
        "cohort_samples": len({sample for sample, _ in baseline}),
        "cohort_targets": len(baseline),
        "models": {
            variant: {
                "matched": len(matches),
                "unmatched": len(baseline) - len(matches),
                "coverage": len(matches) / len(baseline) if baseline else None,
                "matched_metrics": averages(list(matches.values())),
                "common_matched_metrics": averages([matches[key] for key in common]),
            }
            for variant, matches in (("A", baseline), ("D", full))
        },
        "common_matched_targets": len(common),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("work_dirs/eb_pnp_v1"))
    parser.add_argument("--manifest", type=Path, default=Path("docs/research/eb_pnp_v1/dataset_manifest.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report_path = args.out or args.study / "low_confidence_s1.json"
    selection = json.loads(args.manifest.read_text())["S1"]["splits"]["val"]
    source_a = args.study / "s1_inference_a"
    source_d = args.study / "s1_inference_d"
    a_config, a_src = variant_source(source_a, selection, "A")
    d_config, d_src = variant_source(source_d, selection, "D")
    if a_config != d_config or a_src["seed"] != d_src["seed"]:
        raise ValueError("A and D must use the same S1 test configuration and random seed")

    dataset = build_dataset(a_config)
    tokens = [frame["token"] for frame in dataset.data_infos]
    expected_tokens = {token for scene in selection["scenes"] for token in scene["sample_tokens"]}
    if set(tokens) != expected_tokens or len(tokens) != selection["sample_count"]:
        raise ValueError("Validation dataset and manifest differ")
    all_a, eligible, layout_a = observations(dataset, source_a / "predictions.pkl")
    baseline = {key: value for key, value in all_a.items() if value["score"] < LOW_CONFIDENCE_UPPER}
    wanted = {}
    for sample, gt in sorted(baseline):
        wanted.setdefault(sample, []).append(gt)
    full, d_eligible, layout_d = observations(dataset, source_d / "predictions.pkl", wanted)
    if not baseline or eligible != d_eligible or layout_a != layout_d:
        raise ValueError("Missing low-confidence cohort or different validation observations")
    report = {
        "scope": SCOPE,
        "split": "S1 validation",
        "data_manifest": relative(args.manifest),
        "data_manifest_sha256": sha256(args.manifest),
        "infos": relative(a_config.ann_file),
        "infos_sha256": selection["infos_sha256"],
        "validation_scenes": selection["scene_count"],
        "validation_samples": len(tokens),
        "all_targets_with_full_future": eligible,
        "a_targets_matched_with_full_future": len(all_a),
        "sources": {"A": a_src, "D": d_src},
        "cohort": {
            "reference_model": "A",
            "score_field": "scores_3d (native decoded class probability multiplied by centerness probability)",
            "a_score_interval": "[0.2, 0.4)",
            "matching": "Independent one-to-one assignment on all GT for A and D. Same class, decoded score >= 0.2, current LiDAR XY center distance <= 2 m.",
            "future_requirement": "All 12 steps valid, then fixed sample-token / get_ann_info GT row keys from A.",
            "trajectories": "Native trajs_3d, absolute current LiDAR XY in meters after delta integration and decoded center addition.",
            "decoded_trajectory_shape_per_detection": layout_a,
            "interpretation": "A coverage is 100% by cohort definition. D model scores determine independent matching and do not change the cohort.",
            "gt_rows_by_sample": wanted,
        },
        "overall": summarize(baseline, full),
        "by_class": {
            category: summarize(
                {key: value for key, value in baseline.items() if value["class"] == category},
                {key: value for key, value in full.items() if value["class"] == category},
            )
            for category in dataset.CLASSES
            if any(value["class"] == category for value in baseline.values())
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["overall"], indent=2), flush=True)
    print(f"Wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
