"""Compute direct common-GT forecast contrasts on the fixed S1 development split."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from mmcv import Config
from mmdet.datasets import build_dataset

import projects.mmdet3d_plugin  # register the archived SparseDrive dataset
from reproduction.check_eb_pnp_low_confidence import observations
from reproduction.checkpoints import sha256
from reproduction.eb_pnp_v2_stats import write_json
from reproduction.joint_pnp_forecast import compare, eligible_targets


ARCHIVE = Path("docs/research/pnp_joint_refinement_v1/experiment_manifest.json")
# Artifact registered at 5d9066cae37b3ad57fb0251fc34600828ef93935.
ARCHIVE_SHA = "6ee588471fbc617b0db47ba71a286145c94414b04bc42a3096d2a387d5fa2ec9"
OFFICIAL = "A_official_0update"
SCOPE = "DEVELOPMENT_SUBSET_RESULTS"
DEFAULT_PREDICTION = Path("work_dirs/pnp_result_diagnosis_v1/official/inference/predictions.pkl")
DEFAULT_OUTPUT = Path("docs/research/pnp_result_diagnosis_v1/paired_forecast_results.json")


def read(path):
    return json.loads(Path(path).read_text())


def checked_file(record):
    path = Path(record["path"])
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"File differs from the fixed archive: {path}")
    return path


def check_provenance(provenance, selection, checkpoint_digest):
    expected = {
        "scope": SCOPE,
        "version": "v1.0-trainval",
        "sample_count": selection["sample_count"],
        "scene_count": selection["scene_count"],
        "scenes": sorted(scene["name"] for scene in selection["scenes"]),
        "infos_sha256": selection["infos_sha256"],
        "checkpoint_sha256": checkpoint_digest,
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError(f"Prediction provenance mismatch in field {key}")


def archived_input(run, selection, order_digest):
    provenance = read(checked_file(run["inference_provenance"]))
    check_provenance(provenance, selection, run["final_checkpoint"]["sha256"])
    record = run["predictions"]
    if provenance["predictions_sha256"] != record["sha256"]:
        raise ValueError(f"Archive and inference provenance disagree: {record['path']}")
    if run["scored_sample_sequence_sha256"] != order_digest or run["seed"] != provenance["seed"]:
        raise ValueError(f"Archived S1 order or seed differs: {record['path']}")
    checked_file(record)
    return dict(predictions=record, provenance=run["inference_provenance"]["path"],
                checkpoint_sha256=provenance["checkpoint_sha256"],
                order_source="fixed archive scored_sample_sequence_sha256")


def matched_values(dataset, record, count):
    # observations maps the original tensors to CPU and releases the pickle on return.
    values, total, shape = observations(dataset, Path(record["predictions"]["path"]), wanted=None)
    if total != count or shape != [6, 12, 2]:
        raise ValueError(f"Unexpected complete-future cohort or trajectory shape in {record}")
    return values


def pair_result(matched, eligible, scenes, treatment, reference):
    classes = compare(matched, eligible, scenes, treatment=treatment, reference=reference)
    for row in classes.values():
        row["treatment_only"] = row["matched"][treatment] - row["common"]
        row["reference_only"] = row["matched"][reference] - row["common"]
        row["union_matched"] = row["common"] + row["treatment_only"] + row["reference_only"]
    return dict(treatment=treatment, reference=reference, classes=classes)


def official_input(path, selection, order, checkpoint_digest, trace):
    provenance_path = path.parent / "subset_provenance.json"
    provenance = read(provenance_path)
    check_provenance(provenance, selection, checkpoint_digest)
    digest = sha256(path)
    if digest != provenance["predictions_sha256"]:
        raise ValueError(f"Official prediction differs from inference provenance: {path}")
    order_path = trace or path.parent / "actual_sample_order.json"
    if order_path.exists() or trace is not None:
        actual = read(order_path)
        tokens = actual["tokens"]
        if actual["sequence_sha256"] != hashlib.sha256("\n".join(tokens).encode()).hexdigest():
            raise ValueError(f"Official token trace and its recorded digest disagree: {order_path}")
    else:
        order_path = path.parent.parent / "evaluation/results_nusc.json"
        tokens = list(read(order_path)["results"])
    if tokens != order:
        raise ValueError(f"Official and archived S1 frame order differ: {order_path}")
    record = dict(path=os.path.relpath(path), bytes=path.stat().st_size, sha256=digest)
    return dict(predictions=record, provenance=os.path.relpath(provenance_path),
                checkpoint_sha256=checkpoint_digest, order_source=os.path.relpath(order_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--official-prediction", type=Path, default=DEFAULT_PREDICTION)
    source.add_argument("--without-official", action="store_true",
                        help="Compute the two J_uni versus A pairs if official predictions are unavailable.")
    parser.add_argument("--official-token-trace", type=Path,
                        help="Actual inference trace with tokens and sequence_sha256. Defaults to "
                             "actual_sample_order.json next to the pickle, then native results_nusc.json.")
    parser.add_argument("--wait-official-seconds", type=int, default=0,
                        help="After the archive contrasts, allow this long for an in-progress official "
                             "inference to register its prediction digest.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if sha256(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError(f"Fixed experiment manifest has changed: {ARCHIVE}")
    archive = read(ARCHIVE)
    selection = read(checked_file(archive["dataset_manifest"]))["S1"]["splits"]["val"]
    cfg = Config.fromfile(str(checked_file(archive["runs"]["seed0"]["A"]["inference_config"])))
    test_config = cfg.data.test.copy()
    test_config.pop("work_dir", None)
    if (test_config.type != "NuScenes3DDataset" or cfg.model.head.variant != "A"
            or sha256(test_config.ann_file) != selection["infos_sha256"]
            or archive["validation_infos_sha256"] != selection["infos_sha256"]):
        raise ValueError("Archived test config differs from the S1 dataset definition")
    dataset = build_dataset(test_config)
    scenes, eligible, count = eligible_targets(dataset, selection)
    order = list(scenes)
    num_scenes = len(set(scenes.values()))
    if len(order) != selection["sample_count"] or num_scenes != selection["scene_count"]:
        raise ValueError("Dataset sizes and fixed S1 selection disagree")
    order_digest = hashlib.sha256("\n".join(order).encode()).hexdigest()

    report = dict(
        scope=SCOPE, independent_holdout="INDEPENDENT_HOLDOUT_NOT_AVAILABLE",
        status="DIAGNOSTIC_PARTIAL_BLOCKED" if args.without_official else "ALL_SIX_PAIRS_COMPUTED",
        frames=len(order), scenes=num_scenes, sample_sequence_sha256=order_digest,
        dataset_manifest=archive["dataset_manifest"], validation_infos_sha256=selection["infos_sha256"],
        archive=dict(path=str(ARCHIVE), sha256=ARCHIVE_SHA),
        matching="Independent framewise one-to-one Hungarian matches on same-class decoded centers; "
                 "score >= 0.2 and current LiDAR XY center distance <= 2 m. No upper score cutoff. "
                 "Eligible observations have all 12 future steps valid. Pair membership is the direct "
                 "intersection by (sample token, get_ann_info row index).",
        error="6 decoded modes, 12 time steps, XY in metres. GT increments accumulated once and "
              "translated by the current LiDAR center. minADE minimizes mean stepwise L2; "
              "minFDE independently minimizes last-step L2. Difference = treatment minus reference.",
        coverage="common_over_eligible uses all eligible class GT observations; "
                 "common_over_union_matched uses the union of matched eligible GT. "
                 "common_frames and common_scenes count distinct contributors in each intersection.",
        bootstrap="Within each pair/class, 2000 paired scene-cluster draws with replacement, RNG seed 0. "
                  "The pooled target-weighted mean difference uses the same target in both models. "
                  "95% percentile intervals condition on fixed weights and matching. They omit training "
                  "randomness and may retain between-scene correlation from the same recording.",
        official_reference="One shared zero-update checkpoint and prediction across both seeds; "
                           "this provides one official reference. Each contrast has its own GT intersection. "
                           "This diagnostic and native EPA use different protocols.",
        inputs={}, seeds={})

    matched = {}
    for seed, runs in archive["runs"].items():
        a, u = f"A_384_{seed}", f"J_uni_384_{seed}"
        for name, archived_name in ((a, "A"), (u, "J_uni")):
            record = archived_input(runs[archived_name], selection, order_digest)
            report["inputs"][name] = record
            matched[name] = matched_values(dataset, record, count)
        pair = pair_result(matched, eligible, scenes, u, a)
        report["seeds"][seed] = {"J_uni_384-A_384": pair}
        print(json.dumps(pair), flush=True)

    if not args.without_official:
        if args.wait_official_seconds > 0:
            deadline = time.monotonic() + args.wait_official_seconds
            provenance_path = args.official_prediction.parent / "subset_provenance.json"
            while time.monotonic() < deadline:
                if provenance_path.is_file():
                    try:
                        if read(provenance_path).get("predictions_sha256"):
                            break
                    except json.JSONDecodeError:
                        pass  # Provenance is being finalized by the inference writer.
                time.sleep(2)
        record = official_input(args.official_prediction, selection, order, archive["official_stage2"]["sha256"],
                                args.official_token_trace)
        report["inputs"][OFFICIAL] = record
        matched[OFFICIAL] = matched_values(dataset, record, count)
        for seed, pairs in report["seeds"].items():
            for name in ("A_384", "J_uni_384"):
                pairs[f"{name}-{OFFICIAL}"] = pair_result(matched, eligible, scenes, f"{name}_{seed}", OFFICIAL)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
