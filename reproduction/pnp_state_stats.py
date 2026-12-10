"""Native S1 contrasts and direct common-GT comparisons for the frozen state interventions."""
import argparse
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import subprocess

from reproduction.pnp_diagnosis_metrics import METRIC_KEYS, frozen, order_hash, planning_horizons

BASE = "502b12afc7dc34e81dc34eb9b9db540c98ea89ab"
PREVIOUS = "docs/research/pnp_result_diagnosis_v1/experiment_manifest.json"
ORDER_SHA = "7c86a5f810337452e8bfcf4dda48cf3716a301d7d90a4b4d4337fa9544b82aff"
WORK = Path("work_dirs/pnp_state_protocol_v1")
REPORT = Path("docs/research/pnp_state_protocol_v1")
LEGACY = {
    "A0_LEGACY": "A_official_0update",
    "A384_S0_LEGACY": "A_384_seed0",
    "A384_S1_LEGACY": "A_384_seed1",
}
# Each new arm is linked to its archived source checkpoint. BN0 is an in-memory intervention.
NEW = {
    "A0_SCENE": "A0_LEGACY",
    "A384_S0_SCENE": "A384_S0_LEGACY",
    "A384_S1_SCENE": "A384_S1_LEGACY",
    "A384_S0_SCENE_BN0": "A384_S0_LEGACY",
    "A384_S1_SCENE_BN0": "A384_S1_LEGACY",
}


def read(path):
    return Path(path).read_text(encoding="utf-8")


def json_at(path):
    return json.loads(read(path))


def fixed_csv(record):
    path = record["path"]
    contents = subprocess.check_output(["git", "show", f"{BASE}:{path}"])
    if hashlib.sha256(contents).hexdigest() != record["sha256"]:
        raise ValueError(f"The pinned metric table disagrees with its manifest: {path}")
    return {row["model"]: row for row in csv.DictReader(io.StringIO(contents.decode()))}


def input_context():
    base = frozen(BASE, PREVIOUS)
    if base["data"]["sample_sequence_sha256"] != ORDER_SHA or base["scope"] != "DEVELOPMENT_SUBSET_RESULTS":
        raise ValueError("Unexpected archived validation scope or frame order")
    return base


def model_source(base, arm):
    source = LEGACY[NEW.get(arm, arm)]
    return base["native_result_sources"][source]


def load_inference(base, arm):
    directory = WORK / arm / "inference"
    prov = json_at(directory / "subset_provenance.json")
    source = model_source(base, arm)
    expected = {
        "scope": base["scope"], "version": "v1.0-trainval",
        "seed": source["inference_rng_seed"], "scene_count": 19, "sample_count": 765,
        "scenes": base["data"]["scene_names"], "checkpoint_sha256": source["checkpoint"]["sha256"],
        "infos_sha256": base["data"]["validation_infos_sha256"],
    }
    if any(prov.get(key) != value for key, value in expected.items()) or not prov.get("predictions_sha256"):
        raise ValueError(f"Incomplete or incorrect inference provenance for {arm}")
    trace = json_at(directory / "actual_sample_order.json")
    tokens = trace["tokens"]
    order = hashlib.sha256("\n".join(tokens).encode()).hexdigest()
    if len(tokens) != 765 or len(set(tokens)) != 765 or not (order == trace["sequence_sha256"] == ORDER_SHA):
        raise ValueError(f"Incorrect actual sample order for {arm}")
    scene = json_at(directory / "scene_audit.json")
    if (scene["policy"], scene["frames"], scene["switches"], scene["scene_count"], scene["sequence_sha256"]) != (
            "scene_reset", 765, 18, 19, ORDER_SHA):
        raise ValueError(f"Missing or incorrect temporal intervention for {arm}")
    bn_file = directory / "bn_audit.json"
    if arm.endswith("_BN0"):
        bn = json_at(bn_file)
        if (bn["source_checkpoint_sha256"] != model_source(base, "A0_SCENE")["checkpoint"]["sha256"]
                or not all(bn[k] for k in ("parameters_unchanged", "non_target_buffers_unchanged",
                                           "all_restored_values_verified", "restored_buffers_unchanged_during_inference"))):
            raise ValueError(f"BN state intervention audit failed for {arm}")
    elif bn_file.exists():
        raise ValueError(f"Unexpected BN intervention for {arm}")
    return prov, tokens


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def arm_info(arm, archived):
    legacy = arm in LEGACY
    historical = archived[LEGACY[NEW.get(arm, arm)]]
    return dict(model=arm, training_seed=historical["training_seed"],
                effective_updates=historical["effective_updates"],
                temporal_boundary_policy="legacy" if legacy else "scene_reset",
                bn_buffers="official" if arm.startswith("A0_") or arm.endswith("_BN0") else "adapted",
                result_source="")


def official_contrasts(seed):
    scene = f"A384_S{seed}_SCENE"
    bn = scene + "_BN0"
    return {"scene_minus_official": (scene, "A0_SCENE"),
            "official_bn_minus_native_bn": (bn, scene),
            "official_bn_minus_official": (bn, "A0_SCENE")}


def native_metrics(base):
    table = base["analyses"]["native_table"]
    archived = fixed_csv(table)
    # Preserve all original native numeric columns, including logged planning horizon display precision.
    metadata = {"model", "training_seed", "effective_updates", "result_source"}
    columns = [k for k in archived["A_official_0update"] if k not in metadata]
    rows = {}
    for arm, old in LEGACY.items():
        row = arm_info(arm, archived)
        row["result_source"] = f"{BASE}:{table['path']}#model={old}"
        rows[arm] = dict(row, **{k: archived[old][k] for k in columns})

    for arm in NEW:
        prov, _ = load_inference(base, arm)
        directory = WORK / arm / "evaluation"
        metrics_path = directory / "metrics.json"
        raw = json_at(metrics_path)
        for key in ("scope", "version", "scenes", "scene_count", "sample_count", "checkpoint_sha256",
                    "seed", "infos_sha256", "predictions_sha256"):
            if raw.get(key) != prov[key]:
                raise ValueError(f"{arm}: native metrics provenance differs from inference at {key}")
        if order_hash(directory / "results_nusc.json") != ORDER_SHA:
            raise ValueError(f"Incorrect native scoring order in {directory}")
        values = raw["metrics"]
        scores = {col: values[key] for col, key in METRIC_KEYS.items()}
        scores["EPA_macro"] = (scores["car_EPA"] + scores["pedestrian_EPA"]) / 2
        scores.update({k: v for k, v in values.items() if k not in METRIC_KEYS.values()})
        scores.update(planning_horizons(directory / "eval.log", values))
        if set(scores) != set(columns):
            raise ValueError(f"Native metric schema differs for {arm}: {set(scores) ^ set(columns)}")
        row = arm_info(arm, archived)
        row["result_source"] = f"{metrics_path}#/metrics"
        rows[arm] = dict(row, **{k: scores[k] for k in columns})

    contrasts = [("scene_reset_minus_legacy", arm, NEW[arm]) for arm in NEW if not arm.endswith("_BN0")]
    for seed in (0, 1):
        contrasts.append(("official_bn_minus_native_bn", *official_contrasts(seed)["official_bn_minus_native_bn"]))
    for seed in (0, 1):
        pairs = official_contrasts(seed)
        contrasts.extend(("adapted_minus_official", *pairs[key]) for key in ("scene_minus_official", "official_bn_minus_official"))
    deltas = []
    for name, treatment, reference in contrasts:
        row = dict(comparison=name, treatment=treatment, reference=reference)
        for k in columns:
            a, b = rows[treatment][k], rows[reference][k]
            row[k] = None if a in ("", None) or b in ("", None) else Decimal(str(a)) - Decimal(str(b))
        deltas.append(row)
    write_csv(REPORT / "metrics.csv", list(rows.values()))
    write_csv(REPORT / "metric_deltas.csv", deltas)


def common_gt(base):
    from mmcv import Config
    from mmdet.datasets import build_dataset

    from reproduction.checkpoints import sha256
    from reproduction.eb_pnp_v2_stats import write_json
    from reproduction.joint_pnp_forecast import eligible_targets
    from reproduction.pnp_diagnosis_pairs import checked_file, matched_values, official_input, pair_result

    # Use the exact S1 GT pipeline already linked to the legacy A0 protocol.
    val = json_at(checked_file(base["data"]["manifest"]))["S1"]["splits"]["val"]
    cfg = Config.fromfile(str(checked_file(base["official"]["inference_config"])))
    test = cfg.data.test.copy()
    test.pop("work_dir", None)
    if cfg.model.head.variant != "A" or test.type != "NuScenes3DDataset":
        raise ValueError("Unexpected archived S1 dataset or model")
    if sha256(test.ann_file) != val["infos_sha256"]:
        raise ValueError("Validation infos disagree with the frozen S1 selection")
    dataset = build_dataset(test)
    scenes, eligible, total = eligible_targets(dataset, val)
    order = list(scenes)
    if (len(order) != 765 or len(set(scenes.values())) != 19 or
            hashlib.sha256("\n".join(order).encode()).hexdigest() != ORDER_SHA):
        raise ValueError("GT dataset order differs from the frozen S1 stream")

    previous_pairs = frozen(BASE, "docs/research/pnp_result_diagnosis_v1/paired_forecast_results.json")
    result = {k: previous_pairs[k] for k in ("scope", "independent_holdout", "frames", "scenes",
                      "sample_sequence_sha256", "dataset_manifest", "validation_infos_sha256",
                      "matching", "error", "coverage", "bootstrap")}
    result.update(temporal_boundary_policy="scene_reset", status="ALL_SIX_PAIRS_COMPUTED",
                  shared_official_reference="A0_SCENE", inputs={}, seeds={})
    matches = {}
    for arm in NEW:
        prov, tokens = load_inference(base, arm)
        if tokens != order:
            raise ValueError(f"GT and delivered tokens differ for {arm}")
        directory = WORK / arm / "inference"
        record = official_input(directory / "predictions.pkl", val, order, prov["checkpoint_sha256"],
                                directory / "actual_sample_order.json")
        # The archived helper loads this pickle onto CPU, computes all eligible matches, then releases it.
        matches[arm] = matched_values(dataset, record, total)
        result["inputs"][arm] = record
    for seed in (0, 1):
        result["seeds"][f"seed{seed}"] = {
            key: pair_result(matches, eligible, scenes, treatment, reference)
            for key, (treatment, reference) in official_contrasts(seed).items()
        }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / "paired_forecast_results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "metrics", "pairs"), default="all")
    args = parser.parse_args()
    base = input_context()
    if args.stage in ("metrics", "all"):
        native_metrics(base)
        print("Wrote 8 native rows and 9 prespecified contrasts", flush=True)
    if args.stage in ("pairs", "all"):
        common_gt(base)
        print("Wrote 6 direct pairs with 12 class comparisons", flush=True)


if __name__ == "__main__":
    main()
