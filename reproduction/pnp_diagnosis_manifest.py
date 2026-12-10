"""Validate the delivered evidence and archive its provenance and local resource use."""
import hashlib
import pickle
import re
import shutil
from pathlib import Path

from reproduction.pnp_diagnosis_metrics import collect_metrics
from reproduction.run_pnp_result_diagnosis import (
    ASSETS, BASE, CHECKPOINT, CONFIG, EVALUATION, INFERENCE, JOINT, OFFICIAL,
    OFFICIAL_SHA, PREDICTIONS, REPORT, SELECTION, TRACE, WORK, read, validate_order, write,
)


def artifact(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest.hexdigest())


def config_signature(path):
    # Compare literal resolved configs after substituting only the run directory.
    text = path.read_text().replace(str(path.resolve().parent), "<work_dir>")
    return hashlib.sha256(text.encode()).hexdigest()


def temporal_evidence():
    # Trusted conversion output already authenticated by the S1 evaluator.
    infos_path = ASSETS / "infos/nuscenes_infos_val.pkl"
    rows = {r["token"]: r for r in pickle.loads(infos_path.read_bytes())["infos"]}
    ordered = [rows[t] for t in read(TRACE)["tokens"]]
    gaps, switches = [], 0
    for prev, curr in zip(ordered, ordered[1:]):
        gap = (curr["timestamp"] - prev["timestamp"]) / 1e6
        if gap <= 0:
            raise ValueError("Non-monotone S1 input timestamps")
        if prev["scene_token"] != curr["scene_token"]:
            switches += 1
            gaps.append(gap)
    if switches != 18 or min(gaps) <= 2:
        raise ValueError("Unexpected S1 scene transitions or time mask")
    return dict(fresh_model_process=True, per_frame_forced_reset=False,
                observed_scene_transitions=switches, min_transition_gap_seconds=min(gaps),
                instance_bank_max_time_interval_seconds=2, source="projects/mmdet3d_plugin/models/instance_bank.py",
                boundary_behavior="All observed scene transitions exceed the native 2 s injection/ID mask. "
                                  "InstanceBank.get still returns cached features and anchors; detection temp_gnn "
                                  "receives nonempty history without this attention mask. The frozen A and joint runs "
                                  "share this upstream behavior. Complete scene isolation and its effect on scores "
                                  "were not established; no alternate-protocol inference was performed.",
                temporal_attention_source="projects/mmdet3d_plugin/models/detection3d/detection3d_head.py",
                validation_infos=artifact(infos_path))


def verify_inputs():
    order = validate_order()
    prov = read(INFERENCE / "subset_provenance.json")
    evaluated = read(EVALUATION / "metrics.json")
    selection = read(Path(SELECTION))["S1"]["splits"]
    if (prov["checkpoint_sha256"] != OFFICIAL_SHA or Path(prov["checkpoint"]) != CHECKPOINT.resolve()
            or prov["sample_count"] != 765 or prov["scene_count"] != 19
            or evaluated["predictions_sha256"] != prov["predictions_sha256"]
            or prov["infos_sha256"] != selection["val"]["infos_sha256"]):
        raise ValueError("Official provenance mismatch")
    audit = next((l for l in (INFERENCE / "eval.log").read_text().splitlines()
                  if l.startswith("Checkpoint audit ")), "")
    if not re.search(r": 1324 tensors; missing=\[\]; unexpected=\[\]; shapes=\{\}$", audit):
        raise ValueError(f"Incomplete checkpoint load: {audit}")
    scored = read(EVALUATION / "results_nusc.json")["results"]
    if list(scored) != read(TRACE)["tokens"]:
        raise ValueError("Native evaluator order differs from the delivered token stream")
    canonical = config_signature(INFERENCE / "resolved_config.py")
    joint_runs = read(JOINT)["runs"]
    for group in joint_runs.values():
        previous = Path(group["A"]["inference_config"]["path"])
        if canonical != config_signature(previous):
            raise ValueError(f"Resolved config differs from previous A for {previous}")
    pairs = read(REPORT / "paired_forecast_results.json")
    required_pairs = {"J_uni_384-A_384", "A_384-A_official_0update", "J_uni_384-A_official_0update"}
    if (set(pairs["seeds"]) != {"seed0", "seed1"} or len(pairs["inputs"]) != 5
            or pairs["sample_sequence_sha256"] != order
            or pairs["inputs"]["A_official_0update"]["predictions"]["sha256"] != prov["predictions_sha256"]):
        raise ValueError("Paired results disagree with the delivered official predictions")
    for seed, group in pairs["seeds"].items():
        if set(group) != required_pairs:
            raise ValueError(f"Unexpected direct comparisons for {seed}")
        for pair_name, pair in group.items():
            expected = [name if name == "A_official_0update" else f"{name}_{seed}" for name in pair_name.split("-")]
            if [pair["treatment"], pair["reference"]] != expected or set(pair["classes"]) != {"car", "pedestrian"}:
                raise ValueError(f"Incorrect pair labels or classes for {seed}/{pair_name}")
        for family in ("A", "J_uni"):
            if pairs["inputs"][f"{family}_384_{seed}"]["predictions"] != joint_runs[seed][family]["predictions"]:
                raise ValueError(f"Unexpected paired input for {seed}/{family}")
    return order, audit, canonical


def write_resources():
    resource_path = REPORT / "resource_report.json"
    # Preserve the original measured run on subsequent analysis-only replays.
    initial = read(WORK / "initial_resources.json")
    inference_run = read(OFFICIAL / "inference_run.json")
    scoring_run = read(OFFICIAL / "evaluation_run.json")
    if resource_path.exists() and read(resource_path).get("inference_started_utc") == inference_run["start_utc"]:
        return
    free = shutil.disk_usage(".").free
    files = [p for p in WORK.rglob("*") if p.is_file()]
    # Count all new code and reports. Counting the complete edited tracking file
    # overestimates its small contribution; the bound allows for this report itself.
    code = list(Path("reproduction").glob("pnp_diagnosis_*.py")) + [
        Path("reproduction/run_pnp_result_diagnosis.py"), Path("projects/mmdet3d_plugin/apis/test.py")]
    docs = [p for p in REPORT.iterdir() if p.is_file() and p != resource_path]
    small = sum(p.stat().st_size for p in code + docs)
    runtime = sum(p.stat().st_size for p in files)
    upper = runtime + small + 16384
    if upper > 2 * 2**30 or free < 12 * 2**30:
        raise ValueError("Diagnosis exceeds resource budget")
    report = dict(
        start_free_bytes=initial["free_bytes"], end_free_bytes=free, free_space_floor_bytes=12 * 2**30,
        product_budget_bytes=2 * 2**30, new_run_tree_bytes=runtime, new_run_tree_files=len(files),
        code_and_reports_bytes_excluding_resource_json=small, total_product_bytes_upper_bound=upper,
        accounting="Logical file bytes in the dedicated work directory, scripts/trace and reports. "
                   "The bound counts the full edited API file and reserves 16 KiB for this report. "
                   "Existing inputs, external volume activity, Git object compression and shared runtime caches are excluded.",
        inference_started_utc=inference_run["start_utc"], inference_wall_s=inference_run["elapsed_wall_s"],
        native_scoring_wall_s=scoring_run["elapsed_wall_s"], inference_loop=read(INFERENCE / "inference_timing.json"),
        hardware=read(WORK / "hardware.json") if (WORK / "hardware.json").is_file() else None,
        new_training_runs=0, new_training_checkpoints=0, data_download_bytes=0,
        new_successful_full_s1_inferences=1,
        large_outputs=[dict(path=str(p), bytes=p.stat().st_size) for p in sorted(files)
                       if p.stat().st_size >= 2**20])
    write(resource_path, report)
    if resource_path.stat().st_size > 16384:
        raise RuntimeError("Resource report exceeds its accounting allowance")


def main():
    order, audit, config_digest = verify_inputs()
    rows, sources = collect_metrics()
    if len(rows) != 9:
        raise ValueError("Expected nine native metric rows")
    initial = read(WORK / "initial_resources.json")
    code_paths = [Path("reproduction/run_pnp_result_diagnosis.py"),
                  *sorted(Path("reproduction").glob("pnp_diagnosis_*.py")),
                  Path("projects/mmdet3d_plugin/apis/test.py")]
    anchors = sorted(Path("data/kmeans_eval").glob("*.npy"))
    if len(anchors) != 4:
        raise ValueError("Expected all four frozen evaluation anchors")
    anchors_record = [artifact(p) for p in anchors]
    expected_anchors = read(Path("data/kmeans_eval/manifest.json"))["arrays"]
    if {Path(a["path"]).name: a["sha256"] for a in anchors_record} != {
            k: v["sha256"] for k, v in expected_anchors.items()}:
        raise ValueError("Evaluation anchors differ from the official extraction record")
    temporal = temporal_evidence()
    infer_prov = read(INFERENCE / "subset_provenance.json")
    ledger = dict(
        status="DIAGNOSTIC_COMPLETE", official_result="A0_RESULT_EVALUATED",
        scope="DEVELOPMENT_SUBSET_RESULTS", branch="research/pnp-result-diagnosis-v1",
        base_commit=BASE,
        frozen_refs={"research/eb-pnp-v1": "b1d999a389111e0d4e7a168608fdd148ab392d5c",
                     "research/eb-pnp-v2": "3d766a848d97ba139d1476543d113826ccc27977",
                     "research/eb-pnp-v3": "014c3c8bc61585d8a6e0dc5ae90e54df3070087d",
                     "research/pnp-joint-refinement-v1": BASE},
        implementation=[artifact(p) for p in code_paths],
        new_training_runs=0, new_optimizer_updates=0, data_download_bytes=0, new_training_checkpoints=0,
        new_full_s1_inference_attempts=1, new_successful_full_s1_inferences=1,
        new_native_scores=1, new_dataset_splits=0,
        preexisting_predictions_search=dict(
            existing_s1_inference_or_scoring_provenance_count=initial["count_s1"],
            matched_official_sha_and_765_frames=initial["matching_official_s1_predictions"],
            remaining_predictions_without_subset_provenance=initial["other_prediction_paths"],
            verified_sizes="stage2_mini_scene: 40 selected infos; stage2_mini_val, local_mini_val "
                           "and both EB V1 S0 predictions: 81 native scored tokens each.",
            full_val_directory="work_dirs/stage2_trainval contained a data audit only"),
        official=dict(reference="A_official_0update", training_seed=None, inference_rng_seed=0,
            shared_across_seeds=True, local_updates=0, checkpoint_path=str(CHECKPOINT),
            checkpoint_realpath=str(CHECKPOINT.resolve()), load_audit=audit,
            checkpoint_hash_checked_in_both_native_invocations=True, explicit_strict_load=True,
            eval_mode=True, no_grad=True, batchnorm_training=False, optimizer_created=False,
            backend="original packed CUDA deformable aggregation", variant="A", anchors=anchors_record,
            source_config=artifact(CONFIG), inference_config=artifact(INFERENCE / "resolved_config.py"),
            scoring_config=artifact(EVALUATION / "resolved_config.py"),
            normalized_resolved_config_sha256=config_digest,
            resolved_config_check="Equivalent byte-for-byte to each A_384 inference config after replacing only work_dir.",
            prediction_provenance=artifact(INFERENCE / "subset_provenance.json"), temporal_state=temporal,
            predict_invocation=read(OFFICIAL / "inference_run.json"),
            score_invocation=read(OFFICIAL / "evaluation_run.json"),
            eval_source="tools/test.py / custom_multi_gpu_test, original native evaluator"),
        data=dict(manifest=artifact(SELECTION), stage="S1", training_frames_available=1503,
                  training_frames_optimized=0, development_scenes=19, development_frames=765,
                  scene_names=infer_prov["scenes"], validation_infos_sha256=infer_prov["infos_sha256"],
                  actually_delivered_order=artifact(TRACE), sample_sequence_sha256=order,
                  native_scoring_order_matches=True, all_six_archived_orders_match=True,
                  hash_definition="SHA256 UTF-8 sample tokens separated by LF, no final LF"),
        native_result_sources=sources,
        provenance_notes="Native metric and log records are checked against archived data. Large historical "
                         "checkpoint/prediction digests are inherited from pinned manifests; the four A/J_uni "
                         "predictions consumed by paired analysis and the shared official prediction are rehashed.",
        analyses=dict(rebuild_argv=[".venv/bin/python", "-m", "reproduction.run_pnp_result_diagnosis"],
            existing_predictions_pair_run=[".venv/bin/python","-m","reproduction.pnp_diagnosis_pairs",
                                           "--wait-official-seconds","1800"],
            metrics_command=[".venv/bin/python","-m","reproduction.pnp_diagnosis_metrics"],
            report_command=[".venv/bin/python","-m","reproduction.pnp_diagnosis_report"],
            statistics=artifact(REPORT / "paired_forecast_results.json"), native_table=artifact(REPORT / "metrics.csv")),
        inherited_decisions=["TASK_UTILITY_HYPOTHESIS_NOT_ESTABLISHED","STRUCTURAL_HYPOTHESIS_NOT_ESTABLISHED",
                             "INDEPENDENT_HOLDOUT_NOT_AVAILABLE"],
        limitations=["Repeatedly used S1 development split, no independent test evidence.",
                     "Native packed CUDA has known numeric nondeterminism; a single shared official inference.",
                     "Target-weighted scene bootstrap conditions on fixed weights and pair-specific matches; "
                     "it excludes training variability and correlations between scenes from a common recording.",
                     "96 and 384 updates use separately initialized training schedules."])
    write(REPORT / "experiment_manifest.json", ledger)
    write_resources()


if __name__ == "__main__":
    main()
