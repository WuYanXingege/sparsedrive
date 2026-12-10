"""Verify the frozen state interventions and produce the evidence and resource manifests."""
import csv
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys

from reproduction.pnp_diagnosis_manifest import artifact
from reproduction.run_pnp_state_protocol import (BASE, CONFIGS, MATRIX, OFFICIAL_SHA, ORDER, PREVIOUS,
                                                 REPORT, SELECTION, WORK, read, spec, verify_stage, write)


def actual_boundaries(tokens):
    selection = read(Path(SELECTION))["S1"]["splits"]["val"]
    mapping = {t: s["token"] for s in selection["scenes"] for t in s["sample_tokens"]}
    result = []
    for i, t in enumerate(tokens):
        if i == 0 or mapping[t] != mapping[tokens[i - 1]]:
            result.append((i, t, mapping[t]))
    if len(result) != 19 or len(mapping) != 765 or len({s for _, _, s in result}) != 19:
        raise ValueError("Unexpected S1 scene membership or continuity")
    return result


def scene_record(name):
    directory = WORK/name/"inference"
    raw = read(directory/"scene_audit.json")
    tokens = read(directory/"actual_sample_order.json")["tokens"]
    expected = actual_boundaries(tokens)
    actual = [(e["frame_index"], e["sample_token"], e["scene_token"]) for e in raw["events"]]
    if (raw["switches"] != 18 or raw["sequence_sha256"] != ORDER or actual != expected or
            any(e["first_frame"] != (i == 0) for i, e in enumerate(raw["events"]))):
        raise ValueError(f"Incorrect boundaries in {name}")
    fields = {}
    events = []
    previous = None
    for event in raw["events"]:
        before, after = event["empty_fields_before"], event["empty_fields_after"]
        components = list(raw["component_resets"]) + list(raw["temporal_dn"])
        if (set(after) != set(components) or event["previous_scene_token"] != previous
                or any(not v or not all(v.values()) for v in after.values())):
            raise ValueError(f"Incomplete pre-forward reset for {name}/{event['sample_token']}")
        previous = event["scene_token"]
        fields = {component: list(v) for component, v in after.items()}
        events.append(dict(frame_index=event["frame_index"], first_frame=event["first_frame"],
                           sample_token=event["sample_token"], scene_token=previous,
                           nonempty_before={k: [f for f, empty in d.items() if not empty] for k, d in before.items()},
                           empty_before_forward={k: all(v.values()) for k, v in after.items()}))
    return dict(source=artifact(directory/"scene_audit.json"), sequence_sha256=ORDER, actual_frame_count=len(tokens),
                first_frame_initializations=1, subsequent_scene_switches=18,
                history_fields_checked=fields, temporal_dn=raw["temporal_dn"], events=events)


def summarize_bn(name):
    path = WORK/name/"inference/bn_audit.json"
    b = read(path)
    ckpt, _, _ = spec(name)
    expected_fields = {"running_mean", "running_var", "num_batches_tracked"}
    keys = {key for module in b["bn_modules"].values() for key in module["buffer_keys"]}
    if (b["source_checkpoint_sha256"] != OFFICIAL_SHA or b["evaluated_checkpoint_sha256"] != ckpt["sha256"]
            or b["target_count"] != len(keys) or keys != set(b["target_buffers"])
            or any(key.rsplit(".", 1)[-1] not in expected_fields for key in keys)
            or b["parameter_sha256_before"] != b["parameter_sha256_after"]
            or b["non_target_buffer_sha256_before"] != b["non_target_buffer_sha256_after"]
            or b["target_sha256_after"] != b["target_sha256_end_of_inference"]
            or not all(b[k] for k in ("source_buffers_unchanged", "all_restored_values_verified",
                                      "parameters_unchanged", "non_target_buffers_unchanged"))):
        raise ValueError(f"BN buffer or frozen-state audit failed in {name}")
    by_field = {}
    for field in sorted(expected_fields):
        subset = [v for k,v in b["target_buffers"].items() if k.endswith("."+field)]
        by_field[field] = dict(keys=len(subset), differing_keys=sum(v["changed_elements"] > 0 for v in subset),
            differing_elements=sum(v["changed_elements"] for v in subset), elements=sum(v["elements"] for v in subset),
            max_abs_pre_intervention_difference=max(v["max_abs_delta"] for v in subset))
    return dict(b, source_audit=artifact(path), difference_summary=by_field)


def gpu_run_record(name):
    ckpt, seed, config = spec(name)
    root = WORK/name
    inf = root/"inference"
    score = root/"evaluation"
    verify_stage(name, "inference")
    verify_stage(name, "evaluation")
    provenance = read(inf/"subset_provenance.json")
    predictions = artifact(inf/"predictions.pkl")
    if predictions["sha256"] != provenance["predictions_sha256"]:
        raise ValueError(f"Prediction content differs for {name}")
    strict = next((l for l in (inf/"eval.log").read_text().splitlines() if l.startswith("Checkpoint audit ")), "")
    if not re.search(r": 1324 tensors; missing=\[\]; unexpected=\[\]; shapes=\{\}$", strict):
        raise ValueError(f"Missing strict load evidence for {name}")
    legacy = read(PREVIOUS/"experiment_manifest.json")["native_result_sources"][MATRIX[name][0]]
    historical_config = Path(legacy["predictions"]["path"]).parent/"resolved_config.py"
    def normalized(path):
        data = {k: v for k, v in runpy.run_path(str(path)).items() if not k.startswith("__")}
        for k in ("work_dir", "temporal_boundary_policy", "state_bn_source", "state_bn_source_sha256"):
            data.pop(k, None)
        data["data"]["test"].pop("work_dir", None)
        data["evaluation"].pop("dump_raw_results", None)
        return data
    if normalized(inf/"resolved_config.py") != normalized(historical_config):
        raise ValueError(f"Resolved config differs beyond prescribed changes: {name}")
    return dict(training_seed=None if name == "A0_SCENE" else seed, inference_rng_seed=seed,
                temporal_boundary_policy="scene_reset", source_checkpoint=ckpt,
                checkpoint_realpath=provenance["checkpoint"], official_bn_replacement=name.endswith("_BN0"),
                load_audit=strict, predictor_config=artifact(config),
                compared_legacy_config=artifact(historical_config), matched_legacy_outside_protocol_and_output_paths=True,
                resolved_inference_config=artifact(inf/"resolved_config.py"),
                resolved_scoring_config=artifact(score/"resolved_config.py"),
                predict_invocation=read(root/"inference_run.json"), native_score_invocation=read(root/"evaluation_run.json"),
                prediction_provenance=artifact(inf/"subset_provenance.json"), predictions=predictions,
                actual_tokens=artifact(inf/"actual_sample_order.json"), actual_sequence_sha256=ORDER,
                scoring_order_sha256=ORDER, native_metrics=artifact(score/"metrics.json"),
                inference_log=artifact(inf/"eval.log"), native_scoring_log=artifact(score/"eval.log"))


def implementation_files():
    return sorted(list(Path("reproduction").glob("pnp_state_*.py"))+[
        Path("reproduction/run_pnp_state_protocol.py"), Path("tools/test.py"),
        Path("projects/mmdet3d_plugin/apis/test.py"), Path("projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py"),
        *CONFIGS.glob("*.py")])


def resources(runs):
    path = REPORT/"resource_report.json"
    start = read(WORK/"start.json")
    # Subsequent analysis-only runs retain the original disk snapshot.
    old = read(path) if path.exists() else {}
    free = old.get("end_free_bytes") if old.get("start_utc") == start["utc"] else None
    files = sorted(p for p in WORK.rglob("*") if p.is_file())
    if not free:
        free = shutil.disk_usage(".").free
    work = sum(p.stat().st_size for p in files)
    code_docs = implementation_files() + [p for p in REPORT.iterdir() if p.is_file() and p != path]
    small = sum(p.stat().st_size for p in code_docs)
    bound = work + small + 32*1024
    samples = [start["free_bytes_first_check"], free]
    items = {}
    for n,r in runs.items():
        inf, score = r["predict_invocation"], r["native_score_invocation"]
        samples.extend([inf["free_bytes_before"],inf["free_bytes_after"],score["free_bytes_before"],score["free_bytes_after"]])
        items[n] = dict(inference_wall_s=inf["elapsed_wall_s"],native_scoring_wall_s=score["elapsed_wall_s"],
                        inference_loop=read(WORK/n/"inference/inference_timing.json"),
                        gpu_command_start_utc=inf["started_utc"],gpu_command_end_utc=inf["finished_utc"],
                        cpu_score_start_utc=score["started_utc"],cpu_score_end_utc=score["finished_utc"])
    if min(samples) < 12*2**30 or bound > 4*2**30:
        raise ValueError("Resource budget exceeded")
    write(path, dict(start_utc=start["utc"],start_free_bytes=start["free_bytes_first_check"],end_free_bytes=free,
        lowest_sampled_free_bytes=min(samples),budget_bytes=4*2**30,reserve_bytes=12*2**30,
        dedicated_work_dir_logical_bytes=work,small_code_and_reports_excluding_this_report_bytes=small,
        total_product_bytes_upper_bound=bound,
        accounting="Logical files in this run directory, code and report directory. All edited source files counted in full, "
                   "32 KiB reserved for this resource report. Read-only legacy assets, Git internals, shared libraries "
                   "and ordinary runtime caches excluded. Free bytes sampled at stage boundaries.",
        runs=items, hardware=read(WORK/"hardware.json") if (WORK/"hardware.json").is_file() else None,
        bounded_probe_file_bytes=sum(p.stat().st_size for p in (WORK/"probe").glob("*") if p.is_file()),
        large_outputs=[dict(path=str(p),bytes=p.stat().st_size) for p in files if p.stat().st_size>=2**20],
        new_full_inferences=len(items),new_training_runs=0,new_training_checkpoints=0,data_download_bytes=0))
    if path.stat().st_size > 32*1024:
        raise ValueError("Resource file exceeds accounting allowance")


def main():
    previous = read(PREVIOUS/"experiment_manifest.json")
    if not (REPORT/"paired_forecast_results.json").exists():
        raise RuntimeError("Run the native metrics and direct pairs step first")
    runs = {n:gpu_run_record(n) for n in MATRIX}
    scenes = {n:scene_record(n) for n in MATRIX}
    bn = {n:summarize_bn(n) for n in MATRIX if n.endswith("_BN0")}
    probe_path = WORK/"probe/boundary_probe.json"
    probe = read(probe_path)
    if not (probe["initial_persistent_state_sha256"] == probe["after_reset_persistent_state_sha256"] ==
            probe["final_persistent_state_sha256"] and probe["full_s1_inferences"] == 0):
        raise ValueError("Probe persistent state changed")
    if probe["reset_event"] != read(WORK/"A0_SCENE/inference/scene_audit.json")["events"][1]:
        raise ValueError("Full official run and bounded replay saw different first scene transitions")
    pairs = read(REPORT/"paired_forecast_results.json")
    if (set(pairs["seeds"])!={"seed0","seed1"} or any(len(g)!=3 for g in pairs["seeds"].values())
            or pairs["sample_sequence_sha256"] != ORDER or set(pairs["inputs"]) != set(runs)
            or any(pairs["inputs"][n]["predictions"]["sha256"] != r["predictions"]["sha256"] for n,r in runs.items())):
        raise ValueError("Expected six direct forecast pairs")
    if any(artifact(a["path"]) != a for a in previous["official"]["anchors"]):
        raise ValueError("The four evaluation anchors differ from the frozen references")
    with (REPORT/"metrics.csv").open() as stream:
        if len(list(csv.DictReader(stream))) != 8:
            raise ValueError("Expected three legacy and five new native rows")
    with (REPORT/"metric_deltas.csv").open() as stream:
        if len(list(csv.DictReader(stream))) != 9:
            raise ValueError("Expected nine fixed native comparisons")
    write(REPORT/"state_intervention_audit.json",dict(
        state_scope="Boundary events are from delivered real batches before model forward; natural empty histories validated.",
        real_frame_probe=dict(evidence=artifact(probe_path),result=probe,first_transition_matches_full_run=True),
        scene_interventions=scenes, official_bn_interventions=bn))
    previous_refs=previous["frozen_refs"].copy()
    previous_refs["research/pnp-result-diagnosis-v1"]=BASE
    repeat_attempts={str(p):read(p) for pattern in ("*/inference_failure_*.json","*/evaluation_failure_*.json","probe/attempt_*.json")
                     for p in WORK.glob(pattern)}
    subprocess.run([sys.executable,"-m","reproduction.pnp_state_report"],check=True)
    write(REPORT/"experiment_manifest.json",dict(
        status="STATE_PROTOCOL_DIAGNOSIS_COMPLETE",base_commit=BASE,branch="research/pnp-state-protocol-v1",
        scope="DEVELOPMENT_SUBSET_RESULTS",protected_references=previous_refs,
        previous_manifest=artifact(PREVIOUS/"experiment_manifest.json"),protocol=artifact(REPORT/"protocol.md"),
        report=artifact(REPORT/"README.md"),
        implementation=[artifact(p) for p in implementation_files()],
        data=dict(stage="S1",frames=765,scenes=19,sequence_sha256=ORDER,selection=artifact(SELECTION),
                  val_infos_sha256=previous["data"]["validation_infos_sha256"],backend="original packed CUDA"),
        runs=runs, reference_rows={k:previous["native_result_sources"][k] for k in
            ("A_official_0update","A_384_seed0","A_384_seed1")},
        anchor_records=previous["official"]["anchors"],start_in_dedicated_directory=read(WORK/"start.json"),
        new_successful_full_inferences=len(runs),new_native_scores=len(runs),new_training_runs=0,
        new_training_updates=0,new_full_checkpoints=0,data_download_bytes=0,retries=repeat_attempts,
        bounded_probe_command=[".venv/bin/python","-m","reproduction.pnp_state_probe"],
        bounded_probe_successes=1, experiment_command=[".venv/bin/python","-m","reproduction.run_pnp_state_protocol","--stage","suite"],
        analysis_command=[".venv/bin/python","-m","reproduction.run_pnp_state_protocol","--stage","analysis"],
        statistical_outputs=[artifact(REPORT/p) for p in ("metrics.csv","metric_deltas.csv","paired_forecast_results.json","state_intervention_audit.json")],
        archived_decisions=previous["inherited_decisions"],
        limitations=["Native packed-CUDA forward passes can differ numerically; no repeated full inference.",
                     "Historical training remains unchanged; inference-only official BN buffers are a state intervention.",
                     "No BN0 arm under legacy: main effects and interaction cannot be separately estimated.",
                     "Shared official reference, two training seeds, correlated development scenes and fixed-weight scene bootstrap."]))
    resources(runs)


if __name__ == "__main__":
    main()
