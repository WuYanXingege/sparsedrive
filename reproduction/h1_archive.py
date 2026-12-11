"""Assemble the H1 provenance and resource reports after native scoring and direct comparisons."""
from datetime import datetime
import json
from pathlib import Path
import re
import shutil

from reproduction.h1_resources import file_bytes
from reproduction.pnp_diagnosis_manifest import config_signature
from reproduction.run_h1 import (ARMS, ASSETS, BASE, CONFIG, LOCK, PREVIOUS, REPORT, WORK,
                                  artifact, preregistration, read, sources, validate, write)


def archive():
    lock = read(LOCK)
    commit = preregistration()
    selected = sources()
    runs = {}
    timings = {}
    config_signatures = set()
    for name in ARMS:
        directory = WORK/name
        inf = directory/"inference"
        score = directory/"evaluation"
        pred = artifact(inf/"predictions.pkl")
        provenance = validate(name, "inference")
        validate(name, "evaluation")
        if provenance["predictions_sha256"] != pred["sha256"]:
            raise ValueError(f"Stale prediction for {name}")
        audit = next((s for s in (inf/"eval.log").read_text().splitlines() if s.startswith("Checkpoint audit ")), "")
        if not re.search(r": 1324 tensors; missing=\[\]; unexpected=\[\]; shapes=\{\}$",audit):
            raise ValueError(f"Missing strict load evidence for {name}")
        infer_run = read(directory/"inference_run.json")
        score_run = read(directory/"evaluation_run.json")
        config_signatures.add(config_signature(inf/"resolved_config.py"))
        if artifact(selected[name]["source_checkpoint"]["path"]) != selected[name]["source_checkpoint"]:
            raise ValueError(f"Checkpoint digest changed during evaluation for {name}")
        if any(r["preregistration"] != commit or r["exit_code"] for r in (infer_run,score_run)):
            raise ValueError(f"Missing preregistration or run completion for {name}")
        runs[name] = dict(selected[name], strict_load=audit, bn_intervention=False, predictions=pred,
            inference= infer_run, evaluation=score_run, sequence_sha256=lock["sample_sequence_sha256"],
            resolved_inference_config=artifact(inf/"resolved_config.py"), resolved_native_score_config=artifact(score/"resolved_config.py"),
            delivered_order=artifact(inf/"actual_sample_order.json"), scene_boundaries=artifact(inf/"scene_audit.json"),
            inference_provenance=artifact(inf/"subset_provenance.json"), inference_log=artifact(inf/"eval.log"),
            native_scoring_log=artifact(score/"eval.log"), native_metrics=artifact(score/"metrics.json"),
            native_score_outputs=[artifact(p) for p in sorted(score.glob("*.json"))
                                  if p.name not in ("metrics.json","subset_provenance.json")])
        timings[name] = dict(inference_s=infer_run["elapsed_s"],native_scoring_s=score_run["elapsed_s"],
                             native_inference_profile=read(inf/"inference_timing.json"))
    if len(config_signatures) != 1:
        raise ValueError("Resolved inference configurations differ between frozen models")
    code = sorted([*Path("reproduction").glob("h1_*.py"), Path("reproduction/run_h1.py"), CONFIG,
                   Path("scripts/eval_nuscenes_keyframe_subset.py"),Path("scripts/audit_nuscenes_keyframe_subset.py")])
    failures = {str(p):read(p) for p in sorted(WORK.glob("*/**/*_failed_*.json"))}
    workstart = read(WORK/"start.json")
    download_path=REPORT/"download_manifest.json"
    download_record=artifact(download_path)
    download=read(download_path)
    metered=download["actual_http_body_bytes_including_failed_attempts"]
    possible_interrupted=download["unknown_interrupted_response_upper_bound_bytes"]
    if (download["missing_sensor_count"] or download["status"]!="FROZEN_SENSOR_AND_CAN_FILES_VERIFIED"
            or metered+possible_interrupted > workstart["network_limit_bytes"]
            or lock["acquisition_check"]["download_manifest_sha256"] != download_record["sha256"]):
        raise ValueError("Incomplete or over-budget acquisition")
    parent = read(PREVIOUS)
    anchors = [artifact(a["path"]) for a in parent["anchor_records"]]
    if anchors != parent["anchor_records"]:
        raise ValueError("Official evaluation anchor arrays have changed")
    write(REPORT/"experiment_manifest.json", dict(status="NEW_RECORDING_HOLDOUT_EVALUATED",
        base_commit=BASE,branch="research/pnp-recording-holdout-v1",preregistration_commit=commit,
        measurement_role="Fixed-weight evaluation on project-held-out recording logs, official val subset.",
        models=selected,runs=runs,input_data=artifact(LOCK),download=download_record,
        resolved_config_signature_excluding_workdir=next(iter(config_signatures)),
        primary_metric="(car_EPA + pedestrian_EPA)/2; A384_S0_H1 - A0_H1 and A384_S1_H1 - A0_H1",
        native_metric_table=artifact(REPORT/"metrics.csv"),paired_forecasts=artifact(REPORT/"paired_forecast_results.json"),
        report=artifact(REPORT/"README.md"),protocol=artifact(REPORT/"protocol.md"),config=artifact(CONFIG),
        implementation=[artifact(p) for p in code],official_anchor_files=anchors,
        new_training_runs=0,new_optimizer_updates=0,new_full_checkpoints=0,new_successful_full_h1_inferences=len(runs),
        new_s1_inferences=0, new_h1_native_evaluations=len(runs), model_stage_failures=failures,
        source_project_decisions=parent["archived_decisions"],holdout_reuse_disclosure_required=True,
        command=[".venv/bin/python","-m","reproduction.run_h1","--stage","suite"]))
    # Sampled free space includes the repository as well as the dedicated output trees.
    free=shutil.disk_usage(".").free
    samples=read(WORK/"volume_samples.json")
    initial=workstart["first_free_bytes"]
    highwater=max(samples["max_sampled_volume_delta_bytes"], initial-free)
    dedicated=file_bytes(ASSETS)+file_bytes(WORK)+file_bytes(REPORT)
    if free<workstart["free_floor_bytes"] or highwater>workstart["disk_limit_bytes"] or dedicated>workstart["disk_limit_bytes"]:
        raise RuntimeError("Resource accounting exceeds the task budget")
    start_time=datetime.fromisoformat(workstart["start_utc"])
    first_eval=min(datetime.fromisoformat(r["inference"]["started_utc"]) for r in runs.values())
    nic = {face:{key:samples["latest_uplink"][face][key] - values[key] for key in values}
           for face,values in samples["start_uplink"].items() if face in samples["latest_uplink"]}
    receipts=download["archive_receipts"]
    fetch_window_seconds=(max(datetime.fromisoformat(r["end_utc"]) for r in receipts)
                          -min(datetime.fromisoformat(r["start_utc"]) for r in receipts)).total_seconds()
    write(REPORT/"resource_report.json",dict(start_utc=workstart["start_utc"],start_free_bytes=initial,
        hardware_and_runtime=read(WORK/"hardware.json"),
        end_free_bytes=free,min_sampled_free_bytes=min(samples["min_free_bytes"],free),
        peak_sampled_work_volume_increase_bytes=highwater,sampling_interval_seconds=2,
        accounting="Peak is sampled change in free space on the work volume, which can include external changes. "
                   "Dedicated logical bytes exclude symbolic links to existing metadata, maps and checkpoints.",
        new_payload_bytes=download["retained_payload_bytes"],new_sensors_only_bytes=download["retained_sensor_bytes"],
        actual_http_body_bytes_including_failed_attempts=metered,
        unresolved_network_reservations_upper_bound=possible_interrupted,
        known_to_maximum_http_body_bytes=[metered,metered+possible_interrupted],
        network_accounting=download["comments"],disk_budget_bytes=workstart["disk_limit_bytes"],free_floor_bytes=workstart["free_floor_bytes"],
        network_budget_bytes=workstart["network_limit_bytes"],local_resource_samples=artifact(WORK/"volume_samples.json"),
        host_interface_bytes=nic,host_interface_monitor_started=samples["monitor_start"],
        http_payload_count_at_monitor_start=samples["initial_metered_body_bytes"],
        host_interface_scope="RX/TX include protocol overhead and all other host traffic from monitor start.",
        keyframe_archive_scan_window_seconds=fetch_window_seconds,
        data_preparation_wall_seconds=(datetime.fromisoformat(lock["accepted_utc"])-start_time).total_seconds(),
        acquisition_and_preregistration_before_first_inference_elapsed_s=(first_eval-start_time).total_seconds(),
        inventory_verification_seconds=lock["inventory_verification_seconds"],dataset_acceptance_seconds=lock["dataset_acceptance_seconds"],
        retained_dataset_files_bytes=file_bytes(ASSETS),retained_run_files_bytes=file_bytes(WORK),
        retained_data_runs_and_report_bytes_before_this_report=dedicated,model_stage_wall_times=timings,
        analysis_wall_time=read(WORK/"analysis_run.json"),
        data_preparation_stage_records={str(p):read(p) for p in sorted(ASSETS.glob("*receipt*.json")) if p.stat().st_size<65536}))


if __name__=="__main__":
    archive()
