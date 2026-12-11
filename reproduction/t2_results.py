"""Aggregate original native scores and recording-cluster paired forecast errors for T2."""
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess

from mmcv import Config
from mmdet.datasets import build_dataset
import projects.mmdet3d_plugin
from reproduction.t2_select import ROOT,REPORT,WORK,BASE
from reproduction.h1_select import read
from reproduction.checkpoints import sha256 as digest
from reproduction.pnp_diagnosis_manifest import artifact
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS,planning_horizons
from reproduction.pnp_state_stats import write_csv
from reproduction.joint_pnp_forecast import eligible_targets
from reproduction.pnp_diagnosis_pairs import matched_values,pair_result

ARMS=("A_T2_S0","A_T2_S1")


def rows_for(split):
    old=Path("docs/research/pnp_state_protocol_v1/metrics.csv") if split=="S1" else Path("docs/research/pnp_recording_holdout_v1/metrics.csv")
    with old.open() as stream:
        previous=list(csv.DictReader(stream))
    previous=[r for r in previous if r["model"] in ("A0_SCENE","A384_S0_SCENE","A384_S1_SCENE","A0_H1","A384_S0_H1","A384_S1_H1")]
    rows=[]
    for row in previous:
        rows.append(dict(row,source="sealed preceding native scores",split=split))
    for seed,arm in enumerate(ARMS):
        folder=WORK/f"seed{seed}"/split
        native=read(folder/"evaluation/metrics.json")
        metrics=native["metrics"]
        row=dict(model=arm,training_seed=seed,split=split,source=str(folder/"evaluation/metrics.json"))
        row.update({label:metrics[key] for label,key in METRIC_KEYS.items()})
        row.update({k:v for k,v in metrics.items() if k not in METRIC_KEYS.values()})
        row["EPA_macro"]=(row["car_EPA"]+row["pedestrian_EPA"])/2
        row.update(planning_horizons(folder/"evaluation/eval.log",metrics))
        rows.append(row)
    columns=list(dict.fromkeys(key for row in rows for key in row))
    rows=[{key:row.get(key,"") for key in columns} for row in rows]
    write_csv(REPORT/f"metrics_{split.lower()}.csv",rows)
    return rows


def audit_run(seed,split,selection):
    folder=WORK/f"seed{seed}"/split
    prov=read(folder/"inference/subset_provenance.json")
    score=read(folder/"evaluation/metrics.json")
    checkpoint=read(WORK/f"seed{seed}/completed.json")["checkpoint"]
    assert prov["checkpoint_sha256"]==checkpoint["sha256"]==digest(checkpoint["path"])
    assert score["predictions_sha256"]==prov["predictions_sha256"]==digest(folder/"inference/predictions.pkl")
    assert prov["infos_sha256"]==selection["infos_sha256"]
    tokens=read(folder/"inference/actual_sample_order.json")
    expected=[t for s in selection["scenes"] for t in s["sample_tokens"]]
    # Manifests' scene lists can be name-ordered; native dataset order is global time.
    assert set(tokens["tokens"])==set(expected) and len(tokens["tokens"])==len(expected)
    trace=read(folder/"inference/scene_audit.json")
    assert trace["sequence_sha256"]==tokens["sequence_sha256"]
    assert trace["scene_count"]==len(selection["scenes"]) and trace["frames"]==len(expected)
    return dict(checkpoint=checkpoint,predictions=artifact(folder/"inference/predictions.pkl"),
                artifacts=[artifact(p) for p in folder.rglob("*") if p.is_file()],
                inference=read(folder/"inference_completed.json"),
                native_scoring=read(folder/"evaluation_completed.json"))


def paired(split,selection):
    reference_dir=Path("work_dirs/pnp_state_protocol_v1/A0_SCENE/inference") if split=="S1" else Path("work_dirs/pnp_recording_holdout_v1/A0_H1/inference")
    cfg=Config.fromfile(str(reference_dir/"resolved_config.py"))
    test=cfg.data.test.copy()
    test.pop("samples_per_gpu",None)
    test.pop("work_dir",None)
    assert digest(test.ann_file)==selection["infos_sha256"]
    reference_provenance=read(reference_dir/"subset_provenance.json")
    assert reference_provenance["infos_sha256"]==selection["infos_sha256"]
    assert reference_provenance["checkpoint_sha256"]=="a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad"
    assert read(reference_dir/"scene_audit.json")["policy"]=="scene_reset"
    previous_manifest=Path("docs/research/pnp_state_protocol_v1/experiment_manifest.json") if split=="S1" else Path("docs/research/pnp_recording_holdout_v1/experiment_manifest.json")
    previous_arm="A0_SCENE" if split=="S1" else "A0_H1"
    expected_reference=read(previous_manifest)["runs"][previous_arm]["predictions"]
    actual_reference=artifact(reference_dir/"predictions.pkl")
    assert actual_reference["sha256"]==expected_reference["sha256"]
    assert actual_reference["bytes"]==expected_reference["bytes"]
    assert Path(actual_reference["path"]).resolve()==Path(expected_reference["path"]).resolve()
    dataset=build_dataset(test)
    scenes,eligible,total=eligible_targets(dataset,selection)
    timeline={r["token"]:r["scene_token"] for r in dataset.data_infos}
    root=Path(test.data_root)/"v1.0-trainval"
    scene_logs={r["token"]:r["log_token"] for r in read(root/"scene.json")}
    logs={token:scene_logs[scene] for token,scene in scenes.items()}
    paths={"A0":reference_dir/"predictions.pkl"}
    paths.update({arm:WORK/f"seed{seed}"/split/"inference/predictions.pkl" for seed,arm in enumerate(ARMS)})
    values={}
    inputs={}
    order=list(scenes)
    for arm,path in paths.items():
        prov=read(path.parent/"subset_provenance.json")
        inputs[arm]=artifact(path)
        assert inputs[arm]["sha256"]==prov["predictions_sha256"]
        assert read(path.parent/"actual_sample_order.json")["tokens"]==order
        values[arm]=matched_values(dataset,dict(predictions=inputs[arm]),total)
    result={}
    for arm in ARMS:
        comparison=pair_result(values,eligible,logs,arm,"A0")
        for cls,row in comparison["classes"].items():
            common=eligible[cls].intersection(values[arm],values["A0"])
            row["common_logs"]=row.pop("common_scenes")
            row["common_scenes"]=len({scenes[t] for t,_ in common})
            row["common_targets_by_log"]=dict(Counter(logs[t] for t,_ in common))
            for stat in row["difference"].values():
                stat["logs"]=stat.pop("scenes")
                stat["ci_status"]="ESTIMATED" if stat["logs"]>=2 else "INSUFFICIENT_RECORDINGS"
        result[arm]=comparison
    return dict(split=split,reference="A0",scenes=len(set(scenes.values())),logs=len(set(logs.values())),
        inputs=inputs,pairs=result,
        bootstrap=dict(unit="recording log",draws=2000,seed=0,paired=True,target_weighted=True),
        data_role="previously evaluated holdout" if split=="H1" else "previously used development validation",
        matching="Same sample and GT row, same class; independent one-to-one score>=0.2 and XY<=2m; complete 12-step future, 6 modes, independent ADE/FDE minima.")


def main():
    selections={
        "S1":read(Path("docs/research/eb_pnp_v1/dataset_manifest.json"))["S1"]["splits"]["val"],
        "H1":read(Path("docs/research/pnp_recording_holdout_v1/holdout_manifest.json"))["splits"]["val"]}
    tables={split:rows_for(split) for split in selections}
    runs={str(seed):{split:audit_run(seed,split,selection) for split,selection in selections.items()} for seed in (0,1)}
    pairs={split:paired(split,selection) for split,selection in selections.items()}
    (REPORT/"paired_forecast_results.json").write_text(json.dumps(pairs,indent=2,allow_nan=False)+"\n")
    training={str(seed):read(WORK/f"seed{seed}/completed.json") for seed in (0,1)}
    state={str(seed):read(WORK/f"seed{seed}/training_state_audit.json") for seed in (0,1)}
    (REPORT/"training_state_audit.json").write_text(json.dumps(state,indent=2)+"\n")
    manifest=dict(status="EXPANDED_STAGE2_BASELINE_TRAINED",base_commit=BASE,
        protocol_freeze=read(WORK/"protocol_freeze.json"),new_formal_training_runs=2,
        smoke_runs=1,smoke=read(WORK/"smoke/completed.json"),
        new_successful_complete_inferences=4,training=training,runs=runs,
        dataset=artifact(REPORT/"dataset_manifest.json"),initialization=artifact(REPORT/"initialization_audit.json"),
        schedule_preflight=read(WORK/"schedule_check.json"),
        preparation_recovery_events=read(WORK/"preparation_recovery_events.json"),
        protocol=artifact(REPORT/"training_protocol.md"),
        paired_forecasts=artifact(REPORT/"paired_forecast_results.json"))
    (REPORT/"experiment_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    # Rendering and resource finalization are intentionally data driven after all fixed runs.
    print("T2 complete: two final checkpoints and four native evaluations; statistics written",flush=True)
    subprocess.run([".venv/bin/python","-m","reproduction.t2_report"],check=True)


if __name__=="__main__":
    main()
