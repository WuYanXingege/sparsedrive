"""Verify sealed T2 outputs without training, inference, scoring or resampling."""
import csv
import json
from pathlib import Path
import shutil

from reproduction.checkpoints import sha256
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS
from reproduction.t2_select import REPORT, WORK


def read(path):
    return json.loads(Path(path).read_text())


def main():
    experiment=read(REPORT/"experiment_manifest.json")
    dataset=read(REPORT/"dataset_manifest.json")
    frozen=read(WORK/"protocol_freeze.json")
    for item in (frozen["dataset"],frozen["configuration"]):
        assert sha256(item["path"])==item["sha256"]
    assert sha256(dataset["train_infos"])==dataset["train_infos_sha256"]
    assert (dataset["scene_count"],dataset["log_count"],dataset["sample_count"])==(100,49,4034)
    train={s["token"] for s in dataset["scenes"]}
    logs={s["log_token"] for s in dataset["scenes"]}
    tokens=[t for s in dataset["scenes"] for t in s["sample_tokens"]]
    index={t:i for i,t in enumerate(tokens)}
    assert not logs.intersection(dataset["excluded_log_tokens"])
    for split in ("S1","H1"):
        if split=="S1":
            selection=read("docs/research/eb_pnp_v1/dataset_manifest.json")["S1"]["splits"]["val"]
            reference=Path("work_dirs/pnp_state_protocol_v1/A0_SCENE/inference")
            raw=Path("../reproduction_assets/trainval06_eb_pnp_s1/nuscenes/v1.0-trainval")
        else:
            selection=read("docs/research/pnp_recording_holdout_v1/holdout_manifest.json")["splits"]["val"]
            reference=Path("work_dirs/pnp_recording_holdout_v1/A0_H1/inference")
            raw=Path("../reproduction_assets/pnp_recording_holdout_v1/nuscenes/v1.0-trainval")
        official_logs={s["token"]:s["log_token"] for s in read(raw/"scene.json")}
        assert not train.intersection(s["token"] for s in selection["scenes"])
        assert not logs.intersection(official_logs[s["token"]] for s in selection["scenes"])
        with (REPORT/f"metrics_{split.lower()}.csv").open() as stream:
            rows={r["model"]:r for r in csv.DictReader(stream)}
        for seed in (0,1):
            run=experiment["runs"][str(seed)][split]
            folder=WORK/f"seed{seed}"/split
            assert sha256(run["predictions"]["path"])==run["predictions"]["sha256"]
            order=read(folder/"inference/actual_sample_order.json")
            audit=read(folder/"inference/scene_audit.json")
            assert order["tokens"]==read(reference/"actual_sample_order.json")["tokens"]
            assert len(order["tokens"])==selection["sample_count"]==audit["frames"]
            assert audit["policy"]=="scene_reset"
            native=read(folder/"evaluation/metrics.json")
            assert native["predictions_sha256"]==run["predictions"]["sha256"]
            for label,key in METRIC_KEYS.items():
                assert float(rows[f"A_T2_S{seed}"][label])==native["metrics"][key]
    checks=[]
    for seed in (0,1):
        folder=WORK/f"seed{seed}"
        trained=experiment["training"][str(seed)]
        audit=read(folder/"training_state_audit.json")
        trace=[json.loads(x) for x in (folder/"sample_trace.jsonl").read_text().splitlines()]
        assert sha256(trained["checkpoint"]["path"])==trained["checkpoint"]["sha256"]
        assert trained["actual_microsteps"]==trained["actual_successful_updates"]*48==40320
        assert trained["amp_skipped_updates"]==0
        assert len(trace)==40320 and [x["microstep"] for x in trace]==list(range(1,40321))
        assert {x["sample_token"] for x in trace}==set(tokens)
        previous=None
        for row in trace:
            if previous is None:
                expected="run_start"
            elif row["scene_token"]!=previous["scene_token"]:
                expected="new_scene"
            elif row["sequence_group"]!=previous["sequence_group"]:
                expected="new_sequence_group"
            elif (index[row["sample_token"]]!=index[previous["sample_token"]]+1
                  or not 0<row["timestamp"]-previous["timestamp"]<=2000000):
                expected="discontinuous"
            else:
                expected=None
            assert row["reset_reason"]==expected
            previous=row
        assert audit["continuous_frames"]>38000
        assert audit["pretrained_backbone_bn_running_statistics_unchanged"]
        assert all(x["finite_nonzero"] and x["nonfinite_calls"]==0
                   for x in audit["backbone_and_bn_affine_gradients"].values())
        assert len(list(folder.glob("train-*.run.json")))==1
        assert len(list(folder.glob("*.pth")))==1
        saves=sum("T2 rolling checkpoint verified" in line
                  for line in (folder/"train-0.log").read_text().splitlines())
        assert saves==9
        checks.append(dict(seed=seed,checkpoint=trained["checkpoint"],microsteps=len(trace),
            unique_samples=len({x["sample_token"] for x in trace}),
            continuous_frames=audit["continuous_frames"],rolling_verified_saves=saves))
    assert experiment["new_formal_training_runs"]==2
    assert experiment["new_successful_complete_inferences"]==4
    report=dict(status="PASS",data_and_configuration_freeze_unchanged=True,
        train_validation_scene_and_log_disjoint=True,native_csv_values_exact=True,
        final_checkpoint_and_prediction_hashes_verified=True,actual_input_order_matches_A0=True,
        training_trace_boundary_reconstruction=True,training=checks,free_bytes=shutil.disk_usage(".").free)
    (WORK/"final_evidence_check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
