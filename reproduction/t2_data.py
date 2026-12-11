"""Build a train-only T2 subset with original nuScenes metadata and SparseDrive converter."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
from nuscenes.utils import splits
from reproduction import h1_data as data
from reproduction.t2_select import ROOT, REPORT, WORK
from reproduction.h1_select import read, digest

RAW = ROOT/"nuscenes"
INFOS = ROOT/"infos"


def validate(selection, scenes, samples, logs):
    chosen = {s["token"]:s for s in selection["scenes"]}
    original = {s["token"]:s for s in scenes}
    excluded = set(selection["excluded_log_tokens"])
    rows = sorted((s for s in samples if s["scene_token"] in chosen),key=lambda s:s["timestamp"])
    blocks=[]
    for i,row in enumerate(rows):
        s=chosen[row["scene_token"]]
        assert s["name"] in splits.train and s["log_token"] not in excluded
        assert original[s["token"]]["log_token"]==s["log_token"]
        if not i or row["scene_token"] != rows[i-1]["scene_token"]:
            assert row["scene_token"] not in blocks
            assert not i or row["timestamp"]-rows[i-1]["timestamp"]>4_000_000
            blocks.append(row["scene_token"])
        else:
            assert row["timestamp"]>rows[i-1]["timestamp"]
    assert [r["token"] for r in rows]==[t for s in selection["scenes"] for t in s["sample_tokens"]]
    return rows,blocks


def configure():
    data.H1=ROOT
    data.RAW=RAW
    data.INFOS=INFOS
    data.validate_selection=validate


def main():
    existing=REPORT/"dataset_manifest.json"
    if existing.exists() and read(existing).get("status")=="DATA_ACCEPTED":
        accepted=read(existing)
        assert digest(Path(accepted["train_infos"]))==accepted["train_infos_sha256"]
        assert digest(ROOT/"selection.json")==read(ROOT/"metadata_receipt.json")["selection_sha256"]
        print("T2 DATA_ACCEPTED; existing infos and selection hashes verified",flush=True)
        return
    configure()
    selection=read(ROOT/"selection.json")
    data.build_metadata(selection)
    manifest=REPORT/"download_manifest.json"
    while not manifest.exists() or read(manifest)["status"]!="FROZEN_SENSOR_AND_CAN_FILES_VERIFIED":
        time.sleep(15)
    download=read(manifest)
    records=[json.loads(s) for s in Path(download["member_receipt_path"]).read_text().splitlines()]
    required=set((ROOT/"required_sensor_files.txt").read_text().splitlines())
    assert {r["path"] for r in records}==required and len(records)==len(required)
    for r in records:
        p=RAW/r["path"]
        assert p.is_file() and p.stat().st_size==r["bytes"] and digest(p)==r["sha256"]
    INFOS.mkdir(exist_ok=True)
    if not (ROOT/"converter_receipt.json").exists():
        data.convert()
    import projects.mmdet3d_plugin
    from mmcv import Config
    from mmdet.datasets import build_dataset
    cfg=Config.fromfile("projects/configs/sparsedrive_small_stage2.py")
    train=cfg.data.train.copy()
    train.update(data_root=str(RAW.resolve()),ann_file=str((INFOS/"nuscenes_infos_train.pkl").resolve()))
    ds=build_dataset(train)
    rows=ds.data_infos
    assert len(ds)==selection["sample_count"] and len({r["token"] for r in rows})==len(ds)
    expected=[t for s in selection["scenes"] for t in s["sample_tokens"]]
    assert [r["token"] for r in rows]==expected
    with (INFOS/"nuscenes_infos_val.pkl").open("rb") as f:
        assert not pickle.load(f)["infos"]
    validation=Counter()
    grouped=defaultdict(list)
    for i,r in enumerate(rows):
        grouped[int(ds.flag[i])].append((i,r["scene_token"]))
    for group in grouped.values():
        assert len({scene for _,scene in group})==1
        assert [i for i,_ in group]==list(range(group[0][0],group[-1][0]+1))
    validation["native_sequence_groups"]=len(grouped)
    for i,r in enumerate(rows):
        ann=ds.get_ann_info(i)
        assert ann["gt_agent_fut_trajs"].shape==(len(ann["gt_labels_3d"]),12,2)
        assert ann["gt_agent_fut_masks"].shape==ann["gt_agent_fut_trajs"].shape[:2]
        assert np.isfinite(ann["gt_agent_fut_trajs"]).all() and np.isfinite(ann["gt_ego_fut_trajs"]).all()
        validation["agent_valid_future_steps"]+=int(ann["gt_agent_fut_masks"].sum())
        validation["ego_valid_future_steps"]+=int(ann["gt_ego_fut_masks"].sum())
        validation["agent_rows_complete_future"]+=int((ann["gt_agent_fut_masks"]>0).all(axis=1).sum())
        validation["frames_with_agent_future"]+=int(ann["gt_agent_fut_masks"].any())
        validation["frames_with_ego_future"]+=int(ann["gt_ego_fut_masks"].any())
    # Exercise the unchanged training pipeline across recording/scene starts.
    first={s["sample_tokens"][0] for s in selection["scenes"]}
    for i,r in enumerate(rows):
        if r["token"] in first:
            batch=ds[dict(idx=i,aug_config=ds.get_augmentation())]
            assert batch is not None
            validation["scene_first_frames_pipeline_checked"]+=1
    result=dict(selection,status="DATA_ACCEPTED",scope="EXPANDED_TRAINING_SUBSET",
        dataset_root=str(RAW),train_infos=str(INFOS/"nuscenes_infos_train.pkl"),
        train_infos_sha256=digest(INFOS/"nuscenes_infos_train.pkl"),
        download_manifest_sha256=digest(manifest),future_and_pipeline_audit=dict(validation),
        original_converter_receipt=read(ROOT/"converter_receipt.json"),
        all_seven_keyframes_verified=True,train_val_log_overlap=[],
        sensor_file_receipts=records)
    data.write(REPORT/"dataset_manifest.json",result)
    print("T2 DATA_ACCEPTED",len(ds),selection["scene_count"],selection["log_count"],flush=True)


if __name__=="__main__":
    main()
