"""Build and verify a frozen val-only official nuScenes selection, without any model forward."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

from nuscenes.utils import splits
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_nuscenes_keyframe_subset import CHANNELS, GLOBAL_TABLES, read_rows

ASSETS = Path("../reproduction_assets")
H1 = ASSETS / "pnp_recording_holdout_v1"
RAW = H1 / "nuscenes"
INFOS = H1 / "infos"
VERSION = "v1.0-trainval"
S1_RAW = ASSETS / "trainval06_eb_pnp_s1/nuscenes"
REPORT = Path("docs/research/pnp_recording_holdout_v1/holdout_manifest.json")
SCOPE = "RECORDING_HOLDOUT_RESULTS"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def write(path, obj, pretty=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".writing")
    with staging.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2 if pretty else None, separators=None if pretty else (",", ":"), ensure_ascii=False)
        f.write("\n")
    staging.replace(path)


def read(path):
    return json.loads(path.read_text())


def original_metadata(selection):
    source = Path(selection["metadata_root"])
    for table, expected in selection["metadata_table_sha256"].items():
        if digest(source / f"{table}.json") != expected:
            raise ValueError(f"Official selection input changed: {table}.json")
    return source


def order_hash(tokens):
    return hashlib.sha256("\n".join(tokens).encode()).hexdigest()


def validate_selection(selection, scenes, samples, logs):
    val = selection["splits"]["val"]
    selected_rows = val["scenes"]
    selected = {s["token"]: s for s in selected_rows}
    if len(selected) != len(selected_rows) or not selected:
        raise ValueError("Frozen scene set must be nonempty and unique")
    observed_scenes = {s["token"]: s for s in scenes}
    full_logs = {l["token"]: l["location"] for l in logs}
    used = set(selection["used_log_tokens"])
    names = set()
    for k, s in selected.items():
        actual = observed_scenes[k]
        if (s["name"] != actual["name"] or s["name"] not in splits.val or
                s["log_token"] != actual["log_token"] or k in selection["used_scene_tokens"] or
                s["log_token"] in used or s["location"] != full_logs[s["log_token"]]):
            raise ValueError(f"Official split, recording or exclusion mismatch for {s['name']}")
        names.add(s["name"])
    if len(names) != len(selected):
        raise ValueError("Duplicate scene names in selection")

    ordered = sorted((r for r in samples if r["scene_token"] in selected), key=lambda r: r["timestamp"])
    blocks = []
    groups = {}
    previous_timestamp = None
    for r in ordered:
        scene = r["scene_token"]
        if previous_timestamp is not None and r["timestamp"] <= previous_timestamp:
            raise ValueError("Timestamps are not strictly increasing")
        if not blocks or scene != blocks[-1]:
            if scene in groups or (previous_timestamp is not None and r["timestamp"] - previous_timestamp <= 4000000):
                raise ValueError("Interleaved scenes or violation of the frozen 4-second gap")
            groups[scene] = []
            blocks.append(scene)
        groups[scene].append(r)
        previous_timestamp = r["timestamp"]
    for k, s in selected.items():
        rows = groups[k]
        tokens = [r["token"] for r in rows]
        official = observed_scenes[k]
        if (tokens != s["sample_tokens"] or len(rows) != official["nbr_samples"] or
                tokens[0] != official["first_sample_token"] or tokens[-1] != official["last_sample_token"] or
                rows[0]["timestamp"] != s["start_timestamp"] or rows[-1]["timestamp"] != s["end_timestamp"]):
            raise ValueError(f"Incomplete frozen scene {s['name']}")
        for i, r in enumerate(rows):
            if r["prev"] != (tokens[i-1] if i else "") or r["next"] != (tokens[i+1] if i+1<len(rows) else ""):
                raise ValueError(f"Broken official sample chain: {r['token']}")
    if len(ordered) != len({r["token"] for r in ordered}):
        raise ValueError("Duplicated official sample tokens")
    if order_hash(r["token"] for r in ordered) != selection["expected_sample_sequence_sha256"]:
        raise ValueError("Official sample sequence differs from the blind selection")
    return ordered, blocks


def build_metadata(selection):
    started = time.perf_counter()
    source = original_metadata(selection)
    output = RAW / VERSION
    signature = digest(H1 / "selection.json")
    receipt = H1 / "metadata_receipt.json"
    if output.exists():
        if not receipt.is_file() or read(receipt)["selection_sha256"] != signature:
            raise ValueError(f"Existing data tables do not match the frozen selection: {output}")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / (VERSION + ".building")
    target.mkdir(exist_ok=True)
    scenes = list(read_rows(source/"scene.json"))
    logs = list(read_rows(source/"log.json"))
    ordered, _ = validate_selection(selection, scenes, read_rows(source/"sample.json"), logs)
    ids = {r["token"] for r in ordered}
    scene_ids = {r["scene_token"] for r in ordered}
    write(target/"scene.json", [r for r in scenes if r["token"] in scene_ids], False)
    write(target/"sample.json", ordered, False)

    sensor_rows = [r for r in read_rows(source/"sample_data.json") if r["sample_token"] in ids]
    sensor_tokens = {r["token"] for r in sensor_rows}
    if any(r[field] and r[field] not in sensor_tokens for r in sensor_rows for field in ("prev", "next")):
        raise ValueError("Official sample_data history leaves selected scenes")
    member_file = H1/"required_sensor_files.txt"
    if digest(member_file) != selection["required_sensor_files_sha256"]:
        raise ValueError("Sensor whitelist differs from frozen selection")
    whitelist = set(member_file.read_text().splitlines())
    rows7 = [r for r in sensor_rows if r["is_key_frame"] and len(Path(r["filename"]).parts)==3
             and Path(r["filename"]).parts[1] in CHANNELS]
    counts = Counter((r["sample_token"], Path(r["filename"]).parts[1]) for r in rows7)
    if (len(counts) != len(ids)*7 or any(n!=1 for n in counts.values())
            or set(r["filename"] for r in rows7) != whitelist or len(whitelist) != len(rows7)):
        raise ValueError("Official seven-channel keyframes and frozen file whitelist differ")
    write(target/"sample_data.json", sensor_rows, False)
    pose_ids = {r["ego_pose_token"] for r in sensor_rows}
    poses = [r for r in read_rows(source/"ego_pose.json") if r["token"] in pose_ids]
    if {r["token"] for r in poses} != pose_ids:
        raise ValueError("Missing original ego pose")
    write(target/"ego_pose.json", poses, False)
    ann = [r for r in read_rows(source/"sample_annotation.json") if r["sample_token"] in ids]
    anns = {r["token"] for r in ann}
    if any(r[field] and r[field] not in anns for r in ann for field in ("prev", "next")):
        raise ValueError("Official annotation chain leaves selected scenes")
    write(target/"sample_annotation.json", ann, False)
    for name in GLOBAL_TABLES:
        # Preserve the global instance index used by nusc.getind; share the durable S1 copy.
        shared = S1_RAW / VERSION / f"{name}.json"
        if digest(source/f"{name}.json") != digest(shared):
            raise ValueError(f"Durable shared metadata differs from the official table: {name}")
        dst = target / f"{name}.json"
        if not dst.exists():
            dst.symlink_to(shared.resolve(strict=True))
    maps = RAW/"maps"
    if not maps.exists():
        maps.symlink_to((S1_RAW/"maps").resolve(strict=True), target_is_directory=True)
    for m in read_rows(source/"map.json"):
        filename = m["filename"]
        if digest(RAW/filename) != digest(source.parent/filename):
            raise ValueError(f"Shared map differs from official metadata archive: {filename}")
    target.rename(output)
    write(receipt, dict(selection_sha256=signature, source_metadata=str(source), scene_count=len(scene_ids),
                        sample_count=len(ids), original_sample_data_rows=len(sensor_rows),
                        sweep_metadata_rows=sum(not r["is_key_frame"] for r in sensor_rows),
                        sample_annotations=len(ann), linked_complete_global_tables=GLOBAL_TABLES,
                        maps_source=str(maps.resolve()), elapsed_seconds=time.perf_counter()-started,
                        built_utc=datetime.now(timezone.utc).isoformat()))


def inventory(selection):
    source = original_metadata(selection)
    all_scenes = list(read_rows(source/"scene.json"))
    samples, blocks = validate_selection(selection, all_scenes, read_rows(source/"sample.json"), read_rows(source/"log.json"))
    selected = selection["splits"]["val"]["scenes"]
    whitelist = (H1/"required_sensor_files.txt").read_text().splitlines()
    paths = {p: "sensor_keyframe" for p in whitelist}
    for s in selected:
        for field in ("pose","steeranglefeedback"):
            paths[f"can_bus/{s['name']}_{field}.json"] = "CAN"
    # The original map extractor initializes all four expansion APIs.
    for location in ("boston-seaport","singapore-onenorth","singapore-hollandvillage","singapore-queenstown"):
        paths[f"maps/expansion/{location}.json"] = "map_expansion"
    for row in read_rows(source/"map.json"):
        paths[row["filename"]] = "map_raster"
    paths.update({f"{VERSION}/{t}.json": "metadata" for t in (*GLOBAL_TABLES, "scene","sample","sample_data","ego_pose","sample_annotation")})
    files, missing = {}, []
    for name, role in sorted(paths.items()):
        path = RAW/name
        if path.is_file() and path.stat().st_size > 0:
            files[name] = dict(role=role, bytes=path.stat().st_size, sha256=digest(path))
        else:
            files[name] = dict(role=role, status="missing")
            missing.append(name)
    logs = {s["log_token"] for s in selected}
    official_train_sharing = {l: sorted(s["name"] for s in all_scenes if s["log_token"]==l and s["name"] in splits.train)
                              for l in sorted(logs)}
    expected = [r["token"] for r in samples]
    val = dict(scene_count=len(selected), sample_count=len(expected), log_count=len(logs), scenes=selected)
    archive_receipt_path = ASSETS/"trainval_interface/v1.0-trainval_meta.json"
    archive_source = None
    if archive_receipt_path.is_file():
        archive_receipt = read(archive_receipt_path)
        archive = archive_receipt_path.parent/archive_receipt["archive"]
        if archive.is_file():
            if archive.stat().st_size != archive_receipt["bytes"] or digest(archive) != archive_receipt["sha256"]:
                raise ValueError("Local full official metadata archive differs from the shared acquisition receipt")
            archive_source = dict(path=str(archive), receipt=archive_receipt)
    return dict(status="DATA_PREPARATION_IN_PROGRESS", scope=SCOPE, dataset_name="H1_recording_holdout_v1",
                version=VERSION, independence_statement="本项目此前未用于训练或开发，且与本项目已用场景不共享 recording log 的官方验证子集。",
                dataset_root=str(RAW), val_infos=str(INFOS/"nuscenes_infos_val.pkl"),
                selection_source=dict(path=str(H1/"selection.json"), sha256=digest(H1/"selection.json")),
                shared_metadata_archive=archive_source,
                selection_audit={k:v for k,v in selection.items() if k!="splits"},
                candidate_replacements=[],
                splits={"train":dict(scene_count=0,sample_count=0,scenes=[]),"val": val},
                expected_sequence_sha256=order_hash(expected), expected_scene_block_order=blocks,
                actual_loader_order_verified=False, official_train_scenes_in_selected_logs=official_train_sharing,
                previously_used_log_overlap=sorted(logs.intersection(selection["used_log_tokens"])),
                files=files, missing_required_files=len(missing),
                missing_by_role=dict(Counter(paths[p] for p in missing)),
                preparation_status=("Required input files missing" if missing else "Converter and dataset acceptance pending"))


def verify_member_receipts(manifest):
    download_path = REPORT.parent / "download_manifest.json"
    download = read(download_path)
    if download["status"] != "FROZEN_SENSOR_AND_CAN_FILES_VERIFIED":
        raise ValueError("Wait for the frozen sensor/CAN acquisition receipt before conversion")
    ledger = Path(download["member_receipt_path"])
    if digest(ledger) != download["member_receipt_sha256"]:
        raise ValueError("Selected member receipt digest mismatch")
    records = [json.loads(line) for line in ledger.read_text().splitlines() if line]
    receipts = {r["path"]: r for r in records}
    if len(records) != len(receipts):
        raise ValueError("Duplicate sensor receipt")
    receipts.update(download["can_members"])
    expected = {p:r for p,r in manifest["files"].items() if r["role"] in {"sensor_keyframe","CAN"}}
    if set(receipts) != set(expected):
        raise ValueError("Filename set differs between frozen manifest and acquisition receipts")
    for p,r in receipts.items():
        if (r["bytes"], r["sha256"]) != (expected[p]["bytes"], expected[p]["sha256"]):
            raise ValueError(f"Data changed after acquisition verification: {p}")
    return dict(download_manifest_sha256=digest(download_path), verified_sensor_and_can_members=len(receipts),
                sensor_receipts_sha256=download["member_receipt_sha256"])


def convert():
    cmd = [sys.executable, "-u", "tools/data_converter/nuscenes_converter.py", "nuscenes",
           "--root-path", str(RAW.resolve()), "--canbus", str(RAW.resolve()), "--version", "v1.0",
           "--out-dir", str(INFOS.resolve()), "--extra-tag", "nuscenes", "--skip-test"]
    env = dict(os.environ, PYTHONPATH=str(Path.cwd()), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(Path(".build/matplotlib").resolve()))
    start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    with (H1/"converter.log").open("w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    write(H1/"converter_receipt.json", dict(argv=cmd, seconds=time.perf_counter()-start,
          started_utc=started_utc, finished_utc=datetime.now(timezone.utc).isoformat(),
          outputs={f.name:digest(f) for f in (INFOS/"nuscenes_infos_val.pkl", INFOS/"nuscenes_infos_train.pkl")}))


def accept(manifest):
    from mmcv import Config
    from mmdet.datasets import build_dataset
    import numpy as np
    import projects.mmdet3d_plugin  # register the original SparseDrive dataset

    val_path = INFOS/"nuscenes_infos_val.pkl"
    train_path = INFOS/"nuscenes_infos_train.pkl"
    with train_path.open("rb") as f:
        empty = pickle.load(f)
    if empty["infos"] or empty["metadata"]["version"]!=VERSION:
        raise ValueError("The native converter should emit zero train infos")
    config = Config.fromfile("projects/configs/pnp_recording_holdout/h1.py")
    dataset_cfg = config.data.test.copy()
    dataset_cfg.pop("work_dir", None)
    dataset_cfg.pop("samples_per_gpu", None)
    dataset_cfg.update(data_root=str(RAW.resolve()), ann_file=str(val_path.resolve()), version=VERSION, load_interval=1)
    dataset_cfg.eval_config.update(data_root=str(RAW.resolve()), ann_file=str(val_path.resolve()), version=VERSION, load_interval=1)
    dataset = build_dataset(dataset_cfg)
    tokens = [r["token"] for r in dataset.data_infos]
    timestamps = [r["timestamp"] for r in dataset.data_infos]
    blocks = [r["scene_token"] for i,r in enumerate(dataset.data_infos) if i==0 or r["scene_token"]!=dataset.data_infos[i-1]["scene_token"]]
    if (order_hash(tokens) != manifest["expected_sequence_sha256"] or len(set(tokens)) != len(dataset)
            or blocks != manifest["expected_scene_block_order"] or any(b<=a for a,b in zip(timestamps,timestamps[1:]))):
        raise ValueError("Actual dataset order or scene block assignment differs from the frozen selection")
    futures = Counter()
    for i, item in enumerate(dataset.data_infos):
        ann = dataset.get_ann_info(i)
        traj, masks = ann["gt_agent_fut_trajs"], ann["gt_agent_fut_masks"]
        if (traj.shape!=(len(ann["gt_labels_3d"]),12,2) or masks.shape!=traj.shape[:2] or
                not np.isfinite(traj).all() or not np.isfinite(ann["gt_ego_fut_trajs"]).all()):
            raise ValueError(f"Invalid original future fields at {item['token']}")
        futures["complete_12_step_gt_rows"] += int((masks>0).all(axis=1).sum())
        futures["scanned_frames"] += 1
    if not futures["complete_12_step_gt_rows"]:
        raise ValueError("No complete 12-step targets in original val dataset")
    # A draft in the run directory is passed to the native raw/infos audit. The
    # public manifest is promoted only after independent raw-data checks pass.
    draft = dict(manifest, status="DATA_ACCEPTED", sample_sequence_sha256=order_hash(tokens),
                 actual_loader_order_verified=True, actual_sample_tokens=tokens,
                 splits=dict(manifest["splits"], val=dict(manifest["splits"]["val"],
                            infos_sha256=digest(val_path), sample_sequence_sha256=order_hash(tokens))))
    candidate = H1/"audit_candidate.json"
    write(candidate,draft,False)
    output = H1/"infos_audit.json"
    subprocess.run([sys.executable,"scripts/audit_nuscenes_keyframe_subset.py","--dataset",str(RAW),
                    "--manifest",str(candidate),"--infos",str(INFOS),"--output",str(output)],check=True)
    audit = read(output)
    if audit["splits"]["val"]["frames_with_verified_CAN_values"] != len(dataset):
        raise ValueError("Raw CAN and converted ego status disagree")
    draft.update(preparation_status="Validated val-only dataset using original converter, raw audit and dataset loader.",
                 actual_scene_block_order=blocks,
                 minimum_observed_scene_gap_seconds=min(((b["timestamp"]-a["timestamp"])/1e6
                     for a,b in zip(dataset.data_infos,dataset.data_infos[1:])
                     if a["scene_token"]!=b["scene_token"]), default=None),
                 future_fields=dict(futures), raw_audit=audit,
                 converter_receipt=read(H1/"converter_receipt.json"), metadata_receipt=read(H1/"metadata_receipt.json"))
    return draft


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("metadata","inventory","convert","accept","all"), default="all")
    parser.add_argument("--blocked-reason", help="Record a confirmed terminal acquisition or integrity problem (inventory only)")
    args = parser.parse_args()
    stage=args.stage
    if args.blocked_reason and stage != "inventory":
        parser.error("--blocked-reason applies only to a terminal inventory")
    selection=read(H1/"selection.json")
    if REPORT.is_file():
        previous = read(REPORT)
        if previous.get("status")=="DATA_ACCEPTED":
            if (previous["selection_source"]["sha256"] != digest(H1/"selection.json") or
                    previous["splits"]["val"]["infos_sha256"] != digest(INFOS/"nuscenes_infos_val.pkl")):
                raise ValueError("Accepted H1 was changed after data lock")
            print("H1 DATA_ACCEPTED; frozen data manifest already exists")
            return
    if stage in ("metadata","all"):
        build_metadata(selection)
    if stage=="metadata":
        return
    # Reconcile checksum status from actual values before freezing acquisition provenance.
    download_path = REPORT.parent / "download_manifest.json"
    download = read(download_path)
    for receipt in download.get("archive_receipts", []):
        receipt["official_md5_verified"] = (receipt.get("official_md5") is not None
                                           and receipt.get("computed_md5") == receipt["official_md5"])
        source_receipt = Path(download["member_receipt_path"]).parent / (receipt["archive"] + ".json")
        stored = read(source_receipt)
        stored["official_md5_verified"] = receipt["official_md5_verified"]
        write(source_receipt, stored)
    download["checksum_investigation"] = read(Path("work_dirs/pnp_recording_holdout_v1/acquisition/checksum_investigation.json"))
    write(download_path, download)
    inventory_start = time.perf_counter()
    manifest=inventory(selection)
    manifest["inventory_verification_seconds"]=time.perf_counter()-inventory_start
    if args.blocked_reason:
        manifest.update(status="DATA_PREPARATION_BLOCKED", preparation_status=args.blocked_reason)
    if stage=="inventory" or manifest["missing_required_files"]:
        write(REPORT,manifest,False)
        print(manifest["preparation_status"], manifest["missing_by_role"])
        if stage!="inventory":
            raise SystemExit(2)
        return
    manifest["acquisition_check"] = verify_member_receipts(manifest)
    if stage in ("convert","all"):
        receipt=H1/"converter_receipt.json"
        if receipt.exists():
            if any(digest(INFOS/k)!=sha for k,sha in read(receipt)["outputs"].items()):
                raise ValueError("Existing original converter output changed")
        else:
            convert()
    if stage in ("accept","all"):
        started = time.perf_counter()
        result=accept(manifest)
        result["dataset_acceptance_seconds"] = time.perf_counter()-started
        result["accepted_utc"] = datetime.now(timezone.utc).isoformat()
        write(REPORT, result,False)
        print("H1 DATA_ACCEPTED", result["splits"]["val"]["scene_count"], result["splits"]["val"]["sample_count"], result["sample_sequence_sha256"])


if __name__=="__main__":
    H1.mkdir(parents=True, exist_ok=True)
    with (H1/"build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
