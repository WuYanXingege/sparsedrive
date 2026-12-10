"""Freeze the H1 candidate order from nuScenes metadata without consulting any predictions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.utils import splits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_nuscenes_keyframe_subset import CHANNELS, read_rows

DATA = Path("../reproduction_assets")
OUTPUT = DATA / "pnp_recording_holdout_v1"
OLD = Path("docs/research/eb_pnp_v1/dataset_manifest.json")
INVENTORY = Path("docs/research/pnp_joint_refinement_v1/holdout_inventory.json")
INTERFACE = DATA / "trainval_interface/selected-scenes.json"
CAN_INDEX = DATA / "trainval_interface/can_scene_index.json"
METADATA_POINTER = DATA / "trainval06_eb_pnp_s1/metadata-root.txt"
GAP_US = 4_000_000
BASE = "aafe80c0c301aaf6f104dfb79945cddc95009515"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def rank(token):
    return hashlib.sha256(f"H1_recording_v1|{token}".encode()).hexdigest()


def exclusion_sets(scenes, metadata):
    by_token = {s["token"]: s for s in scenes}
    old, inventory = read(OLD), read(INVENTORY)
    for table, expected in inventory["trainval_tables"].items():
        if digest(metadata / (table + ".json")) != expected:
            raise ValueError(f"Local metadata differs from historical inventory for {table}")
    mini_path = DATA / "nuscenes-mini/v1.0-mini/scene.json"
    mini = read(mini_path)
    if {s["name"] for s in mini} != set(splits.mini_train) | set(splits.mini_val):
        raise ValueError("Mini metadata and devkit lists differ")
    groups = {"all_mini_including_engineering": mini,
              "S0_training": old["S0"]["training"]["splits"]["train"]["scenes"],
              "S0_validation": old["S0"]["validation"]["splits"]["val"]["scenes"],
              "original_trainval_interface": read(INTERFACE)["scenes"],
              "S1_training": old["S1"]["splits"]["train"]["scenes"],
              "S1_validation_including_mechanism_and_qualitative_runs": old["S1"]["splits"]["val"]["scenes"]}
    used, used_logs = set(), set()
    for rows in groups.values():
        for r in rows:
            official = by_token[r["token"]]
            if official["name"] != r["name"] or r.get("log_token", official["log_token"]) != official["log_token"]:
                raise ValueError("Historical identity differs from full official metadata")
            used.add(r["token"])
            used_logs.add(official["log_token"])
    for row in inventory["scenes_outside_S1"]:
        if row["prior_mini_development"] or row["prior_S0_training"]:
            if row["scene_token"] not in used or row["source_log_token"] not in used_logs:
                raise ValueError("Recorded prior use is missing from exclusion ledger")
    by_group = {k: [{"name":r["name"],"scene_token":r["token"],"log_token":by_token[r["token"]]["log_token"]}
                    for r in v] for k,v in groups.items()}
    return used, used_logs, by_group


def choose(scene_by_log, logs, unavailable):
    locations = defaultdict(list)
    for log in scene_by_log:
        locations[logs[log]["location"]].append(log)
    for loc in locations:
        locations[loc].sort(key=rank)
    # Consume one available recording per nonempty location in each round. A skipped
    # unacquirable recording cannot consume that location's turn.
    chosen, log_order, selected_logs, attempts = [], [], [], []

    def take(log, stage):
        for scene in sorted(scene_by_log[log], key=lambda s: rank(s["token"])):
            if scene in chosen or scene["token"] in unavailable:
                continue
            conflict = [s["token"] for s in chosen if not
                        (scene["end_timestamp"] + GAP_US < s["start_timestamp"]
                         or scene["start_timestamp"] > s["end_timestamp"] + GAP_US)]
            attempts.append(dict(phase=stage, scene_token=scene["token"], log_token=log,
                                 decision="time_conflict" if conflict else "selected",
                                 conflicting_scene_tokens=conflict))
            if not conflict:
                chosen.append(scene)
                return True
        return False

    ordered_locations = sorted(locations)
    pending = {loc:list(locations[loc]) for loc in ordered_locations}
    while any(pending.values()) and len(selected_logs) < 10:
        for loc in ordered_locations:
            while pending[loc] and len(selected_logs) < 10:
                log = pending[loc].pop(0)
                log_order.append(log)
                if take(log, "first_scene"):
                    selected_logs.append(log)
                    break
    remaining_log_order = [pending[loc][i] for i in range(max(map(len,pending.values()),default=0))
                           for loc in ordered_locations if i < len(pending[loc])]
    for log in selected_logs:
        take(log, "second_scene")
    return chosen, dict(location_order=ordered_locations, considered_log_order=log_order,
                        reserve_log_order=remaining_log_order, attempts=attempts,
                        ranked_scene_tokens_by_log={log:[s["token"] for s in sorted(ss,key=lambda s:rank(s["token"]))]
                                                    for log,ss in sorted(scene_by_log.items())},
                        replacement_events=[])


def fixed_write(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen output differs; refusing to overwrite {path}")
        return
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(data)
    temp.replace(path)


def select(metadata, output):
    scenes = read(metadata / "scene.json")
    logs = {r["token"]: r for r in read(metadata/"log.json")}
    used, used_logs, by_group = exclusion_sets(scenes, metadata)
    val = [s for s in scenes if s["name"] in splits.val]
    if len(val) != 150 or set(splits.val) != {s["name"] for s in val}:
        raise ValueError("Official val metadata is incomplete")
    train_by_log = defaultdict(list)
    if not set(splits.train).isdisjoint(splits.val):
        raise ValueError("Official train/val scene overlap")
    for s in scenes:
        if s["name"] in splits.train:
            train_by_log[s["log_token"]].append(s["name"])
    candidates = [s for s in val if s["token"] not in used and s["log_token"] not in used_logs]
    excluded_val = [dict(name=s["name"],scene_token=s["token"], log_token=s["log_token"],
                         scene_used=s["token"] in used, log_used=s["log_token"] in used_logs)
                    for s in val if s not in candidates]
    samples = defaultdict(list)
    for r in read(metadata/"sample.json"):
        samples[r["scene_token"]].append(r)
    can = read(CAN_INDEX)["scenes"]
    blacklist = NuScenesCanBus(str(DATA / "nuscenes-mini")).can_blacklist
    unavailable, grouped = {}, defaultdict(list)
    for s in candidates:
        rows = sorted(samples[s["token"]],key=lambda r:r["timestamp"])
        tokens = [r["token"] for r in rows]
        if (len(rows) != s["nbr_samples"] or len(set(tokens)) != len(rows)
                or tokens[0] != s["first_sample_token"] or tokens[-1] != s["last_sample_token"]
                or len(set(r["timestamp"] for r in rows)) != len(rows)
                or [r["prev"] for r in rows] != [""]+tokens[:-1] or [r["next"] for r in rows] != tokens[1:]+[""]):
            raise ValueError(f"Invalid full sample chain for {s['name']}")
        if (not {"pose","steeranglefeedback"} <= can.get(s["name"], {}).keys()
                or int(s["name"][-4:]) in blacklist):
            unavailable[s["token"]] = dict(name=s["name"], reason="CAN pose or steeranglefeedback unavailable in official index / devkit blacklist")
        grouped[s["log_token"]].append(dict(
            name=s["name"],token=s["token"],log_token=s["log_token"],location=logs[s["log_token"]]["location"],
            official_split="val", start_timestamp=rows[0]["timestamp"],end_timestamp=rows[-1]["timestamp"],
            sample_tokens=tokens,sample_count=len(tokens),rank_scene=rank(s["token"])))
    chosen, audit = choose(grouped, logs, unavailable)
    if not chosen:
        raise ValueError("No complete eligible recording candidates")
    ordered = sorted(chosen,key=lambda s:s["start_timestamp"])
    ordered_tokens = [t for s in ordered for t in s["sample_tokens"]]
    token_set = set(ordered_tokens)
    if len(token_set) != len(ordered_tokens):
        raise ValueError("Duplicate selected sample")
    for prev,curr in zip(ordered,ordered[1:]):
        if curr["start_timestamp"] <= prev["end_timestamp"]+GAP_US:
            raise ValueError("Selected scene intervals overlap or violate the strict four-second gap")
    paths = defaultdict(dict)
    sensors = {r["token"]:r for r in read(metadata/"sensor.json")}
    channel_by_calib = {r["token"]:sensors[r["sensor_token"]]["channel"] for r in read(metadata/"calibrated_sensor.json")}
    for r in read_rows(metadata/"sample_data.json"):
        if not r["is_key_frame"] or r["sample_token"] not in token_set:
            continue
        channel=channel_by_calib[r["calibrated_sensor_token"]]
        if channel not in CHANNELS:
            continue
        p = Path(r["filename"])
        if len(p.parts)!=3 or p.parts[:2]!=("samples",channel) or channel in paths[r["sample_token"]]:
            raise ValueError(f"Invalid or duplicate keyframe member: {p}")
        paths[r["sample_token"]][channel]=r["filename"]
    if any(set(paths[t])!=CHANNELS for t in ordered_tokens):
        raise ValueError("Selected sample lacks required keyframe metadata")
    whitelist = sorted({p for channels in paths.values() for p in channels.values()})
    if len(whitelist) != 7*len(token_set):
        raise ValueError("Repeated sensor filename in selected samples")
    whitelist_bytes = ("\n".join(whitelist)+"\n").encode()
    selected_logs = sorted({s["log_token"] for s in chosen})
    inputs = [OLD, INVENTORY, INTERFACE, CAN_INDEX, DATA/"nuscenes-mini/v1.0-mini/scene.json"]
    manifest = dict(
        name="H1_recording_holdout_v1", scope="NEW_RECORDING_HOLDOUT", version="v1.0-trainval",
        source_commit=BASE,selection_input="official metadata and previously used scene identities; no predictions or scores",
        independence="本项目此前未用于训练或开发，且与本项目已用场景不共享 recording log 的官方验证子集。",
        rank_rule="sha256(UTF8('H1_recording_v1|' + token)).hexdigest(), ascending",
        minimum_scene_gap_seconds=4, max_logs=10, max_scenes_per_log=2, max_scenes=20,
        used_scene_tokens=sorted(used),used_log_tokens=sorted(used_logs),
        exclusions=dict(by_source=by_group,official_val_excluded_due_to_prior_use=excluded_val,
                        eligible_scenes_without_required_can=unavailable),
        sources={str(p):digest(p) for p in inputs},metadata_root=str(metadata),metadata_table_sha256=read(INVENTORY)["trainval_tables"],
        candidate_count_before_can_and_time=len(candidates),candidate_log_count=len(grouped),
        candidate_logs={k:dict(location=logs[k]["location"],logfile=logs[k]["logfile"],rank_log=rank(k),
            independent_val_scenes=sorted(s["name"] for s in v),
            official_train_scenes=sorted(train_by_log[k])) for k,v in sorted(grouped.items())},
        selection_audit=audit,selected_log_tokens=selected_logs,
        selected_log_overlap_with_previous=sorted(set(selected_logs)&used_logs),
        selected_logs_with_official_train_scenes={k:sorted(train_by_log[k]) for k in selected_logs if train_by_log[k]},
        selected_location_scene_counts=dict(Counter(s["location"] for s in chosen)),
        selected_location_log_counts=dict(Counter(logs[k]["location"] for k in selected_logs)),
        splits={"val":dict(scene_count=len(ordered),sample_count=len(ordered_tokens),scenes=ordered)},
        expected_sample_sequence_sha256=hashlib.sha256("\n".join(ordered_tokens).encode()).hexdigest(),
        required_sensor_files="required_sensor_files.txt",required_sensor_file_count=len(whitelist),
        required_sensor_files_sha256=hashlib.sha256(whitelist_bytes).hexdigest())
    output.mkdir(parents=True,exist_ok=True)
    fixed_write(output/"required_sensor_files.txt",whitelist_bytes)
    fixed_write(output/"selection.json",(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n").encode())
    print(f"{len(chosen)} scenes, {len(ordered_tokens)} samples, {len(selected_logs)} logs, {len(whitelist)} sensor files")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata",type=Path)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args=parser.parse_args()
    metadata=args.metadata or Path(METADATA_POINTER.read_text().strip())/"v1.0-trainval"
    select(metadata,args.output)


if __name__=="__main__":
    main()
