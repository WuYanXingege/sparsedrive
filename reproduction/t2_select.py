"""Select recording-isolated official training scenes using metadata and a fixed storage budget."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.utils import splits
from reproduction.h1_select import read, digest, read_rows, CHANNELS

ASSETS = Path("../reproduction_assets")
ROOT = ASSETS / "pnp_expanded_training_v1"
REPORT = Path("docs/research/pnp_expanded_training_v1")
WORK = Path("work_dirs/pnp_expanded_training_v1")
BASE = "bea1825d3d2cbaf1ac374d38944ec8544ee10d11"


def rank(token):
    return hashlib.sha256(("T2_expanded_v1|" + token).encode()).hexdigest()


def main():
    start = WORK / "start.json"
    if not start.exists():
        free = shutil.disk_usage(".").free
        start.write_text(json.dumps(dict(start_utc=datetime.now(timezone.utc).isoformat(),
            first_free_bytes=free, disk_limit_bytes=min(8*2**30, free-8*2**30),
            free_floor_bytes=8*2**30, network_limit_bytes=45*2**30), indent=2)+"\n")
    old = read(Path("docs/research/eb_pnp_v1/dataset_manifest.json"))
    h1 = read(Path("docs/research/pnp_recording_holdout_v1/holdout_manifest.json"))
    metadata = Path(h1["selection_audit"]["metadata_root"])
    scenes = read(metadata/"scene.json")
    by_id = {s["token"]:s for s in scenes}
    logs = {s["token"]:s for s in read(metadata/"log.json")}
    sources = {
        "S0_validation":old["S0"]["validation"]["splits"]["val"]["scenes"],
        "S1_validation":old["S1"]["splits"]["val"]["scenes"],
        "H1_previously_evaluated_holdout":h1["splits"]["val"]["scenes"],
        "mini_val":[s for s in scenes if s["name"] in splits.mini_val],
    }
    excluded_scenes = {s["token"] for ss in sources.values() for s in ss}
    excluded_logs = {by_id[t]["log_token"] for t in excluded_scenes}
    # Include every prior validation scene documented by the H1 historical ledger.
    ledger = h1["selection_audit"]["exclusions"]["by_source"]
    for key, rows in ledger.items():
        if "validation" in key or "all_mini" in key:
            for row in rows:
                official = by_id[row["scene_token"]]
                if official["name"] in splits.val or "validation" in key:
                    excluded_scenes.add(official["token"])
                    excluded_logs.add(official["log_token"])
    can = read(ASSETS/"trainval_interface/can_scene_index.json")["scenes"]
    blacklist = NuScenesCanBus(str(ASSETS/"nuscenes-mini")).can_blacklist
    samples = defaultdict(list)
    for r in read(metadata/"sample.json"):
        samples[r["scene_token"]].append(r)
    candidates = defaultdict(list)
    reasons = []
    for s in scenes:
        if s["name"] not in splits.train:
            continue
        reason = None
        if s["token"] in excluded_scenes or s["log_token"] in excluded_logs:
            reason = "previous_validation_recording"
        elif int(s["name"][-4:]) in blacklist or not {"pose","steeranglefeedback"} <= can.get(s["name"],{}).keys():
            reason = "CAN_unavailable"
        if reason:
            reasons.append(dict(scene_token=s["token"], log_token=s["log_token"],reason=reason))
            continue
        rows = sorted(samples[s["token"]], key=lambda r:r["timestamp"])
        tokens = [r["token"] for r in rows]
        assert len(rows)==s["nbr_samples"] and rows[0]["token"]==s["first_sample_token"] and rows[-1]["token"]==s["last_sample_token"]
        assert [r["prev"] for r in rows]==[""]+tokens[:-1] and [r["next"] for r in rows]==tokens[1:]+[""]
        candidates[s["log_token"]].append(dict(s,location=logs[s["log_token"]]["location"],
            official_split="train",start_timestamp=rows[0]["timestamp"],end_timestamp=rows[-1]["timestamp"],
            sample_tokens=tokens,sample_count=len(rows)))
    cached_scenes = {s["token"] for s in old["S1"]["splits"]["train"]["scenes"]}
    for group in candidates.values():
        group.sort(key=lambda s:(s["token"] not in cached_scenes, rank(s["token"])))
    locations = sorted({logs[t]["location"] for t in candidates})
    order = []
    pools = {loc:sorted([t for t in candidates if logs[t]["location"]==loc],key=rank) for loc in locations}
    while any(pools.values()):
        for loc in locations:
            if pools[loc]:
                order.append(pools[loc].pop(0))
    chosen = []
    attempts = []

    def take(s):
        conflict = [r["token"] for r in chosen if not (
            s["end_timestamp"]+4_000_000 < r["start_timestamp"] or
            s["start_timestamp"] > r["end_timestamp"]+4_000_000)]
        attempts.append(dict(scene_token=s["token"],
            decision="time_conflict" if conflict else "selected",conflicts=conflict))
        if not conflict:
            chosen.append(s)
            return True
        return False

    for log in order:
        for s in candidates[log]:
            if take(s):
                break
    remaining = sorted((s for ss in candidates.values() for s in ss if s not in chosen),
                       key=lambda s:(s["token"] not in cached_scenes, rank(s["token"])))
    for s in remaining:
        if len(chosen)>=100:
            break
        take(s)
    budget = read(start)
    historical_model = 1_033_716_085
    historical_prediction = 298_498_499
    reserve = max(3*historical_model, 2*historical_model+4*historical_prediction+4*90*2**20)
    reserve += 128*2**20
    measured_payload_per_frame = h1["raw_audit"]["keyframe_bytes"]/h1["splits"]["val"]["sample_count"]
    planning_bytes_per_frame = measured_payload_per_frame*1.1
    frame_budget = int((budget["disk_limit_bytes"]-reserve)/planning_bytes_per_frame)
    selected = []
    for s in chosen:
        if (s["token"] in cached_scenes or
                sum(r["sample_count"] for r in selected if r["token"] not in cached_scenes)+s["sample_count"] <= frame_budget):
            selected.append(s)
        else:
            break
    selected.sort(key=lambda s:s["start_timestamp"])
    tokens = [t for s in selected for t in s["sample_tokens"]]
    wanted = set(tokens)
    whitelist = sorted(r["filename"] for r in read_rows(metadata/"sample_data.json")
        if r["sample_token"] in wanted and r["is_key_frame"] and Path(r["filename"]).parts[1] in CHANNELS)
    assert len(whitelist)==7*len(tokens) and len(whitelist)==len(set(whitelist))
    ROOT.mkdir(parents=True,exist_ok=True)
    whitelist_path=ROOT/"required_sensor_files.txt"
    whitelist_text="\n".join(whitelist)+"\n"
    if whitelist_path.exists():
        if whitelist_path.read_text()!=whitelist_text:
            raise ValueError("Existing acquisition filename whitelist differs")
    else:
        whitelist_path.write_text(whitelist_text)
    old_train = old["S1"]["splits"]["train"]["scenes"]
    out = dict(status="BLIND_ACQUISITION_SELECTION",acquisition_split="train",dataset_name="T2_expanded_train_v1",base_commit=BASE,
        metadata_root=str(metadata),metadata_table_sha256=h1["selection_audit"]["metadata_table_sha256"],
        excluded_scene_tokens=sorted(excluded_scenes),excluded_log_tokens=sorted(excluded_logs),
        exclusion_sources={k:[r["token"] for r in v] for k,v in sources.items()},
        candidate_scene_count=sum(map(len,candidates.values())),candidate_log_count=len(candidates),
        planned_target_scenes=100,resource_frame_cap=frame_budget,
        resource_plan=dict(bytes_reserved_for_training_and_evaluation=reserve,assumed_sensor_bytes_per_frame=planning_bytes_per_frame),
        s1_train_retained_after_recording_check=[s["name"] for s in old_train if by_id[s["token"]]["log_token"] not in excluded_logs],
        s1_train_excluded_after_recording_check=[s["name"] for s in old_train if by_id[s["token"]]["log_token"] in excluded_logs],
        selection_rule="Location round robin in sorted location order, SHA256 T2_expanded_v1|log and scene; one scene per recording before additional scenes; prefer existing verified S1 payload within recordings and after recording coverage for the storage budget; global >4s gap.",
        selection_attempts=attempts,candidate_order=[s["token"] for s in chosen],scene_count=len(selected),
        log_count=len({s["log_token"] for s in selected}),sample_count=len(tokens),scenes=selected,
        location_scenes=dict(Counter(s["location"] for s in selected)),
        location_logs=dict(Counter(logs[t]["location"] for t in {s["log_token"] for s in selected})),
        night_scenes=sum("night" in s["description"].lower() for s in selected),
        rain_scenes=sum("rain" in s["description"].lower() for s in selected),
        sample_sequence_sha256=hashlib.sha256("\n".join(tokens).encode()).hexdigest(),
        required_sensor_file_count=len(whitelist),required_sensor_files_sha256=digest(ROOT/"required_sensor_files.txt"),
        used_log_tokens=sorted(excluded_logs),used_scene_tokens=sorted(excluded_scenes),
        splits={"train":dict(scene_count=len(selected),sample_count=len(tokens),scenes=selected)})
    path=ROOT/"selection.json"
    if path.exists():
        if read(path)!=out:
            raise ValueError("Existing acquisition selection differs")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n")
    manifest=REPORT/"dataset_manifest.json"
    if not manifest.exists() or read(manifest).get("status")!="DATA_ACCEPTED":
        manifest.write_text(json.dumps(out,indent=2)+"\n")
    print({k:out[k] for k in ("candidate_scene_count","candidate_log_count","scene_count","log_count","sample_count","location_scenes","location_logs","s1_train_retained_after_recording_check","resource_plan")})


if __name__=="__main__":
    main()
