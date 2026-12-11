"""Reuse the verified sequential H1 acquisition implementation for isolated T2 training files."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from reproduction import h1_fetch as fetch
from reproduction.h1_resources import counters

ROOT = Path("../reproduction_assets/pnp_expanded_training_v1")
RUN = Path("work_dirs/pnp_expanded_training_v1/acquisition")
REPORT = Path("docs/research/pnp_expanded_training_v1")


def configure():
    fetch.ROOT = ROOT
    fetch.DATA = ROOT/"nuscenes"
    fetch.RUN = RUN
    fetch.REPORT = REPORT/"download_manifest.json"
    fetch.NET = RUN/"network.jsonl"
    fetch.MEMBERS = RUN/"members.jsonl"
    fetch.PLAN = RUN/"object_plan.json"
    fetch.REMAINING_OUTPUT_ALLOWANCE = 3773131254
    def task_budgets():
        record=json.loads((RUN.parent/"start.json").read_text())
        return dict(network=record["network_limit_bytes"],body=record["network_limit_bytes"]-2**30,
                    floor=max(record["free_floor_bytes"],record["first_free_bytes"]-record["disk_limit_bytes"]),
                    startup_free=record["first_free_bytes"])
    fetch.budgets=task_budgets
    ordinary_target=fetch.target
    reuse_index=None
    def verified_target(rel):
        nonlocal reuse_index
        if reuse_index is None:
            reuse_index={r["path"]:r for r in fetch.entries(fetch.MEMBERS) if r.get("reused")}
        path=fetch.DATA/rel
        if path.is_symlink():
            receipt=reuse_index.get(rel)
            if receipt and path.resolve()==Path(receipt["source"]).resolve():
                source=path.resolve()
                roots=[Path("../reproduction_assets/trainval06_eb_pnp_s1/nuscenes").resolve(),
                       Path("../reproduction_assets/nuscenes-mini").resolve()]
                if any(source.is_relative_to(root) for root in roots):
                    return path
        return ordinary_target(rel)
    fetch.target=verified_target
    RUN.mkdir(parents=True,exist_ok=True)
    baseline = RUN/"host_baseline.json"
    if not baseline.exists():
        baseline.write_text(json.dumps(dict(start_uplink=counters(),initial_metered_body_bytes=0,
            monitor_start=datetime.now(timezone.utc).isoformat()),indent=2)+"\n")
    snapshot = RUN.parent/"volume_samples.json"
    if not snapshot.exists():
        snapshot.write_bytes(baseline.read_bytes())
    if not (RUN/"transport.txt").exists():
        (RUN/"transport.txt").write_text("direct_cf\n")


def reuse():
    known = {r["path"] for r in fetch.entries(fetch.MEMBERS)}
    sources = [Path("../reproduction_assets/trainval06_eb_pnp_s1/nuscenes"),
               Path("../reproduction_assets/nuscenes-mini")]
    for rel in (ROOT/"required_sensor_files.txt").read_text().splitlines():
        if rel in known:
            continue
        matches = [p/rel for p in sources if (p/rel).is_file()]
        if not matches:
            continue
        src = matches[0].resolve()
        fetch.sensor_format(src,rel)
        dst = fetch.DATA/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            dst.symlink_to(src)
        assert dst.resolve()==src
        fetch.append(fetch.MEMBERS,dict(path=rel,archive="reused_local_assets",source=str(src),
            bytes=src.stat().st_size,sha256=fetch.sha(src),validation="verified_local_original_format",reused=True))
    records=[r for r in fetch.entries(fetch.MEMBERS) if r.get("reused")]
    if records:
        fetch.atomic_json(RUN/"reused_local_assets.json",dict(
            archive="reused_local_assets",source="Existing S1/mini sensor assets with verified official origin",
            gzip_eof_crc_verified=True,archive_validation_source="../trainval_interface/keyframe-download-manifest.json",
            verification="Individual local file format/SHA256 and existing official 06 archive receipt.",
            retained_member_count=len(records),reused_bytes=sum(r["bytes"] for r in records)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("plan","fetch","status"))
    a=p.parse_args()
    configure()
    if a.stage=="plan":
        fetch.plan()
        fetch.catalog()
        return
    if a.stage=="status":
        print(fetch.entries(fetch.MEMBERS).__len__(),"verified files")
        return
    import fcntl
    with (RUN/"fetch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reuse()
        try:
            fetch.run(workers=32,range_bytes=4*2**20)
        except Exception as exc:
            fetch.report("ACQUISITION_INCOMPLETE",str(exc))
            raise
        record=json.loads(fetch.REPORT.read_text())
        reused=[r for r in fetch.entries(fetch.MEMBERS) if r.get("reused")]
        record["reused_sensor_bytes"]=sum(r["bytes"] for r in reused)
        record["new_retained_sensor_bytes"]=record["retained_sensor_bytes"]-record["reused_sensor_bytes"]
        fetch.atomic_json(fetch.REPORT,record)


if __name__=="__main__":
    main()
