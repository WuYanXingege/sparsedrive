"""Record sampled volume headroom and host uplink counts during H1 data preparation/evaluation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time

from reproduction.run_h1 import WORK


def now():
    return datetime.now(timezone.utc).isoformat()


def counters():
    rows = [s.split() for s in Path("/proc/net/route").read_text().splitlines()[1:]]
    names = [s[0] for s in rows if s[1] == "00000000"]
    if not names:
        return {}
    result = {}
    for face in names:
        base = Path("/sys/class/net") / face / "statistics"
        result[face] = {k: int((base / k).read_text()) for k in ("rx_bytes", "tx_bytes")}
    return result


def file_bytes(root):
    # Include files newly created here and do not follow symlinks to shared maps/metadata.
    return sum(f.stat().st_size for f in root.rglob("*") if not f.is_symlink() and f.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("watch","stop"))
    action=parser.parse_args().action
    path=WORK/"volume_samples.json"
    stop=WORK/"monitor.stop"
    if action=="stop":
        stop.touch()
        return
    record=json.loads(path.read_text()) if path.exists() else {
        "monitor_start":now(),"start_uplink":counters(),
        "first_free_bytes":json.loads((WORK/"start.json").read_text())["first_free_bytes"],
        "measurement":"Work-volume free bytes sampled every 2 seconds; host default uplink RX/TX counters cover "
                      "all host traffic during this interval, not solely data acquisition."}
    if "initial_metered_body_bytes" not in record:
        ledger=WORK/"acquisition/network.jsonl"
        record["initial_metered_body_bytes"]=sum(json.loads(l).get("received",0) for l in ledger.read_text().splitlines()) if ledger.exists() else 0
    while True:
        free=shutil.disk_usage(".").free
        record["min_free_bytes"]=min(record.get("min_free_bytes",record["first_free_bytes"]),free)
        record.update(last_free_bytes=free,latest_uplink=counters(),last_sample_utc=now(),
                      max_sampled_volume_delta_bytes=record["first_free_bytes"]-record["min_free_bytes"])
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,indent=2)+"\n")
        tmp.replace(path)
        if stop.exists():
            return
        time.sleep(2)


if __name__=="__main__":
    main()
