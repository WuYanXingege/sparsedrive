"""Sample resources while the parent job runs."""

import time, subprocess, os, shutil, json, psutil, sys
from pathlib import Path

r = Path("/home/ee615/pnp_memory_write_audit_v1")
parent = int(sys.argv[1])
with (r / "resources.jsonl").open("a") as log:
    while psutil.pid_exists(parent):
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        print(
            json.dumps(
                dict(
                    rss=sum(
                        p.memory_info().rss
                        for p in psutil.Process(parent).children(recursive=True)
                        if p.is_running()
                    ),
                    time=time.time(),
                    gpu=gpu,
                    ram=psutil.virtual_memory().available,
                    work=shutil.disk_usage(".").free,
                    home=shutil.disk_usage(r).free,
                )
            ),
            file=log,
            flush=True,
        )
        time.sleep(10)
