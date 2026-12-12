"""Track working volume separately from bounded, one-at-a-time scoring scratch."""
from pathlib import Path
import shutil
import time
from reproduction.gdc_geometry import WORK,read,write_json

path=WORK/'volume.json'
out=read(path) if path.exists() else dict(start_free_bytes=9770770432,minimum_free_bytes=9770770432,
    measurement='Start df plus 5 s samples from shortly after seed 0 began. Includes other volume activity.',
    samples=0,started=time.time())
while True:
    free=shutil.disk_usage('.').free
    out.update(samples=out['samples']+1,latest=time.time(),latest_free_bytes=free,
               minimum_free_bytes=min(free,out['minimum_free_bytes']))
    tmp=path.with_suffix('.tmp')
    write_json(tmp,out)
    tmp.replace(path)
    if (WORK/'stop.monitor').exists():
        break
    time.sleep(5)
