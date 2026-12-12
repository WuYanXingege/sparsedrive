"""Run paired training streams consecutively. Keep durable per-stage logs."""
import subprocess
import sys
from reproduction.gdc_geometry import WORK,read

if __name__=='__main__':
    assert read(WORK/'smoke/complete.json')['updates']=={'R':2,'G':2}
    for seed in (0,1):
        if not (WORK/f'seed{seed}/complete.json').exists():
            with (WORK/f'train{seed}.log').open('a') as log:
                subprocess.run([sys.executable,'-u','-m','reproduction.gdc_train','--seed',str(seed)],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
        print('Finished paired seed',seed,flush=True)

