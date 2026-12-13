"""Bounded, restartable execution; never rerun a completed native forward."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import WORK, SCRATCH, LOCAL, BASE, save
import argparse
import os
import subprocess
import time
import shutil


def launch(split,stage):
    dest=WORK/split
    dest.mkdir(exist_ok=True)
    marker=dest/('inference.json' if stage=='infer' else 'metrics.json')
    if marker.exists():
        print('Reuse verified',marker,flush=True)
        return
    if stage=='infer':
        if (LOCAL/'runs'/split/'predictions.pkl').exists() or (dest/'audit.json').exists():
            raise RuntimeError('Inspect existing prediction receipt before proceeding')
        if split!='scene':
            assert (WORK/'scene/inference.json').exists()
    else:
        assert (dest/'inference.json').exists()
    cmd=[sys.executable,'-I','-u',str(Path(__file__).with_name('run.py').resolve()),split,stage]
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             MPLCONFIGDIR=str(SCRATCH/'mpl'),OPENCV_FOR_THREADS_NUM='1')
    if stage=='score':
        env['CUDA_VISIBLE_DEVICES']=''
    start=time.time()
    name=f'{stage}-{time.time_ns()}'
    with (dest/f'{name}.log').open('x') as out:
        p=subprocess.Popen(cmd,env=env,cwd=BASE,stdout=out,stderr=subprocess.STDOUT)
        free=[]
        while p.poll() is None:
            free.append((shutil.disk_usage(BASE).free,shutil.disk_usage(SCRATCH).free,shutil.disk_usage(LOCAL).free))
            if free[-1][0]<8*2**30+16*2**20:
                p.terminate()
                p.wait()
                break
            time.sleep(2)
    save(dest/f'{name}.json',dict(command=cmd,started=start,wall_s=time.time()-start,code=p.returncode,
        min_free_bytes=[min(s) for s in zip(*free)],log=str(dest/f'{name}.log')))
    print(split,stage,'exit',p.returncode,'after',round(time.time()-start,2),'s',flush=True)
    if p.returncode or not marker.exists():
        raise RuntimeError(str(dest/f'{name}.log'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['scene','all','score'])
    mode=parser.parse_args().mode
    if mode!='score':
        launch('scene','infer')
    if mode=='all':
        for split in ('S1','H1'):
            launch(split,'infer')
    if mode!='scene':
        for split in ('S1','H1'):
            launch(split,'score')
