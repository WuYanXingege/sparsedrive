"""Run independent native tasks only once per identical input digest."""
import json,subprocess,sys,os
from pathlib import Path

W=Path('/home/ee615/forecast_guided_detection_v1')
D=Path('docs/research/forecast_guided_detection_v1')
MAIN=['A0','R0','R1']+[k+s for s in '01' for k in 'ICMF']


def aliases(kind):
    hashes=json.loads((D/'forward.json').read_text())['hashes']
    seen={}
    return {name:seen.setdefault(hashes[name]['det' if kind=='track' else kind],name) for name in MAIN}


if __name__=='__main__':
    for kind in sys.argv[1:]:
        for name,src in aliases(kind).items():
            if name!=src or (W/(kind+'_'+name)/'result.json').exists(): continue
            print(kind,name,flush=True)
            with (W/f'{kind}_{name}.log').open('a') as fd:
                subprocess.run([sys.executable,'-u','-m','reproduction.fgd_native',name,kind],
                               stdout=fd,stderr=fd,check=True)
