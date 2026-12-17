from pathlib import Path
from collections import Counter
import hashlib,json
D=Path('docs/research/pnp_dynamic_motion_v1')
S=D.parent/'facs_pnp_v1_1/split_manifest.json'
if __name__=='__main__':
    c=Counter()
    for s in json.loads(S.read_text()):
        if s['role']=='train':c[s['log']]+=s['frames']
    f=[set() for i in range(5)]
    t=[0]*5
    for x in sorted(c,key=lambda x:(-c[x],x)):
        i=min((t[i],i) for i in range(5) if len(f[i])<8)[1]
        t[i]+=c[x];f[i].add(x)
    while True:
        cost,i,j,x,y=min((2*d*(d+t[j]-t[i]),i,j,x,y) for i in range(5) for j in range(i+1,5) for x in f[i] for y in f[j] for d in [c[x]-c[y]])
        if cost>=0:break
        f[i]^={x,y};f[j]^={x,y};t[i]+=c[y]-c[x];t[j]+=c[x]-c[y]
    b=('fold,log_token,frames\n'+''.join(f'{i},{x},{c[x]}\n' for i in range(5) for x in sorted(f[i]))).encode()
    assert hashlib.sha256(b).hexdigest()=='cdd0bd00c22026f34ed65c45dcea3ea31e22c86daa4a662db935e4d7483c94b7'
    (D/'folds_D.csv').write_bytes(b)
    print(t)
