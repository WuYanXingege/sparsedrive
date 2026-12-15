from pathlib import Path
import csv,json,hashlib,pickle,sys,time
import numpy as np
from collections import defaultdict,Counter
W=Path('/home/ee615/facs_pnp_v1_1')
D=Path('docs/research/facs_pnp_v1_1')
C=('car','pedestrian')
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist())+'\n')
def put(p,x):
    with p.with_suffix('.tmp').open('wb') as f: pickle.dump(x,f,protocol=5)
    p.with_suffix('.tmp').replace(p)
def get(p):
    with p.open('rb') as f:return pickle.load(f)
def table(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def split():
    logs={}
    result=[]
    for k,task,n,L in [('train','expanded_training',4034,49),('val','full_validation',6019,18)]:
        m=read(D.parent/f'pnp_{task}_v1/dataset_manifest.json')
        root=Path(m['dataset_root'] if k=='train' else '/home/ee615/pnp_full_validation_v1/nuscenes')/'v1.0-trainval'
        scenes={r['token']:r for r in read(root/'scene.json')}
        samples={r['token']:r for r in read(root/'sample.json')}
        rows=m['splits'][k]['scenes']
        rank=lambda l:hashlib.sha256(l.encode()).hexdigest()
        logs[k]=sorted(set(s['log_token'] for s in rows),key=rank)
        assert len(logs[k])==L and len({t for s in rows for t in s['sample_tokens']})==n
        for s in rows:
            l=s['log_token'];r=scenes[s['token']]
            assert r['log_token']==l and r['nbr_samples']==len(s['sample_tokens'])
            t=r['first_sample_token']
            for u in s['sample_tokens']:
                assert t==u and samples[t]['scene_token']==s['token']
                t=samples[t]['next']
            assert not t
            result.append(dict(scene=s['name'],token=s['token'],log=l,sha256=rank(l),frames=r['nbr_samples'],
                      role='cal' if k=='train' and l in logs[k][:9] else k))
    assert not set(logs['val'])&set(logs['train'])
    save(D/'split_manifest.json',result)
    print(Counter(x['role'] for x in result))
def blocks(split):
    audit=D/(split+'_stream.json')
    scenes=[v for v in read(D/'split_manifest.json') if (v['role']=='val')==(split=='val')]
    total=0;proof=[]
    for i,s in enumerate(scenes):
        total+=s['frames']
        p=W/split/f'{total:04d}.pkl'
        nextfile=W/split/f"{total+scenes[min(i+1,len(scenes)-1)]['frames']:04d}.pkl"
        start=time.time()
        while not (audit.exists() or nextfile.exists()):
            assert time.time()-start<180
            time.sleep(3)
        proof.append(sha(p))
        yield s,get(p)
    assert proof==[r['sha256'] for r in read(audit)['chunks']]
def cls(c):return np.where(c==8,1,np.where((c==5)|(c==9),2,0))
def actions(a,b):
    s,c=a['scores_3d'],a['labels_3d']
    z=[]
    for l in np.unique(c[cls(c)==b]):
        g=np.flatnonzero(c==l)
        for i in g[s[g]<.2][np.argsort(-s[g[s[g]<.2]],kind='stable')[:8]]:
            for j in g[s[g]>=.2][np.argsort(s[g[s[g]>=.2]],kind='stable')[:3]]:
                z.append((i,j))
    return np.array(sorted(z),int).reshape(-1,2)
if __name__=='__main__': split()
