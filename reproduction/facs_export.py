"""Single frozen S2 stream, token-indexed shared chunks and independent native scoring."""
from pathlib import Path
import sys,time,hashlib,pickle,shutil
from collections import Counter
import cv2
import torch
from mmcv.parallel import scatter
from mmcv.runner import wrap_fp16_model
from mmdet.apis import set_random_seed
from mmdet.models import build_detector
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from reproduction.full_accept import CFG,DOC,INFO,MODELS,Config,build_dataset,weights,f,h,read,save,np
from reproduction.checkpoints import load_strict_model
from reproduction.pnp_state_scene import SceneReset
from reproduction.gdc import Capture,digest
from reproduction.gdc_train import count_calls
from reproduction.ome import frozen_r

from reproduction.full_eval import update_hash
DET=('boxes_3d','labels_3d','scores_3d','instance_ids','cls_scores')
PLAN=('final_planning','planning_score')

def put(folder,num,items):
    folder.mkdir(exist_ok=True)
    path=folder/f'{num:04d}.pkl'
    with path.open('xb') as dest: pickle.dump(items,dest,protocol=4)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=f.sha(path))

from reproduction.fgd import raw
from projects.mmdet3d_plugin.models.detection3d.decoder import decode_box
ROOT=Path('/home/ee615/facs_pnp_v1_1')
D=DOC.parent/'facs_pnp_v1_1'
def guard():
    assert shutil.disk_usage('.').free>8*2**30 and shutil.disk_usage(ROOT).free>54*2**30

def dataset(split):
    guard()
    cv2.setNumThreads(1)
    set_random_seed(0,deterministic=True)
    cfg=Config.fromfile(str(CFG))
    m=read(DOC/'dataset_manifest.json')
    assert f.sha(CFG)==m['config_sha256']
    if split=='train':
        m=read(DOC.parent/'pnp_expanded_training_v1/dataset_manifest.json')
        cfg.data.test.update(data_root=m['dataset_root']+'/',ann_file=m['train_infos'])
        assert f.sha(Path(m['train_infos']))==m['train_infos_sha256']
    else:
        assert split=='val' and f.sha(INFO)==m['infos_sha256']
    ds=build_dataset(cfg.data.test)
    return cfg,ds,m

@torch.no_grad()
def infer(split):
    W=ROOT/split
    W.mkdir(exist_ok=True)
    AUDIT=D/(split+'_stream.json')
    cfg,ds,m=dataset(split)
    assert not AUDIT.exists()
    assert weights()==read(MODELS)
    spec=weights()['A0']
    native=build_detector(cfg.model,test_cfg=cfg.get('test_cfg'))
    wrap_fp16_model(native)
    load_strict_model(native,spec['path'],spec['sha256'])
    native.cuda().eval().requires_grad_(False)
    head=native.head
    mp=head.motion_plan_head
    assert mp.planning_decoder.use_rescore
    capture=Capture(native)
    models={}
    if split=='val':
        assert (D/'lock.json').exists()
        for i in range(2): models['R'+str(i)]=frozen_r(i)[0]
    def states():
        return {k:[digest(a.named_parameters()),digest(a.named_buffers())] for k,a in dict(models,A0=native).items()}
    before=states()
    calls=Counter()
    for key,bank in (('det',head.det_head.instance_bank),('map',head.map_head.instance_bank)):
        for op in ('get','cache'): count_calls(bank,op,calls,key+'_'+op)
    for op in ('get','cache_motion','cache_planning'): count_calls(mp.instance_queue,op,calls,op)
    boundary=SceneReset(native,ds)
    order=[t for s in m['splits'][split]['scenes'] for t in s['sample_tokens']]
    indices={r['token']:i for i,r in enumerate(ds.data_infos)}
    loader=build_dataloader(torch.utils.data.Subset(ds,[indices[t] for t in order]),1,4,dist=False,shuffle=False)
    chunks=[]

    rows=[]
    sig={u:hashlib.sha256() for u in ('det','map','plan','motion')}
    ends=set(s['sample_tokens'][-1] for s in m['splits'][split]['scenes'])
    assert len(order)==len(ds)==len(indices)
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i,batch in enumerate(loader):
        boundary.prepare(batch)
        t=boundary.tokens[-1]
        assert t==order[i]
        data=scatter(batch,[0])[0]
        info=ds.data_infos[indices[t]]
        fmap=native.extract_feat(data['img'])
        det,maps,motion,plan=head(fmap,data)
        r=raw(det,motion)

        ids,order_id=r['ids'].sort()
        assert ids.min()>=0 and (ids[1:]>ids[:-1]).all()
        b=head.det_head.post_process(det)[0]
        mr,pr=mp.post_process(det,motion,plan,data)
        b=dict(b,**mr[0],**pr[0])
        idx=order_id[torch.searchsorted(ids,b['instance_ids'].cuda())]
        assert len(idx)==300
        for key,val in zip(('instance_ids','labels_3d','scores_3d','boxes_3d','trajs_3d','trajs_score'),
                (r['ids'],r['c'],r['s'],decode_box(r['a']),r['y'],r['prob'])):
            assert torch.equal(val[idx].cpu(),b[key].cpu()),key
        assert torch.isfinite(r['y']).all()
        for u,keys in [('det',DET),('plan',PLAN),('motion',('trajs_3d','trajs_score'))]:
            update_hash(sig[u],{'field_'+k:b[k].cpu() for k in keys})
        update_hash(sig['map'],head.map_head.post_process(maps)[0])
        arr=lambda v:v.detach().cpu().numpy().copy()
        a={k:arr(b[k]) for k in (*DET,'trajs_3d','trajs_score')}
        a.update(t=t,top=arr(idx),xy=arr(r['a'][:,:2]),classes=arr(r['c']),p=arr(r['p'][idx]),q=arr(r['q'][idx]))
        c,s=a['labels_3d'],a['scores_3d']
        keep=s>=.2
        for l in np.unique(c[keep]):
            keep[np.flatnonzero((c==l)&(s<.2))[:8]]=True
        a.update(rows=np.flatnonzero(keep),feat=arr(r['feat'][idx[keep]]))
        for name,model in models.items():
            inc=model(det,motion,capture.query)['inc']
            mo=dict(motion,prediction=[*motion['prediction'][:-1],inc])
            mm=mp.post_process(det,mo,plan,data)[0][0]
            assert torch.equal(mm['trajs_score'],b['trajs_score'])
            a[name]=arr(mm['trajs_3d'])
        rows.append(a)
        if t in ends:
            guard()
            chunks.append(put(W,i+1,rows))
            rows.clear()
            print(i+1,round(time.monotonic()-start,1),flush=True)
    assert not rows
    after=states()
    assert before==after and capture.count==len(ds) and len(boundary.events)==len(ends) and set(calls.values())=={len(ds)}
    boundary.save(W/'scenes.json')
    hashes={k:g.hexdigest() for k,g in sig.items()}
    save(AUDIT,dict(calls=calls,frames=capture.count,scenes=len(boundary.events),before=before,after=after,
        seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,hashes=hashes,
        chunks=chunks,order=h.order_hash(boundary.tokens)))

if __name__=='__main__': infer(sys.argv[1])
