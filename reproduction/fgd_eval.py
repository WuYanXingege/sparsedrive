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

def dataset():
    guard()
    cv2.setNumThreads(1)
    set_random_seed(0,deterministic=True)
    m=read(DOC/'dataset_manifest.json')
    assert m['status']=='ACCEPTED' and m['infos_sha256']==f.sha(INFO) and f.sha(CFG)==m['config_sha256']
    cfg=Config.fromfile(str(CFG))
    ds=build_dataset(cfg.data.test)
    assert h.order_hash([x['token'] for x in ds.data_infos])==m['native_timestamp_order_sha256']
    return cfg,ds,m
from reproduction.fgd import W,D,ARMS,Review,History,raw,select,sample,private,adjust
from reproduction.full_eval import update_hash

MAIN=['A0','R0','R1']+[k+s for s in '01' for k in ARMS]
TESTS=[k+s for s in '01' for k in ('mean','shuffle','rotate','score','center')]
ALL=MAIN+TESTS
AUDIT=D/'forward.json'
DET=('boxes_3d','labels_3d','scores_3d','instance_ids','cls_scores')
PLAN=('final_planning','planning_score')


def guard():
    assert shutil.disk_usage('.').free>8*2**30 and shutil.disk_usage(W).free>110311854080-45*2**30


def load(k):
    z=read(W/('seed'+k[1])/'complete.json')
    p=z['checkpoints'][k[0]]
    assert z['updates'][k[0]]==420 and f.sha(Path(p['path']))==p['sha256']
    w=torch.load(p['path'],weights_only=False,map_location='cpu')
    assert w['micro']==20160 and w['seed']==int(k[1]) and w['arm']==k[0]
    model=Review()
    model.load_state_dict(w['adapter'],strict=True)
    return model.cuda().eval().requires_grad_(False)


def put(folder,num,items):
    folder.mkdir(exist_ok=True)
    path=folder/f'{num:04d}.pkl'
    with path.open('xb') as dest: pickle.dump(items,dest,protocol=4)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=f.sha(path))


def restore(rec,kind):
    path=Path(rec[kind]['path'])
    assert f.sha(path)==rec[kind]['sha256']
    with open(path,'rb') as src: return pickle.load(src)


def stream(name):
    for rec in read(AUDIT)['chunks']:
        block=restore(rec,'base')
        other=restore(rec,name) if name!='A0' else [None]*len(block)
        for (t,base,rel,prob),out in zip(block,other,strict=True):
            if out:
                if not name.startswith('R'):
                    idx=out.pop('index')
                    out['trajs_3d']=rel[idx]+out['boxes_3d'][:,None,None,:2]
                    out['trajs_score']=prob[idx]
                base.update(out)
            yield t,base


def details():
    for rec in read(AUDIT)['chunks']:
        for (t,base,rel,prob),a in zip(restore(rec,'base'),restore(rec,'audit'),strict=True):
            yield t,base,a,rel,prob


def stats(v,x,r,ix,pts):
    delta=v[:,1:]
    shift=pts-r['a'][ix,:2].cpu().numpy()[:,None]
    d=np.linalg.norm(shift,axis=-1)
    dup=np.linalg.norm(pts[:,:,None]-pts[:,None],axis=-1)<.01
    return np.stack([x[2].sum(1).cpu().numpy(),d.mean(1),np.triu(dup,1).sum((1,2))/15,
                     delta.norm(dim=1).cpu().numpy(),v[:,0].cpu().numpy()],1)


@torch.no_grad()
def infer():
    cfg,ds,m=dataset()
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
    models={k:load(k) for k in MAIN[3:]}
    for i in range(2): models['R'+str(i)]=frozen_r(i)[0]
    def states():
        return {k:[digest(a.named_parameters()),digest(a.named_buffers())] for k,a in dict(models,A0=native).items()}
    before=states()
    calls=Counter()
    for key,bank in (('det',head.det_head.instance_bank),('map',head.map_head.instance_bank)):
        for op in ('get','cache'): count_calls(bank,op,calls,key+'_'+op)
    for op in ('get','cache_motion','cache_planning'): count_calls(mp.instance_queue,op,calls,op)
    boundary=SceneReset(native,ds)
    hist=History()
    order=[t for s in m['splits']['val']['scenes'] for t in s['sample_tokens']]
    indices={r['token']:i for i,r in enumerate(ds.data_infos)}
    loader=build_dataloader(torch.utils.data.Subset(ds,[indices[t] for t in order]),1,4,dist=False,shuffle=False)
    chunks=[]
    rows={k:[] for k in ['base','audit']+ALL[1:]}
    sig={k:{u:hashlib.sha256() for u in ('det','map','plan','motion')} for k in ALL}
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
        ix=select(r)
        pts,a=hist.read(r,ix,info,boundary.events[-1]['frame_index']==i,True)
        x=sample(fmap,data,r,ix,pts)
        changes={k:models[k](x[k[0]]) for k in MAIN[3:]}
        for s in '01':
            v=changes['F'+s]
            for n,key in zip(['mean','shuffle','rotate'],'MST'):
                changes[n+s]=models['F'+s](x[key])
            changes['score'+s]=v*v.new_tensor([1,0,0])
            changes['center'+s]=v*v.new_tensor([0,1,1])
        cpu=lambda v:v.detach().cpu().contiguous()
        ids,order_id=r['ids'].sort()
        assert ids.min()>=0 and (ids[1:]>ids[:-1]).all()
        rel=cpu(motion['prediction'][-1][0].cumsum(-2))
        prob=cpu(r['prob'])
        a.update({k:cpu(r[k]).numpy() for k in ('a','ids','c','p','q','s')})
        a.update(ix=cpu(ix).numpy(),pts=pts,valid={k:cpu(v[2]).numpy() for k,v in x.items()},delta={},stats={})
        map_result=head.map_head.post_process(maps)[0]
        for name in ALL:
            dd,mo=det,motion
            if name.startswith('R'):
                inc=models[name](det,motion,capture.query)['inc']
                mo=dict(motion,prediction=[*motion['prediction'][:-1],inc])
            elif name!='A0':
                y=changes[name]
                dd=private(det,r,ix,y)
                code={'mean':'M','shuffle':'S','rotate':'T','score':'F','center':'F'}.get(name[:-1],name[0])
                l,dp=adjust(r,ix,y)
                a['delta'][name]=cpu(torch.cat([(l.sigmoid()*r['q'][ix]-r['s'][ix])[:,None],dp],1)).numpy()
                a['stats'][name]=stats(y,x[code],r,ix,pts[code])
            b=head.det_head.post_process(dd)[0]
            mr,pr=mp.post_process(dd,mo,plan,data)
            b={k:cpu(v) for k,v in dict(b,**mr[0],**pr[0]).items()}
            idx=cpu(order_id[torch.searchsorted(ids,b['instance_ids'].cuda())])
            assert len(idx)==300 and torch.equal(cpu(r['ids'])[idx],b['instance_ids'])
            assert torch.equal(cpu(dd['prediction'][-1][0])[idx,:2],b['boxes_3d'][:,:2])
            assert torch.equal(prob[idx],b['trajs_score'])
            assert torch.isfinite(b['trajs_3d']).all()
            if not name.startswith('R'):
                assert torch.equal(rel[idx]+b['boxes_3d'][:,None,None,:2],b['trajs_3d'])
            for u,keys in [('det',DET),('plan',PLAN),('motion',('trajs_3d','trajs_score'))]:
                update_hash(sig[name][u],{'field_'+k:b[k] for k in keys})
            update_hash(sig[name]['map'],map_result)
            if name=='A0':
                a['top']=idx.numpy()
                rows['base'].append((t,{**{k:b[k] for k in (*DET,*PLAN,'trajs_score','trajs_3d')},**map_result},rel,prob))
            elif name.startswith('R'):
                rows[name].append({k:b[k] for k in (*PLAN,'trajs_3d')})
            else:
                rows[name].append(dict(index=idx,**{k:b[k] for k in (*DET,*PLAN)}))
        rows['audit'].append(a)
        hist.cache(r,info)
        if (i+1)%100==0 or i+1==len(ds):
            guard()
            chunks.append({k:put(W/k,i+1,v) for k,v in rows.items()})
            for v in rows.values(): v.clear()
            print(i+1,round(time.monotonic()-start,1),flush=True)
    after=states()
    assert before==after and capture.count==6019 and len(boundary.events)==150 and set(calls.values())=={6019}
    boundary.save(W/'scenes.json')
    hashes={k:{u:g.hexdigest() for u,g in z.items()} for k,z in sig.items()}
    assert len({z['map'] for z in hashes.values()})==1
    assert all(hashes[k]['det']==hashes['A0']['det'] for k in ['R0','R1'])
    save(AUDIT,dict(calls=calls,frames=capture.count,scenes=len(boundary.events),before=before,after=after,
        seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,hashes=hashes,
        chunks=chunks,order=h.order_hash(boundary.tokens)))


if __name__=='__main__': infer()
