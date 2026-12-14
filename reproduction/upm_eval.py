"""Single frozen S2 stream, token-indexed shared chunks and independent native scoring."""
import sys,time,hashlib,pickle,shutil
from collections import Counter
import cv2
import torch
from mmcv.parallel import scatter
from mmcv.runner import wrap_fp16_model
from mmdet.apis import set_random_seed
from mmdet.models import build_detector
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from reproduction.full_accept import CFG,DOC,ROOT,INFO,MODELS,Config,build_dataset,weights,f,h,read,save,np
from reproduction.checkpoints import load_strict_model
from reproduction.pnp_state_scene import SceneReset
from reproduction.gdc import Capture,digest
from reproduction.gdc_train import count_calls
from reproduction.ome import frozen_r

from reproduction.upm import UPM
from reproduction.ome import QueueReader
from reproduction.upm_epa import W,D
from reproduction.full_eval import dataset,guard,update_hash,VARIABLE
from reproduction.checkpoints import sha256

FORMAL=['A0','R0','R1']+[k+i for i in '01' for k in 'DFU']
TESTS=['mean','fixed','shuffle','diag','half','double']
ARMS=FORMAL+[k+i for i in '01' for k in TESTS]
AUDIT=D/'shared_forward_audit.json'


def incremental(y,a):
    x=y-a[:,None,None,:2]
    return torch.cat([x[:,:,:1],x[:,:,1:]-x[:,:,:-1]],2)[None]


@torch.no_grad()
def infer():
    cfg,ds,m=dataset()
    folder=W/'chunks'
    assert not AUDIT.exists() and not folder.exists()
    specs=read(MODELS)
    assert specs==weights()
    native=build_detector(cfg.model,test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16') is not None: wrap_fp16_model(native)
    load_strict_model(native,specs['A0']['path'],specs['A0']['sha256'])
    native.cuda().eval().requires_grad_(False)
    models={'A0':native}
    for i in range(2):
        model,asset=frozen_r(i)
        assert asset==specs['R'+str(i)]
        models['R'+str(i)]=model
        for arm in 'DFU':
            path=W/f'seed{i}'
            rec=read(path/'complete.json')
            entry=rec['checkpoints'][arm]
            assert rec['updates'][arm]==420 and sha256(entry['path'])==entry['sha256']
            ck=torch.load(entry['path'],map_location='cpu',weights_only=False)
            assert (ck['micro'],ck['arm'],ck['seed'])==(20160,arm,i)
            model=UPM()
            model.load_state_dict(ck['adapter'],strict=True)
            models[arm+str(i)]=model.eval().cuda().requires_grad_(False)
    assert all(not t.training for model in models.values() for t in model.modules())
    def states():
        return {k:[digest(a.named_parameters()),digest(a.named_buffers())] for k,a in models.items()}
    before=states()
    calls=Counter()
    captured={}
    def hook(mod,args,out):
        calls['native_head']+=1
        captured['out']=out
    native.head.register_forward_hook(hook)
    mp=native.head.motion_plan_head
    assert mp.planning_decoder.use_rescore
    capture=Capture(native)
    history=QueueReader(mp.instance_queue)
    ms=Counter()
    shuffled=Counter()
    for key,bank in (('det',native.head.det_head.instance_bank),('map',native.head.map_head.instance_bank)):
        for op in ('get','cache'):
            count_calls(bank,op,calls,key+'_'+op)
    for op in ('get','cache_motion','cache_planning'):
        count_calls(mp.instance_queue,op,calls,op)
    boundary=SceneReset(native,ds)
    order=[t for r in m['splits']['val']['scenes'] for t in r['sample_tokens']]
    indices={r['token']:i for i,r in enumerate(ds.data_infos)}
    stream=torch.utils.data.Subset(ds,[indices[k] for k in order])
    loader=build_dataloader(stream,1,4,dist=False,shuffle=False)
    signatures={k:hashlib.sha256() for k in FORMAL}
    changed=Counter()
    chunks=[]
    rows=[]
    folder.mkdir()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for i,batch in enumerate(loader):
        boundary.prepare(batch)
        token=boundary.tokens[-1]
        assert token==order[i]
        data=scatter(batch,[0])[0]
        original=native(return_loss=False,rescale=True,**data)[0]['img_bbox']
        original={k:(v.cpu() if torch.is_tensor(v) else v) for k,v in original.items()}
        det,_,motion,plan=captured.pop('out')
        ids=det['instance_id'][0]
        ordered,ix=ids.sort()
        assert (ordered>=0).all() and (ordered[1:]>ordered[:-1]).all()
        idx=ix[torch.searchsorted(ordered,original['instance_ids'].cuda())]
        assert torch.equal(ids[idx].cpu(),original['instance_ids'])
        assert torch.equal(det['prediction'][-1][0,idx,:2].cpu(),original['boxes_3d'][:,:2])
        protected=[det['prediction'][-1],det['classification'][-1],det['instance_id'],
                   motion['classification'][-1],motion['prediction'][-1],
                   plan['classification'][-1],plan['prediction'][-1]]
        versions=[v._version for v in protected]
        update_hash(signatures['A0'],original)
        variants={}
        meta={'history':history.valid[0,idx].sum(-1).cpu().numpy()}
        q=torch.arange(len(ids),device=idx.device)
        posterior={}
        for name in ARMS[1:]:
            t0,t1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            t0.record()
            if name[0]=='R':
                inc=models[name](det,motion,capture.query)['inc']
            elif name in FORMAL:
                adapter=models[name]
                z=adapter(det,motion,capture.query,history,q,name[0])
                inc=incremental(z['y'],z['a'])
                if name[0]=='U':
                    posterior[name[-1]]=z
                    meta[name]={k:z[k][idx].cpu().numpy() for k in ('mu','L','cls','rot')}
            else:
                op=name[:-1]
                z=models['U'+name[-1]].transport(posterior[name[-1]].copy(),op)
                inc=incremental(z['y'],z['a'])
                if op=='shuffle':
                    shuffled[name]+=int(z['shuffled'][idx].sum())
            t1.record()
            t1.synchronize()
            ms[name]+=t0.elapsed_time(t1)
            if name not in FORMAL:
                decoded=inc[0,idx].cumsum(-2)+det['prediction'][-1][0,idx,None,None,:2]
                assert torch.isfinite(decoded).all()
                variants[name]={'trajs_3d':decoded.cpu()}
                continue
            modified=dict(motion,prediction=[*motion['prediction'][:-1],inc])
            mr,pr=mp.post_process(det,modified,plan,data)
            item=dict(original,**mr[0],**pr[0])
            for k in (*mr[0],*pr[0]):
                if k not in VARIABLE: assert torch.equal(item[k],original[k]),k
            expected=inc[0,idx].cumsum(-2)+det['prediction'][-1][0,idx,None,None,:2]
            assert torch.equal(item['trajs_3d'],expected.cpu()) and torch.isfinite(expected).all()
            update_hash(signatures[name],item)
            variants[name]={k:item[k].cpu() for k in VARIABLE}
            changed[name]+=int(not torch.equal(item['final_planning'],original['final_planning']))
        assert [v._version for v in protected]==versions and capture.count==i+1
        rows.append((token,original,variants,meta))
        if len(rows)==100 or i+1==len(ds):
            entry={}
            for arm in ARMS:
                p=folder/f'{i+1:04d}-{arm}.pkl'
                subset=[(t,b,aux) if arm=='A0' else (t,v[arm]) for t,b,v,aux in rows]
                with p.open('xb') as out: pickle.dump(subset,out,protocol=4)
                entry[arm]=dict(path=str(p),sha256=f.sha(p),bytes=p.stat().st_size)
            chunks.append(entry)
            rows=[]
            guard()
            print(i+1,'frames',round(time.monotonic()-start,1),'s',flush=True)
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    boundary.save(W/'scene_audit.json')
    hashes={k:x.hexdigest() for k,x in signatures.items()}
    after=states()
    assert before==after and len(set(hashes.values()))==1
    assert len(boundary.events)==150 and set(calls.values())=={6019} and len(calls)==8
    save(AUDIT,dict(frames=len(ds),calls=calls,scenes=len(boundary.events),before=before,after=after,
        inference_order=h.order_hash(boundary.tokens),shared_fields_sha256=hashes,
        shuffled=shuffled,adapter_ms=ms,planning_changes=changed,chunks=chunks,elapsed_s=seconds,peak_mib=torch.cuda.max_memory_allocated()/2**20))

def load(entry,name):
    rec=entry[name]
    p=W/'chunks'/rec['path'].split('/')[-1]
    assert f.sha(p)==rec['sha256']
    with p.open('rb') as src: return pickle.load(src)


def series(name):
    for e in read(AUDIT)['chunks']:
        yield from load(e,name)


def score(name):
    from projects.mmdet3d_plugin.datasets.evaluation.map.vector_eval import VectorEvaluate
    VectorEvaluate.__init__.__defaults__=(4,)
    cfg,ds,m=dataset()
    folder=W/name
    folder.mkdir(exist_ok=True)
    ds.work_dir=str(folder)
    results={}
    sig=hashlib.sha256()
    variants=iter(series(name)) if name!='A0' else None
    for t,b,aux in series('A0'):
        if variants:
            token,update=next(variants)
            assert t==token and set(update)==VARIABLE
            b.update(update)
        results[t]=dict(img_bbox=b)
        update_hash(sig,b)
    assert len(results)==6019 and sig.hexdigest()==read(AUDIT)['shared_fields_sha256'][name]
    ordered=[results[r['token']] for r in ds.data_infos]
    start=time.monotonic()
    mode=cfg.eval_mode.copy()
    if name!='A0':
        mode.update(with_map=False,with_det=False,with_tracking=False)
    metrics=ds.evaluate(ordered,eval_mode=mode,dump_raw_results=False)
    if name!='A0':
        ref=read(W/'A0/metrics.json')
        assert ref['shared_sha256']==sig.hexdigest()
        assert set(metrics)==set(read(W/'current_A0.epa.json')['metrics'])|{'L2','obj_col','obj_box_col'}
        metrics={**ref['metrics'],**metrics}
    save(folder/'metrics.json',dict(seconds=time.monotonic()-start,shared_sha256=sig.hexdigest(),
        frozen_source='A0',metrics={k:float(v) if v is not None and np.isfinite(v) else None for k,v in metrics.items()}))


def audit_motion():
    from reproduction.upm_epa import prepare,evaluate
    cache='current_filtered.pkl'
    if not (W/cache).exists(): prepare(lambda:series('A0'),cache)
    ref=None
    for name in ARMS:
        reference=ref if name in FORMAL else u[name[-1]]
        pairs=evaluate('current_'+name,((r[0],r[1]['trajs_3d'].numpy()) for r in series(name)),reference,cache)
        if name=='A0':
            ref=pairs
            u={}
        if name.startswith('U'): u[name[-1]]=pairs
    print('Native motion and greedy replay agree',flush=True)


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='infer': infer()
    elif cmd=='motion': audit_motion()
    elif cmd in FORMAL: score(cmd)
    else: raise ValueError(cmd)
