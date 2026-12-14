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

ARMS=('A0','R0','R1')
VARIABLE={'trajs_3d','planning_score','final_planning'}
AUDIT=DOC/'shared_forward_audit.json'


def update_hash(h,item):
    # Same canonical order and byte encoding as ome_infer.update_hash.
    def add(x):
        if isinstance(x,(list,tuple)):
            h.update(str(len(x)).encode())
            for y in x: add(y)
        else:
            arr=x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
            assert not arr.dtype.hasobject
            h.update(str((arr.shape,arr.dtype)).encode())
            h.update(arr.tobytes())
    for k in sorted(set(item)-VARIABLE):
        h.update(k.encode())
        add(item[k])


def guard():
    assert shutil.disk_usage('.').free>8*2**30
    assert shutil.disk_usage(ROOT).free>158135414784-59*2**30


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


@torch.no_grad()
def infer():
    cfg,ds,m=dataset()
    folder=ROOT/'chunks'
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
    signatures={k:hashlib.sha256() for k in ARMS}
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
        for name in ARMS[1:]:
            inc=models[name](det,motion,capture.query)['inc']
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
        rows.append((token,original,variants))
        if len(rows)==100 or i+1==len(ds):
            p=folder/f'{i+1:04d}.pkl'
            with p.open('xb') as out: pickle.dump(rows,out,protocol=4)
            chunks.append(dict(path=str(p),sha256=f.sha(p),bytes=p.stat().st_size))
            rows=[]
            guard()
            print(i+1,'frames',round(time.monotonic()-start,1),'s',flush=True)
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    boundary.save(ROOT/'scene_audit.json')
    hashes={k:x.hexdigest() for k,x in signatures.items()}
    after=states()
    assert before==after and len(set(hashes.values()))==1
    assert len(boundary.events)==150 and set(calls.values())=={6019} and len(calls)==8
    save(AUDIT,dict(frames=len(ds),calls=calls,scenes=len(boundary.events),before=before,after=after,
        inference_order=h.order_hash(boundary.tokens),shared_fields_sha256=hashes,
        planning_changes=changed,chunks=chunks,elapsed_s=seconds,peak_mib=torch.cuda.max_memory_allocated()/2**20))


def stream():
    for rec in read(AUDIT)['chunks']:
        p=ROOT/'chunks'/rec['path'].split('/')[-1]
        assert f.sha(p)==rec['sha256']
        with p.open('rb') as src: yield from pickle.load(src)


def score(name):
    # Limit host workers only, preserving the native scorer.
    from projects.mmdet3d_plugin.datasets.evaluation.map.vector_eval import VectorEvaluate
    VectorEvaluate.__init__.__defaults__=(4,)
    cfg,ds,m=dataset()
    folder=ROOT/name
    folder.mkdir(exist_ok=True)
    ds.work_dir=str(folder)
    results={}
    sig=hashlib.sha256()
    for token,base,other in stream():
        if name!='A0': base.update(other[name])
        update_hash(sig,base)
        results[token]=dict(img_bbox=base)
    assert len(results)==6019 and sig.hexdigest()==read(AUDIT)['shared_fields_sha256'][name]
    ordered=[results[r['token']] for r in ds.data_infos]
    start=time.monotonic()
    metrics=ds.evaluate(ordered,eval_mode=cfg.eval_mode,dump_raw_results=False)
    save(folder/'metrics.json',dict(seconds=time.monotonic()-start,shared_sha256=sig.hexdigest(),
        metrics={k:float(v) if np.isfinite(v) else None for k,v in metrics.items()}))


if __name__=='__main__':
    if sys.argv[1]=='infer': infer()
    elif sys.argv[1] in ARMS: score(sys.argv[1])
