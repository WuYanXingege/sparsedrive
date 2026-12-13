"""Single GPU author inference, then separate native CPU scoring. Run with python -I."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import (BASE, LOCAL, RUNTIME, WORK, SHA, CFG, SCRATCH, REV, save, digest)
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
import pickle
import runpy
import shutil
import time
import cv2
import numpy as np
import torch

REF={'S1':'trainval06_eb_pnp_s1','H1':'pnp_recording_holdout_v1'}
LAST=('last_plan_query','last_planning_classification','last_planning_prediction',
      'last_final_planning_prediction','last_ego_cmd')


def read(p):
    return json.loads(Path(p).read_text())


def file(p):
    return dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p))


def fingerprint(model):
    h=hashlib.sha256()
    for key,val in model.state_dict().items():
        h.update(key.encode())
        h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def setup(split,stage):
    subset='S1' if split=='scene' else split
    src=BASE.parent/'reproduction_assets'/REF[subset]
    raw,infos=src/'nuscenes',src/'infos/nuscenes_infos_val.pkl'
    previous=BASE/f'work_dirs/ome_pnp_v1/seed0_{subset}'
    manifest=read(read(previous/'A0/input.json')['manifest'])
    if subset=='S1':
        manifest=manifest['S1']
    selection=manifest.get('validation',manifest)
    verify=runpy.run_path(str(BASE/'scripts/eval_nuscenes_keyframe_subset.py'))['verify_split']
    _,n,_,info_hash=verify(raw,infos,selection)
    assert n==dict(S1=765,H1=761)[subset] and info_hash==read(previous/'inference.json')['infos']
    order=read(previous/'actual_sample_order.json')
    work=WORK/split
    scratch=LOCAL/'runs'/split
    work.mkdir(exist_ok=True)
    (scratch/'data').mkdir(exist_ok=True,parents=True)
    assert shutil.disk_usage(BASE).free>8*2**30+40*2**20
    link=scratch/'data/nuscenes'
    if not link.exists():
        link.symlink_to(raw,target_is_directory=True)
    assert link.resolve()==raw.resolve()
    os.chdir(scratch)
    sys.path.insert(0,str(RUNTIME))
    assert str(BASE) not in sys.path and sys.flags.isolated
    from mmcv import Config
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataset
    import projects.mmdet3d_plugin as plugin
    assert Path(plugin.__file__).is_relative_to(RUNTIME)
    for name,module in list(sys.modules.items()):
        if name.startswith('projects.') and getattr(module,'__file__',None):
            assert Path(module.__file__).is_relative_to(RUNTIME),name
    cv2.setNumThreads(1)
    set_random_seed(0,deterministic=True)
    cfg=Config.fromfile(str(RUNTIME/CFG))
    cfg.model.pretrained=None
    cfg.model.img_backbone.pretrained=None
    cfg.model.train_cfg=None
    cfg.data.samples_per_gpu=1
    cfg.data.workers_per_gpu=4
    cfg.data.test.work_dir=str(scratch)
    for d in (cfg.data.test,cfg.data.test.eval_config):
        d.data_root=str(raw)
        d.ann_file=str(infos)
        d.load_interval=1
    assert (cfg.fut_mode,cfg.fut_ts,cfg.ego_fut_mode,cfg.ego_fut_ts)==(6,12,6,6)
    cfg.dump(str(work/'resolved_config.py'))
    ds=build_dataset(cfg.data.test)
    assert len(ds)==n and order['tokens']==[x['token'] for x in ds.data_infos]
    scenes={x['token']:x for x in read(raw/'v1.0-trainval/scene.json')}
    samples={x['token']:x for x in read(raw/'v1.0-trainval/sample.json')}
    if split=='scene':
        first=ds.data_infos[0]['scene_token']
        ds.data_infos=[r for r in ds.data_infos if r['scene_token']==first]
    tokens=[x['token'] for x in ds.data_infos]
    blocks=[]
    for i,x in enumerate(ds.data_infos):
        t=x['token']
        m=samples[t]
        sc=x['scene_token']
        assert m['scene_token']==sc and m['timestamp']==x['timestamp']
        assert x['gt_agent_fut_trajs'].shape[1:]==(12,2) and x['gt_ego_fut_trajs'].shape==(6,2)
        if not blocks or blocks[-1]['scene']!=sc:
            blocks.append(dict(scene=sc,name=scenes[sc]['name'],start=i,count=0))
        blocks[-1]['count']+=1
        assert m['prev']==('' if i==blocks[-1]['start'] else tokens[i-1])
        assert m['next']==('' if scenes[sc]['last_sample_token']==t else tokens[i+1])
    assert len(set(b['scene'] for b in blocks))==len(blocks)==(1 if split=='scene' else 19)
    assert all(b['count']==scenes[b['scene']]['nbr_samples'] for b in blocks)
    data=dict(split=split,tokens=tokens,infos_sha256=info_hash,infos=str(infos),raw=str(raw),blocks=blocks,
              sequence_sha256=hashlib.sha256('\n'.join(tokens).encode()).hexdigest())
    if stage=='infer':
        save(work/'data.json',data)
    else:
        assert read(work/'data.json')==data
    return cfg,ds,data,work,scratch


def build(cfg):
    from mmcv.runner import wrap_fp16_model
    from mmdet.models import build_detector
    path=LOCAL/'iter_29300.pth'
    assert path.stat().st_size==1037425791 and digest(path)==SHA
    ck=torch.load(path,map_location='cpu',weights_only=True)
    state={k.removeprefix('module.'):v for k,v in ck['state_dict'].items()}
    anchors={}
    for key,name in [('det_head.instance_bank.anchor','det_900'),('map_head.instance_bank.anchor','map_100'),
                     ('motion_plan_head.motion_anchor','motion_6'),('motion_plan_head.plan_anchor','plan_6')]:
        array=state['head.'+key].numpy()
        dest=Path('data/kmeans')/f'kmeans_{name}.npy'
        dest.parent.mkdir(exist_ok=True)
        np.save(dest,array)
        anchors[key]=dict(shape=list(array.shape),sha256=digest(dest))
    meta=ck['meta']
    del ck
    model=build_detector(cfg.model,test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16') is not None:
        wrap_fp16_model(model)
    result=model.load_state_dict(state,strict=True)
    assert list(meta['CLASSES'])==list(cfg.class_names)
    env={p:importlib.metadata.version(p) for p in ('torch','numpy','mmdet','nuscenes-devkit','mmcv-full')}
    provenance=dict(checkpoint=str(path),sha256=SHA,bytes=path.stat().st_size,revision=REV,
        tensors=len(state),missing=result.missing_keys,unexpected=result.unexpected_keys,
        metadata_iter=meta['iter'],checkpoint_config_sha256=hashlib.sha256(meta['config'].encode()).hexdigest(),
        anchors=anchors,env=env,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        python=sys.version,interpreter=sys.executable,plugin_root=str(RUNTIME),isolated=sys.flags.isolated,
        parameters=sum(v.numel() for v in model.parameters()))
    print(provenance,flush=True)
    model.cuda().requires_grad_(False).eval()
    return model,provenance


def reset(model):
    head=model.head
    for mod in (head.det_head,head.map_head):
        bank=mod.instance_bank
        bank.reset()
        if hasattr(mod.sampler,'dn_metas'):
            mod.sampler.dn_metas=None
        assert bank.prev_id==0 and all(getattr(bank,k) is None for k in (
            'cached_anchor','cached_feature','mask','metas','instance_id','confidence','temp_confidence'))
    mp=head.motion_plan_head
    q=mp.instance_queue
    q.reset()
    assert not q.anchor_queue and not q.ego_anchor_queue and not q.instance_feature_queue and not q.ego_feature_queue
    assert all(getattr(q,k) is None for k in ('metas','period','prev_confidence','prev_instance_id','ego_period','prev_ego_status'))
    for key in LAST:
        val=getattr(mp,key)
        assert val.shape[0]==1
        setattr(mp,key,torch.zeros_like(val))
    assert all(not getattr(mp,key).any() for key in LAST)


@torch.no_grad()
def infer(cfg,ds,data,work,scratch):
    from mmcv.parallel import scatter
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader
    assert not (work/'inference.json').exists() and not (scratch/'predictions.pkl').exists()
    assert shutil.disk_usage(scratch).free>1200*2**20
    loader=build_dataloader(ds,1,4,dist=False,shuffle=False)
    model,prov=build(cfg)
    save(work/'load.json',prov)
    before=fingerprint(model)
    head=model.head
    mp=head.motion_plan_head
    calls=Counter()
    def count(obj,field,label):
        op=getattr(obj,field)
        def wrapper(*args,**kwargs):
            calls[label]+=1
            return op(*args,**kwargs)
        setattr(obj,field,wrapper)
    for name,bank in [('det',head.det_head.instance_bank),('map',head.map_head.instance_bank)]:
        for op in ('get','cache'):
            count(bank,op,name+'_'+op)
    for op in ('get','cache_motion','cache_planning'):
        count(mp.instance_queue,op,op)
    import importlib
    module=importlib.import_module(mp.__module__)
    count(module,'NextTokenPredictor','dynamic_predictor')
    captured={}
    def inspect(_,args,out):
        captured['plan']=out[-1]
    mp.register_forward_hook(inspect)
    starts={b['start'] for b in data['blocks']}
    outputs=[]
    seq=[]
    checks=Counter()
    peak=0
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for i,batch in enumerate(loader):
        token=batch['img_metas'].data[0][0]['token']
        assert token==data['tokens'][i]
        if i in starts:
            reset(model)
        else:
            assert mp.instance_queue.metas['img_metas'][0]['token']==seq[-1]
            assert mp.nusc.get('sample',token)['prev']==seq[-1]
        seq.append(token)
        inputs=scatter(batch,[0])[0]
        res=model(return_loss=False,rescale=True,**inputs)[0]['img_bbox']
        res={k:(v.cpu() if torch.is_tensor(v) else v) for k,v in res.items()}
        plans=captured.pop('plan')
        for k in ('prediction','prediction_refined'):
            val=plans[k][-1].reshape(3,6,6,2).cumsum(-2).cpu()
            checks[k]+=int(torch.equal(val,res['planning']))
        assert res['trajs_3d'].shape[1:]==(6,12,2) and res['final_planning'].shape==(6,2)
        assert all(torch.isfinite(v).all() for v in res.values() if torch.is_tensor(v))
        assert all(np.isfinite(res[k]).all() for k in ('vectors','scores'))
        outputs.append(dict(img_bbox=res))
        free,total=torch.cuda.mem_get_info()
        peak=max(peak,total-free)
        if i%100==0:
            print('frame',i+1,len(ds),token,flush=True)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    pred=scratch/'predictions.pkl'
    with pred.open('xb') as f:
        pickle.dump(outputs,f,protocol=4)
    n=len(seq)
    summary=dict(frames=n,scene_resets=len(starts),calls=calls,plan_tensor_equal_frames=checks,
                 sequence_sha256=hashlib.sha256('\n'.join(seq).encode()).hexdigest(),
                 elapsed_s=elapsed,ms_per_frame=1000*elapsed/n,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,sampled_device_used_mib=peak/2**20,
                 weights_before=before,weights_after=fingerprint(model),prediction=file(pred))
    save(work/'audit.json',summary)
    assert seq==data['tokens'] and n==len(ds) and before==summary['weights_after']
    assert all(calls[k]==n for k in ('det_get','det_cache','map_get','map_cache','get','cache_motion','cache_planning'))
    assert checks['prediction']==n
    save(work/'inference.json',summary)
    print(summary,flush=True)


def score(cfg,ds,data,work,scratch):
    assert data['split']!='scene' and not (work/'metrics.json').exists()
    receipt=read(work/'inference.json')
    pred=scratch/'predictions.pkl'
    assert receipt['prediction']==file(pred) and receipt['sequence_sha256']==data['sequence_sha256']
    with pred.open('rb') as f:
        rows=pickle.load(f)
    assert len(rows)==len(ds)
    mode=dict(cfg.eval_mode)
    mode.update(with_det=True,with_tracking=True,with_motion=True,with_map=True,with_planning=True)
    started=time.monotonic()
    results=ds.evaluate(rows,eval_mode=mode)
    # The devkit returns NaN for undefined class-specific errors (e.g. cone yaw).
    # Preserve those as explicit nulls. Never substitute a zero or a class mean.
    metrics={k:float(v) if np.isfinite(float(v)) else None for k,v in results.items()}
    save(work/'metrics.json',dict(eval_mode=mode,seconds=time.monotonic()-started,
        prediction_sha256=receipt['prediction']['sha256'],metrics=metrics,
        undefined=[k for k,v in metrics.items() if v is None]))
    print(metrics,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['S1','H1','scene'])
    p.add_argument('stage',choices=['infer','score'])
    args=p.parse_args()
    fn=infer if args.stage=='infer' else score
    fn(*setup(args.split,args.stage))
