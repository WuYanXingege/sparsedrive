"""Single-stream native-loss local joint adaptation on T2."""
import sys, json, time, os, random, shutil, hashlib
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import scatter
from mmcv.runner import wrap_fp16_model
from mmdet.apis import set_random_seed
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from projects.mmdet3d_plugin.apis.single_gpu import capture_rng_state,restore_rng_state
from reproduction.checkpoints import load_strict_model,sha256
from reproduction.gdc import digest
from reproduction.gdc_train import count_calls,rate
from reproduction.gdc_geometry import A0
from reproduction.pnp_state_scene import SceneReset
from reproduction.vcm import VCM

ROOT=Path('/home/ee615/vcm_pnp_v1')
DOC=Path('docs/research/vcm_pnp_v1')
CFG='projects/configs/pnp_expanded_training/train.py'
BASE='ckpt/sparsedrive_stage2.pth'


def save(path,x):
    path.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def build(cfg,arm):
    cfg.model.img_backbone.with_cp=False
    model=build_detector(cfg.model)
    wrap_fp16_model(model)
    load_strict_model(model,BASE,A0)
    model.cuda().eval()
    head=model.head
    d=head.det_head
    assert d.operation_order[-7:]==['temp_gnn','gnn','norm','deformable','ffn','norm','refine']
    blocks=tuple(f'head.det_head.layers.{i}.' for i in range(len(d.layers)-7,len(d.layers)))
    for key,p in model.named_parameters():
        p.requires_grad_(p.requires_grad and key.startswith(blocks+('img_backbone.layer4.','img_neck.',
                         'head.det_head.anchor_encoder.','head.motion_plan_head.')))
    if arm!='A':
        with torch.random.fork_rng(devices=[0]):
            model.vcm=VCM(arm).cuda()
            model.vcm.install(model)
    return model


def restore(model,ck):
    assert ck['base']==A0
    state=model.state_dict()
    state.update(ck['delta'])
    model.load_state_dict(state,strict=True)
    assert digest(model.state_dict().items())==ck['digest']


def train(name):
    smoke=name=='smoke'
    seed=0 if smoke else int(name[-1])
    arm='J' if smoke else name[0]
    root=ROOT/name
    root.mkdir(parents=True,exist_ok=True)
    if (root/'complete.json').exists():
        return
    assert shutil.disk_usage('.').free>8*2**30 and shutil.disk_usage(root).free>5*2**30
    cv2.setNumThreads(1)
    set_random_seed(seed,deterministic=True)
    cfg=Config.fromfile(CFG)
    assert sha256(cfg.data.train.ann_file)=='c869c82ac45a1d18d9be0fccba97ea4250b758be38c4a684e167b37e90a4bf1f'
    ds=build_dataset(cfg.data.train)
    assert len(ds)==4034 and list(ds.data_aug_conf.rot3d_range)==[0,0]
    index={x['token']:i for i,x in enumerate(ds.data_infos)}
    loader=build_dataloader(ds,1,6,dist=False,seed=seed,runner_type='IterBasedRunner')
    model=build(cfg,arm)
    v=getattr(model,'vcm',None)
    reset=SceneReset(model,ds)
    buffers={k:t.cpu().clone() for k,t in model.named_buffers() if k in model.state_dict()}
    model.train()
    for k,m in model.named_modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) and (k.startswith('img_backbone') or not any(p.requires_grad for p in m.parameters())):
            m.eval()
    ps={k:p for k,p in model.named_parameters() if p.requires_grad}
    group=lambda k: 0 if k.startswith('img_backbone') else 2 if k.startswith('vcm.') else 1
    groups=[dict(params=[p for k,p in ps.items() if group(k)==j],lr=lr,base=lr)
            for j,lr in enumerate([3e-6,3e-5,3e-4])]
    opt=torch.optim.AdamW(groups,weight_decay=.001)
    scaler=torch.amp.GradScaler('cuda',init_scale=1536)
    calls=Counter()
    for key,bank in [('det',model.head.det_head.instance_bank),('map',model.head.map_head.instance_bank)]:
        for op in ('get','cache')+(('get_instance_id',) if key=='det' else ()):
            count_calls(bank,op,calls,key+'_'+op)
    for op in ('get','cache_motion','cache_planning'):
        count_calls(model.head.motion_plan_head.instance_queue,op,calls,op)
    initial={k:digest([(k,p)]) for k,p in ps.items()}
    spec=dict(groups=[sum(p.numel() for p in g['params']) for g in groups],
              frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),initial=initial)
    print(name,spec['groups'],spec['frozen'])
    save(root/'whitelist.json',spec)
    if arm!='A' and not smoke:
        prev=json.loads((ROOT/f'A{seed}/whitelist.json').read_text())['initial']
        assert prev=={k:h for k,h in initial.items() if group(k)!=2}
        if arm=='J':
            assert initial==json.loads((ROOT/f'I{seed}/whitelist.json').read_text())['initial']
    end=192 if smoke else 20160
    path=root/'state.pth'
    start=updates=0
    # Reproduce the exact sequence and augmentation stream independently of prefetch.
    import itertools
    schedule=list(itertools.islice(iter(loader.batch_sampler),end))
    signature=hashlib.sha256(repr(schedule).encode()).hexdigest()
    if path.exists():
        ck=torch.load(path,weights_only=False,map_location='cpu')
        assert ck['name']==name and ck["sampler"] in (signature,hashlib.sha256(repr(schedule[:96]).encode()).hexdigest())
        restore(model,ck)
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['amp'])
        updates=ck['updates']
        start=ck['step']
        restore_rng_state(ck['rng'])
        del ck
    class Stream:
        def __getitem__(self,i):
            random.seed(seed*100000+i)
            np.random.seed(seed*100000+i)
            torch.random.default_generator.manual_seed(seed*100000+i)
            return ds[schedule[i][0]]
    batches=torch.utils.data.DataLoader(Stream(),sampler=range(start,end),num_workers=5,
            collate_fn=loader.collate_fn,batch_size=1,generator=torch.Generator().manual_seed(seed))
    prev=None
    losses=Counter()
    gradients={}
    resets=0
    peakerr=0
    clock=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trace=(root/f'trace-{start}.txt').open('w')
    for step,batch in enumerate(batches,start+1):
        token,scene=reset.identify(batch)
        i=index[token]
        assert i==schedule[step-1][0]['idx']
        stamp=ds.data_infos[i]['timestamp']
        group_id=int(ds.flag[i])
        boundary=prev is None or prev[:3]!=(scene,group_id,i-1) or not 0<stamp-prev[3]<=2000000
        if boundary:
            reset.previous_scene=None
            if v: v.history.clear()
            resets+=1
        reset.prepare(batch)
        prev=(scene,group_id,i,stamp)
        print(step,token,scene,group_id,int(boundary),file=trace)
        data=scatter(batch,[0])[0]
        out=model(**data)
        loss,logs=model._parse_losses(out)
        losses.update(logs)
        if v and not boundary:
            peakerr=max(peakerr,float(v.check))
            assert peakerr<=1e-4 and torch.isfinite(v.check)
            if smoke and updates and len(gradients)<2:
                targets=dict(query=v.query,encoder=v.encoder[0].weight,cost=v.phi.weight,
                        sampled=v.visual,fpn=model.img_neck.fpn_convs[2].conv.weight,
                        backbone=model.img_backbone.layer4[-1].conv3.weight)
                for prefix in ('det','motion'):
                    l=sum(x.mean() for k,x in out.items() if k.startswith(prefix))
                    grads=torch.autograd.grad(l,list(targets.values()),retain_graph=True,allow_unused=True)
                    values={k:float(g.norm()) if g is not None else 0 for k,g in zip(targets,grads)}
                    if all(np.isfinite(z) and z>0 for z in values.values()):
                        gradients[prefix]=values
                    elif step<100: print(prefix,values)
        assert torch.isfinite(loss)
        scaler.scale(loss/48).backward()
        if step==1: print('losses',logs.keys())
        if step%48: continue
        for g in opt.param_groups:
            g['lr']=g['base']*rate(updates)/.0003
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(list(ps.values()),25)
        scale=scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        updates+=int(scaler.get_scale()>=scale)
        opt.zero_grad(set_to_none=True)
        trace.flush()
        record=dict(step=step,updates=updates,scale=scaler.get_scale(),norm=str(float(norm)),
            lr=[g['lr'] for g in opt.param_groups],loss=losses['loss']/48,resets=resets,
            residual=peakerr,elapsed=time.monotonic()-clock,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        print(record,flush=True)
        save(root/f'loss-{step}.json',dict(record,losses={k:x/48 for k,x in losses.items()}))
        losses.clear()
        assert len(calls)==8 and all(n==step-start for n in calls.values()),calls
        assert not v or v.writes==step-start
        if step%960==0 or step==end:
            state=model.state_dict()
            changed=[k for k,b in buffers.items() if not torch.equal(b,state[k].cpu())]
            assert not any(k.startswith('img_backbone') for k in changed)
            ck=dict(name=name,base=A0,delta={k:state[k].cpu() for k in list(ps)+changed},buffers=changed,
                opt=opt.state_dict(),amp=scaler.state_dict(),rng=capture_rng_state(),step=step,
                scheduler=dict(successful=updates,attempts=step//48),updates=updates,sampler=signature,
                config=cfg.pretty_text,whitelist=list(ps),digest=digest(state.items()))
            torch.save(ck,path.with_suffix('.tmp'))
            os.replace(path.with_suffix('.tmp'),path)
            del ck
            assert shutil.disk_usage('.').free>8*2**30
    ck=torch.load(path,weights_only=False,map_location='cpu')
    fresh=build(cfg,arm)
    restore(fresh,ck)
    changed=[k for k,p in ps.items() if digest([(k,p)])!=initial[k]]
    assert {group(k) for k in changed}==({0,1} if not v else {0,1,2})
    result=dict(record,calls=calls,changed=changed,buffers=ck['buffers'],sampler=signature,
        digest=ck['digest'],restored=True,bytes=path.stat().st_size,sha256=sha256(path),
        gradients=gradients,projection=v.audit if v else [],groups=spec['groups'],frozen=spec['frozen'])
    save(root/'checked.json',result)
    if smoke: assert len(gradients)==2 and resets>1
    save(root/'complete.json',result)


if __name__=='__main__':
    train(sys.argv[1])
