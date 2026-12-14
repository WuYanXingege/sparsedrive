"""UPM. T2 frozen stream and reset logic inherited from gdc_train."""
import argparse
import copy
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import time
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
from reproduction.pnp_state_scene import SceneReset
from reproduction.gdc import GDC,Capture,losses,digest
from reproduction.gdc_geometry import A0,WORK,DOC,read,write_json

CONFIG='projects/configs/pnp_expanded_training/train.py'
BASE='ckpt/sparsedrive_stage2.pth'


def rate(u):
    return .0003*(.001+.999*(1+math.cos(math.pi*u/420))/2)*min(1,1/3+2*u/108)


def count_calls(obj,key,counters,label):
    method=getattr(obj,key)
    def call(*args,**kwargs):
        counters[label]+=1
        return method(*args,**kwargs)
    setattr(obj,key,call)


def check_coords(ds,i,batch):
    gt=ds.get_ann_info(i)
    ids=list(gt['instance_inds'])
    rows=[ids.index(k) for k in batch['img_metas'][0]['instance_id']]
    for key in ('gt_bboxes_3d','gt_agent_fut_trajs','gt_agent_fut_masks'):
        a=batch[key][0].cpu().numpy()
        b=gt[key][rows]
        if key=='gt_bboxes_3d':
            a,b=a[:,:2],b[:,:2]
        np.testing.assert_allclose(a,b,atol=1e-5)


from reproduction.ome import QueueReader
from reproduction.upm import UPM,objectives
WORK=Path('/home/ee615/upm_pnp_v1')
DOC=Path('docs/research/upm_pnp_v1')

def run(seed,smoke=False,pilot=False):
    cv2.setNumThreads(1)
    set_random_seed(seed,deterministic=True)
    root=WORK/'pilot' if pilot else WORK/('smoke' if smoke else f'seed{seed}')
    root.mkdir(exist_ok=True)
    if (root/'complete.json').exists():
        return
    cfg=Config.fromfile(CONFIG)
    assert sha256(cfg.data.train.ann_file)=='c869c82ac45a1d18d9be0fccba97ea4250b758be38c4a684e167b37e90a4bf1f'
    # Retain image augmentation, sequence sampler, box filtering, GT and projections.
    pipeline=cfg.data.train.pipeline
    pipeline[:]=[x for x in pipeline if x.type not in ('LoadPointsFromFile','MultiScaleDepthMapGenerator','VectorizeMap')]
    collect=pipeline[-1]
    collect['keys']=[k for k in collect['keys'] if k not in ('gt_depth','gt_map_labels','gt_map_pts','gt_ego_fut_trajs','gt_ego_fut_masks','gt_ego_fut_cmd')]
    collect.meta_keys=list(collect.meta_keys)+['aug_config']
    ds=build_dataset(cfg.data.train)
    assert len(ds)==4034 and list(ds.data_aug_conf['rot3d_range'])==[0,0]
    loader=build_dataloader(ds,1,6,dist=False,seed=seed,runner_type='IterBasedRunner')
    native=build_detector(cfg.model)
    wrap_fp16_model(native)
    load_strict_model(native,BASE,A0)
    native.cuda().eval().requires_grad_(False)
    assert not any(m.training for m in native.modules())
    before=digest(native.named_parameters()),digest(native.named_buffers())
    reset=SceneReset(native,ds)
    index={x['token']:i for i,x in enumerate(ds.data_infos)}
    head=native.head
    matcher=copy.deepcopy(head.det_head.sampler)
    capture=Capture(native)
    calls=Counter()
    for key,bank in (('det',head.det_head.instance_bank),('map',head.map_head.instance_bank)):
        for op in ('get','cache'):
            count_calls(bank,op,calls,key+'_'+op)
    for op in ('get','cache_motion','cache_planning'):
        count_calls(head.motion_plan_head.instance_queue,op,calls,op)
    reader=QueueReader(head.motion_plan_head.instance_queue)
    residuals=[]
    if pilot:
        total=960
        step=0
        prev=None
        counters=Counter()
        start_step=0
    else:
        adapters={'D':UPM().cuda().train()}
        for k in 'FU': adapters[k]=copy.deepcopy(adapters['D'])
        active={k:{} for k in adapters}
        objectives_grad={}
        initial={k:digest(m.state_dict().items()) for k,m in adapters.items()}
        assert len(set(initial.values()))==1
        nparams=sum(p.numel() for p in adapters['D'].parameters())
        opts={k:torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.001) for k,m in adapters.items()}
        scales={k:torch.amp.GradScaler('cuda',init_scale=1536) for k in adapters}
        total=96 if smoke else 20160
        updates=dict.fromkeys(adapters,0)
        step=skipped=0
        session=time.time_ns()
        if (root/'latest.json').exists():
            receipt=read(root/'latest.json')
            for k,entry in receipt.items():
                assert sha256(entry['path'])==entry['sha256']
                ck=torch.load(entry['path'],map_location='cpu',weights_only=False)
                assert ck['a0']==A0 and ck['seed']==seed and ck['arm']==k
                adapters[k].load_state_dict(ck['adapter'],strict=True)
                opts[k].load_state_dict(ck['optimizer'])
                scales[k].load_state_dict(ck['scaler'])
                updates[k]=ck['scheduler']['successful']
                step=ck['micro']
            restore_rng_state(ck['rng'])
            skipped=ck['sampler_skip']
            skipped+=loader.batch_sampler.seek_to_next_group(step+skipped)
            print('Resume fresh group',step,skipped,flush=True)
        start_step=step
        started=time.monotonic()
        counters=Counter()
        sums={k:torch.zeros(3,device='cuda') for k in adapters}
        gradients={}
        prev=None
        trace=(root/f'trace-{session}.jsonl').open('w')
        metrics=(root/f'loss-{session}.jsonl').open('w')
        torch.cuda.reset_peak_memory_stats()
    for batch in loader:
        token,scene=reset.identify(batch)
        i=index[token]
        group=int(ds.flag[i])
        stamp=ds.data_infos[i]['timestamp']
        reason=None
        if prev is None:
            reason='start' if not step else 'resume'
        elif scene!=prev[0]:
            reason='scene'
        elif group!=prev[1]:
            reason='group'
        elif i!=prev[2]+1 or not 0<stamp-prev[3]<=2000000:
            reason='jump'
        if reason:
            reset.previous_scene=None
            counters[reason]+=1
        reset.prepare(batch)
        prev=(scene,group,i,stamp)
        data=scatter(batch,[0])[0]
        meta=data['img_metas'][0]
        aug=meta['aug_config']
        assert aug['rotate_3d']==0
        if smoke:
            check_coords(ds,i,data)
        inputs={k:data[k] for k in ('timestamp','projection_mat','image_wh','ego_status')}
        inputs['img_metas']=[{k:meta[k] for k in ('T_global','T_global_inv','timestamp','scene_token','token')}]
        with torch.no_grad():
            fmap=native.extract_feat(data['img'])
            det,_,motion,plan=head(fmap,inputs)
            anchor=det['prediction'][-1]
            matcher.sample(det['classification'][-1].float(),anchor[...,:len(head.det_head.reg_weights)].float(),
                           data['gt_labels_3d'],data['gt_bboxes_3d'])
            q,g=matcher.indices[0]
        step+=1
        if q is None:
            q=g=torch.empty(0,dtype=torch.long,device='cuda')
        q,g=q.long(),g.long()
        info=ds.data_infos[i]
        ids=list(info['instance_inds'])
        valid=np.isfinite(info['gt_velocity'][[ids.index(k) for k in meta['instance_id']]]).all(-1)
        data['valid_velocity']=torch.as_tensor(valid,device='cuda')[g]
        if pilot:
            a=anchor[0,q].float()
            gt=data['gt_bboxes_3d'][0][g].float()
            x=gt[:,[0,1,7,8]]-a[:,[0,1,8,9]]
            yaw=torch.atan2(a[:,6],a[:,7])
            c,s=yaw.cos(),yaw.sin()
            rot=torch.stack([c,-s,s,c],-1).view(-1,2,2)
            y=(x.reshape(-1,2,2)@rot).flatten(1)
            label=det['classification'][-1][0,q].argmax(-1)
            residuals.append(torch.cat([y,label[:,None],data['valid_velocity'][:,None]],1).cpu().numpy())
            if step%48==0: print(step,flush=True)
            if step==total:
                arr=np.concatenate(residuals).astype(float)
                arr=arr[arr[:,5]>0]
                scale=arr[:,:4].std(0)
                cov=[]
                for j in range(10):
                    z=arr[arr[:,4]==j,:4]
                    if len(z)<50: z=arr[:,:4]
                    cov.append(np.cov((z/scale).T)+np.eye(4)*.0001)
                write_json(DOC/'prior.json',dict(n=len(arr),counts=np.bincount(arr[:,4].astype(int)).tolist(),scale=scale.tolist(),cov=np.array(cov).tolist()))
                return
            continue
        trace.write(json.dumps([step,token,group,reason,aug,len(q) if q is not None else 0],separators=(',',':'))+'\n')
        for k,adapter in adapters.items():
            if len(q):
                out=adapter(det,motion,capture.query,reader,q,k)
                values=objectives(out,g,data,adapter.scale)
                if smoke and k not in objectives_grad and data['gt_agent_fut_masks'][0][g].any():
                    delta=out['delta']
                    torch.testing.assert_close(delta.mean(1),torch.zeros_like(out['mu']),atol=2e-6,rtol=0.)
                    if k=='U':
                        torch.testing.assert_close(delta.mT@delta/8,out['cov'],atol=2e-6,rtol=2e-5)
                    if k=='D':
                        torch.testing.assert_close(out['y'],out['proto'],atol=2e-5,rtol=2e-6)
                    for v in ('mass','prob'):
                        torch.testing.assert_close(out[v].flatten(1).sum(-1),torch.ones(len(q),device='cuda'))
                    r=out['rot']
                    torch.testing.assert_close(r@r.mT,torch.eye(2,device='cuda').expand_as(r))
                    assert torch.linalg.eigvalsh(out['cov']).min()>0
                    params=list(adapter.parameters())
                    objectives_grad[k]=[]
                    for v in values:
                        grad=torch.autograd.grad(v,params,retain_graph=True,allow_unused=True)
                        objectives_grad[k].append([float(v),float(sum(x.float().square().sum() for x in grad if x is not None).sqrt())])
                    print('initial',k,objectives_grad[k],flush=True)
                    # No label argument participates in posterior or transport.
                    torch.testing.assert_close(adapter(det,motion,capture.query,reader,q,k)['y'],out['y'])
            else:
                values=(sum(p.sum() for p in adapter.parameters())*0).expand(3)
            sums[k]+=values.detach()
            loss=values[0]+.025*values[1]+.1*values[2]
            scales[k].scale(loss/48).backward()
            if step%48:
                continue
            opt=opts[k]
            lr=rate(updates[k])
            opt.param_groups[0]['lr']=lr
            scales[k].unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),25)
            if not torch.isfinite(sums[k]).all():
                raise ValueError('Nonfinite loss')
            if not torch.isfinite(norm): raise FloatingPointError((step,k,norm))
            if step in (48,96,2400,20160) or k not in gradients:
                active[k][step]={n:int(torch.count_nonzero(x.grad)) if x.grad is not None else 0 for n,x in adapter.named_parameters()}
                gradients[k]={n:float(x.grad.norm()) if x.grad is not None else 0 for n,x in adapter.named_parameters()}
                print("gradient",step,k,sum(x.numel() for n,x in adapter.named_parameters() if gradients[k][n]>1e-7),flush=True)
                for prefix in ['base.origin','base.motion','encoder','mean','factor']+(['gain','response','shift','mode'] if k!='D' else []):
                    assert any(v>0 for n,v in gradients[k].items() if n.startswith(prefix)),(k,prefix,gradients[k])
            scale=scales[k].get_scale()
            scales[k].step(opt)
            scales[k].update()
            success=scales[k].get_scale()>=scale
            updates[k]+=int(success)
            opt.zero_grad(set_to_none=True)
            row=dict(arm=k,step=step,success=success,updates=updates[k],lr=lr,scale=scales[k].get_scale(),
                     trajectory_state_energy=(sums[k]/48).tolist(),grad_norm=float(norm) if success else None)
            metrics.write(json.dumps(row,allow_nan=False)+'\n')
            sums[k].zero_()
        if step%48==0:
            metrics.flush()
            trace.flush()
            print(step,updates,round((step-start_step)/(time.monotonic()-started),3),'fps',flush=True)
            if shutil.disk_usage('.').free<8*2**30+32*2**20:
                raise RuntimeError('Insufficient disk headroom')
        if step%2400==0 or step==total or (smoke and step==48):
            entries={}
            for k,m in adapters.items():
                dest=root/f'{k}-{step}.pth'
                tmp=dest.with_suffix('.tmp')
                torch.save(dict(adapter=m.state_dict(),optimizer=opts[k].state_dict(),scaler=scales[k].state_dict(),
                    rng=capture_rng_state(),micro=step,sampler_skip=skipped,seed=seed,a0=A0,arm=k,
                    scheduler=dict(successful=updates[k],warmup=36,total=420,min_ratio=.001)),tmp)
                verify=torch.load(tmp,map_location='cpu',weights_only=False)
                clone=UPM()
                clone.load_state_dict(verify['adapter'],strict=True)
                assert digest(clone.state_dict().items())==digest(m.state_dict().items())
                assert all(torch.isfinite(t).all() for t in clone.state_dict().values())
                tmp.replace(dest)
                entries[k]=dict(path=str(dest),sha256=sha256(dest),bytes=dest.stat().st_size)
            temp=root/'latest.tmp'
            write_json(temp,entries)
            temp.replace(root/'latest.json')
        if smoke and step==48: return
        if step==total:
            break
    trace.close()
    metrics.close()
    assert capture.count==step-start_step and len(calls)==7 and set(calls.values())=={capture.count}
    assert all(p.grad is None and not p.requires_grad for p in native.parameters())
    after=digest(native.named_parameters()),digest(native.named_buffers())
    assert before==after
    result=dict(seed=seed,smoke=smoke,microsteps=step,attempts=step//48,updates=updates,adapter_parameters=nparams,
        initial=initial,base_parameters_buffers_before=before,base_parameters_buffers_after=after,
        reset_events=counters,cache_calls=calls,forwards=capture.count,gradients=gradients,active=active,initial_objectives=objectives_grad,
        seconds=time.monotonic()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,checkpoints=entries,session_start_step=start_step,
        sampler_skip=skipped,augmentation=dict(ds.data_aug_conf))
    if smoke:
        result.update(real_augmented_coordinates_checked=step,restored_at=start_step)
        write_json(DOC/'engineering_report.json',result)
    write_json(root/'complete.json',result)
    print('Complete',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--seed',type=int,choices=[0,1],default=0)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    run(args.seed,args.smoke,args.pilot)
