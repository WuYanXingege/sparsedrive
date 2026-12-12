"""One frozen packed CUDA stream per seed, independent paired C/O optimizers."""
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
from reproduction.gdc import Capture,digest
from reproduction.gdc_train import count_calls,rate
from reproduction.ome import (OME, QueueReader, frozen_r, absolute_loss, evidence,
    increment, A0, WORK, DOC, read, write_json)

CONFIG='projects/configs/pnp_expanded_training/train.py'
BASE='ckpt/sparsedrive_stage2.pth'


def run(seed,smoke):
    cv2.setNumThreads(1)
    set_random_seed(seed,deterministic=True)
    root=WORK/('smoke' if smoke else f'seed{seed}')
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
    baseline,asset=frozen_r(seed)
    reader=QueueReader(head.motion_plan_head.instance_queue)
    r_before=digest(baseline.state_dict().items())
    calls=Counter()
    slot_counts=torch.zeros(4,device='cuda',dtype=torch.long)
    dt_samples=[]
    times=[]
    for key,bank in (('det',head.det_head.instance_bank),('map',head.map_head.instance_bank)):
        for op in ('get','cache'):
            count_calls(bank,op,calls,key+'_'+op)
    for op in ('get','cache_motion','cache_planning'):
        count_calls(head.motion_plan_head.instance_queue,op,calls,op)
    adapters={'C':OME().cuda().train()}
    adapters['O']=copy.deepcopy(adapters['C'])
    initial={k:digest(m.state_dict().items()) for k,m in adapters.items()}
    assert initial['C']==initial['O']
    nparams=sum(p.numel() for p in adapters['C'].parameters())
    opts={k:torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.001) for k,m in adapters.items()}
    scales={k:torch.amp.GradScaler('cuda',init_scale=1536) for k in adapters}
    total=96 if smoke else 20160
    updates=dict(C=0,O=0)
    step=skipped=0
    session=time.time_ns()
    if (root/'latest.json').exists():
        receipt=read(root/'latest.json')
        for k,entry in receipt.items():
            assert sha256(entry['path'])==entry['sha256']
            ck=torch.load(entry['path'],map_location='cpu',weights_only=False)
            assert ck['a0']==A0 and ck['frozen_r']==asset and ck['seed']==seed and ck['arm']==k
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
    sums={k:torch.zeros(1,device='cuda') for k in adapters}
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
        inputs={k:data[k] for k in ('timestamp','projection_mat','image_wh','ego_status')}
        inputs['img_metas']=[{k:meta[k] for k in ('T_global','T_global_inv','timestamp','scene_token','token')}]
        with torch.no_grad():
            fmap=native.extract_feat(data['img'])
            det,_,motion,plan=head(fmap,inputs)
            anchor=det['prediction'][-1]
            matcher.sample(det['classification'][-1].float(),anchor[...,:len(head.det_head.reg_weights)].float(),
                           data['gt_labels_3d'],data['gt_bboxes_3d'])
            q,g=matcher.indices[0]
            reg=baseline(det,motion,capture.query)['inc']
            D=reg.cumsum(-2)
            if reason:
                times.clear()
            times.append((stamp/1e6,scene,token))
            times=times[-4:]
            assert [t[:3] for t in reader.frames]==times
            slot_counts+=torch.nn.functional.one_hot(reader.valid.sum(-1),4).sum((0,1))
            if smoke:
                assert torch.equal(reader.current,anchor)
                if reason:
                    assert not reader.valid.any()
                assert torch.isfinite(reader.xy).all()
                for j,(past,_,_) in enumerate(times[:-1]):
                    idx=4-len(times)+j
                    vals=reader.dt[...,idx][reader.valid[...,idx]]
                    if len(vals):
                        dt_samples.append([step+1,idx,float(vals[0]),len(vals)])
                        assert torch.allclose(vals,torch.full_like(vals,stamp/1e6-past))
                args=reader.inputs(det,capture.query,D,False)
                state,_=evidence(*args[:6])
                assert state.abs().max()<1e-4
        step+=1
        trace.write(json.dumps([step,token,group,reason,aug,len(q) if q is not None else 0],separators=(',',':'))+'\n')
        for k,adapter in adapters.items():
            args=reader.inputs(det,capture.query,D,k=='O')
            with torch.autocast('cuda',dtype=torch.float16):
                delta=adapter(*args)
            if smoke:
                assert torch.isfinite(delta).all()
                revised=increment(reg,delta)
                empty=~reader.valid.any(-1)
                assert torch.equal(revised[empty],reg[empty])
                if step<=48:
                    assert not delta.any() and torch.equal(revised,reg)
                torch.testing.assert_close(revised.cumsum(-2),D+delta,atol=4e-5,rtol=2e-6)
            loss=absolute_loss((D+delta)+anchor[:,:,None,None,:2],(q,g),data)
            sums[k]+=loss.detach()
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
            if k not in gradients and torch.isfinite(norm):
                grads=[float(adapter.residual.weight.grad.norm())]
                assert min(grads)>0
                gradients[k]=grads
            scale=scales[k].get_scale()
            scales[k].step(opt)
            scales[k].update()
            success=scales[k].get_scale()>=scale
            updates[k]+=int(success)
            opt.zero_grad(set_to_none=True)
            row=dict(arm=k,step=step,success=success,updates=updates[k],lr=lr,scale=scales[k].get_scale(),
                     loss_abs=float(sums[k]/48),grad_norm=float(norm) if success else None)
            metrics.write(json.dumps(row,allow_nan=False)+'\n')
            sums[k].zero_()
        if step%48==0:
            metrics.flush()
            trace.flush()
            print(step,updates,round((step-start_step)/(time.monotonic()-started),3),'fps',flush=True)
            if shutil.disk_usage('.').free<8*2**30+32*2**20:
                raise RuntimeError('Insufficient disk headroom')
        if step%2400==0 or step==total:
            entries={}
            for k,m in adapters.items():
                dest=root/f'{k}-{step}.pth'
                tmp=dest.with_suffix('.tmp')
                torch.save(dict(adapter=m.state_dict(),optimizer=opts[k].state_dict(),scaler=scales[k].state_dict(),
                    rng=capture_rng_state(),frozen_r=asset,micro=step,sampler_skip=skipped,seed=seed,a0=A0,arm=k,
                    scheduler=dict(successful=updates[k],warmup=36,total=420,min_ratio=.001)),tmp)
                verify=torch.load(tmp,map_location='cpu',weights_only=False)
                clone=OME()
                clone.load_state_dict(verify['adapter'],strict=True)
                assert digest(clone.state_dict().items())==digest(m.state_dict().items())
                assert all(torch.isfinite(t).all() for t in clone.state_dict().values())
                tmp.replace(dest)
                entries[k]=dict(path=str(dest),sha256=sha256(dest),bytes=dest.stat().st_size)
            temp=root/'latest.tmp'
            write_json(temp,entries)
            temp.replace(root/'latest.json')
        if step==total:
            break
    trace.close()
    metrics.close()
    assert capture.count==step-start_step and len(calls)==7 and set(calls.values())=={capture.count}
    assert all(p.grad is None and not p.requires_grad for p in native.parameters())
    after=digest(native.named_parameters()),digest(native.named_buffers())
    assert reader.count==capture.count and reader.resets==sum(counters.values())
    assert before==after and not baseline.training and not native.training
    assert all(p.grad is None and not p.requires_grad for p in baseline.parameters())
    r_after=digest(baseline.state_dict().items())
    assert r_before==r_after and slot_counts[1:].sum()>0
    result=dict(seed=seed,smoke=smoke,microsteps=step,attempts=step//48,updates=updates,adapter_parameters=nparams,
        initial=initial,base_parameters_buffers_before=before,base_parameters_buffers_after=after,
        reset_events=counters,cache_calls=calls,forwards=capture.count,first_output_gradients=gradients,
        frozen_r=asset,r_before=r_before,r_after=r_after,queue_reads=reader.count,
        slot_counts=slot_counts.tolist(),queue_starts=reader.resets,
        seconds=time.monotonic()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,checkpoints=entries,session_start_step=start_step,
        sampler_skip=skipped,augmentation=dict(ds.data_aug_conf))
    if smoke:
        result.update(timestamp_checks=dt_samples,empty_exact_frames=step,zero_identity_checked=48,composition_checked=step)
        write_json(DOC/'engineering_report.json',result)
    write_json(root/'complete.json',result)
    print('Complete',seed,step,updates,nparams,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--seed',type=int,choices=[0,1],default=0)
    args=parser.parse_args()
    run(args.seed,args.smoke)
