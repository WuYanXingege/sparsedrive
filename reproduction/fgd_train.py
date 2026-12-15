"""Shared frozen T2 and independent Motion State Probes."""
from reproduction.upm_train import (argparse,copy,Counter,json,shutil,time,cv2,np,torch,Config,
    scatter,wrap_fp16_model,set_random_seed,build_dataset,build_detector,build_dataloader,
    capture_rng_state,restore_rng_state,load_strict_model,sha256,SceneReset,Capture,digest,
    A0,read,write_json,CONFIG,BASE,rate,count_calls,check_coords)
from reproduction.fgd import W,D,ARMS,Review,History,raw,select,sample,private,targets,objective


def run(seed,smoke=False):
    arms=ARMS
    stream=History()
    sensitivity={}
    cv2.setNumThreads(1)
    set_random_seed(seed,deterministic=True)
    root=W/('smoke' if smoke else 'seed'+str(seed))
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
    capture=Capture(native)
    calls=Counter()
    for key,bank in (('det',head.det_head.instance_bank),('map',head.map_head.instance_bank)):
        for op in ('get','cache'):
            count_calls(bank,op,calls,key+'_'+op)
    for op in ('get','cache_motion','cache_planning'):
        count_calls(head.motion_plan_head.instance_queue,op,calls,op)
    first=Review().cuda().train()
    adapters={k:copy.deepcopy(first) for k in arms}
    active={k:{} for k in adapters}
    initial={k:digest(m.state_dict().items()) for k,m in adapters.items()}
    assert len(set(initial.values()))==1
    nparams=sum(p.numel() for p in first.parameters())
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
    sums={k:torch.zeros((),device='cuda') for k in adapters}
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
            info=ds.data_infos[i]
            r=raw(det,motion)
            ix=select(r)
            pts,hist=stream.read(r,ix,info,bool(reason))
            x=sample(fmap,data,r,ix,pts)
            stream.cache(r,info)
            if smoke:
                assert len(r['p'])==900 and r['y'].shape==(900,6,12,2)
                assert not any(v.requires_grad for t in x.values() for v in t)
                if reason: assert not hist['lag'].any()
                if step==start_step:
                    b=head.det_head.post_process(det)[0]
                    zero=private(det,r,ix,torch.zeros(64,3,device='cuda'))
                    def decode(d):
                        item=head.det_head.post_process(d)[0]
                        item.update(head.motion_plan_head.motion_decoder.decode(d['classification'],d['prediction'],
                            d['instance_id'],d['quality'],motion)[0])
                        return item
                    orig=decode(det)
                    z=decode(zero)
                    assert all(torch.equal(v,z[k]) for k,v in orig.items())
                    ids,order=r['ids'].sort()
                    q=order[torch.searchsorted(ids,orig['instance_ids'].cuda())]
                    assert torch.equal(r['y'][q].cpu(),orig['trajs_3d'])
                    assert torch.equal(r['s'][q].cpu(),orig['scores_3d'])
                    print('aligned',r['a'].shape,r['y'].shape,len(q),fmap[1][0])
        step+=1
        labels=targets(r,ix,ds.get_ann_info(i))
        j=labels[1]
        weak=(r['s'][ix]<.2)&labels[0].bool()&x['I'][2].any(1)
        trace.write(json.dumps([step,token,group,reason,aug,len(j),int(weak.sum()),int((hist['lag']>0).sum())],separators=(',',':'))+'\n')
        for k,adapter in adapters.items():
            with torch.autocast('cuda',dtype=torch.float16):
                y=adapter(x[k])
            losses=objective(r,ix,y,labels)
            value=losses[0]+losses[1]+.5*losses[2]
            if smoke:
                assert torch.isfinite(y).all()
                if step==1: assert not y.any()
                if k=='F' and not sensitivity and weak.any() and hist['lag'].any():
                    grad=[torch.autograd.grad(v,y,retain_graph=True)[0] for v in losses]
                    vals=[float(g[weak].norm()) for g in grad]
                    if min(vals)>0:
                        sensitivity=dict(weak_positive_gradients=vals,step=step,
                           history=int((hist['lag']>0).sum()),valid_points=int(x[k][2].sum()))
                        print('gradient_paths',sensitivity)
            sums[k]+=value.detach()
            scales[k].scale(value/48).backward()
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
                for prefix in (['head'] if step==48 else ['head','image']):
                    assert any(v>0 for n,v in gradients[k].items() if n.startswith(prefix)),(k,prefix,gradients[k])
            scale=scales[k].get_scale()
            scales[k].step(opt)
            scales[k].update()
            success=scales[k].get_scale()>=scale
            updates[k]+=int(success)
            opt.zero_grad(set_to_none=True)
            row=dict(arm=k,step=step,success=success,updates=updates[k],lr=lr,scale=scales[k].get_scale(),
                     loss=(sums[k]/48).tolist(),grad_norm=float(norm) if success else None)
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
                clone=copy.deepcopy(first).cpu()
                clone.load_state_dict(verify['adapter'],strict=True)
                assert digest(clone.state_dict().items())==digest(m.state_dict().items())
                assert all(torch.isfinite(t).all() for t in clone.state_dict().values())
                tmp.replace(dest)
                entries[k]=dict(path=str(dest),sha256=sha256(dest),bytes=dest.stat().st_size)
            temp=root/'latest.tmp'
            write_json(temp,entries)
            temp.replace(root/'latest.json')
        if smoke and step==48:
            assert sensitivity and before==(digest(native.named_parameters()),digest(native.named_buffers()))
            return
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
        reset_events=counters,cache_calls=calls,forwards=capture.count,gradients=gradients,active=active,sensitivity=sensitivity,
        seconds=time.monotonic()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,checkpoints=entries,session_start_step=start_step,
        sampler_skip=skipped,augmentation=dict(ds.data_aug_conf))
    if smoke:
        assert sensitivity and start_step==48
        result.update(real_augmented_coordinates_checked=step,restored_at=start_step)
        write_json(D/'engineering_report.json',result)
    write_json(root/'complete.json',result)
    print('Complete',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--seed',type=int,choices=[0,1],default=0)

    args=parser.parse_args()
    run(args.seed,args.smoke)
