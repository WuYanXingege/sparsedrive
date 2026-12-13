"""One clean inference per fixed endpoint. Scoring and cohort extraction reuse stored predictions."""
import pickle
from reproduction.vcm_train import *
from reproduction.gdc_geometry import read,REF
import runpy
verify_split=runpy.run_path("scripts/eval_nuscenes_keyframe_subset.py")["verify_split"]
from reproduction.eb_pnp_mechanisms import match
from reproduction.ome_stats import errors


def dataset(split,root):
    base=read(REF[split]/'subset_provenance.json')
    cfg=Config.fromfile(CFG)
    cfg.data.test.pop('samples_per_gpu',None)
    raw=Path(Config.fromfile(str(REF[split]/'resolved_config.py')).data.test.data_root)
    infos=raw.parent/'infos/nuscenes_infos_val.pkl'
    cfg.data.test.work_dir=str(root)
    for part in (cfg.data.test,cfg.data.test.eval_config):
        part.data_root=str(raw)+'/'
        part.ann_file=str(infos)
    selection=read(base['manifest'])
    if split=='S1': selection=selection['S1']
    _,n,_,h=verify_split(raw,infos,selection.get('validation',selection))
    ds=build_dataset(cfg.data.test)
    assert len(ds)==n==dict(S1=765,H1=761)[split] and h==base['infos_sha256']
    assert [r['token'] for r in ds.data_infos]==read(REF[split]/'actual_sample_order.json')['tokens']
    return cfg,ds


@torch.no_grad()
def infer(name,split,root,cfg,ds):
    if (root/'inference.json').exists(): return
    assert not (root/'pred.pkl').exists()
    path=ROOT/name[:2]/'state.pth'
    assert sha256(path)==read(path.parent/'complete.json')['sha256']
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['step']==20160 and ck['name']==name[:2]
    model=build(cfg,name[0])
    restore(model,ck)
    model.eval().requires_grad_(False)
    v=getattr(model,'vcm',None)
    if v:
        v.local=name[0]=='J' and len(name)==2
        if len(name)>2:
            assert name[2:]=='cf' and split=='H1'
            v.variant='I'
    reset=SceneReset(model,ds)
    def capture(_,args,out):
        cache['ids']=out['instance_id'][0].cpu().numpy()
    cache={}
    model.head.det_head.register_forward_hook(capture)
    loader=build_dataloader(ds,1,4,dist=False,shuffle=False)
    predictions=[]
    records=[]
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for i,batch in enumerate(loader):
        token,scene=reset.identify(batch)
        if v and scene!=reset.previous_scene: v.history.clear()
        reset.prepare(batch)
        assert ds.data_infos[i]['token']==token
        row=model(**scatter(batch,[0])[0])[0]
        predictions.append(row)
        if v:
            ids=v.ids.cpu().numpy()
            stats={k:t.detach().cpu().numpy() for k,t in v.stats.items()}
            records.append((cache.pop('ids')[ids],v.active.cpu().numpy(),stats))
        if i%100==0: print(name,split,i,flush=True)
    seconds=time.monotonic()-start
    with (root/'pred.pkl').open('xb') as f: pickle.dump((predictions,records),f,protocol=4)
    reset.save(root/'scene.json')
    assert not v or v.writes==len(ds)
    assert digest(model.state_dict().items())==ck['digest']
    save(root/'inference.json',dict(name=name,split=split,frames=len(ds),seconds=seconds,
         peak=torch.cuda.max_memory_allocated()/2**20,sha256=sha256(root/'pred.pkl'),state=ck['digest']))


def cohort(ds,rows,records,root):
    raw=Path(ds.data_root)/'v1.0-trainval'
    logs={a['token']:a['log_token'] for a in read(raw/'scene.json')}
    inst={a['token']:j for j,a in enumerate(read(raw/'instance.json'))}
    vis={(a['sample_token'],inst[a['instance_token']]):int(a['visibility_token']) for a in read(raw/'sample_annotation.json')}
    gt={}
    values=[]
    for i,r in enumerate(rows):
        info=ds.data_infos[i]
        ann=ds.get_ann_info(i)
        token=info['token']
        d=r['img_bbox']
        selected={}
        if records:
            ids,ok,stats=records[i]
            selected=dict(zip(ids,ok))
            if stats:
                values.append({k:x[ok] for k,x in stats.items()})
        pairs={g:q for q,g,_ in match(d['boxes_3d'].numpy()[:,:2],d['labels_3d'].numpy(),d['scores_3d'].numpy(),ann)}
        for g,c in enumerate(ann['gt_labels_3d']):
            if c<0: continue
            cls=ds.CLASSES[c]
            box=ann['gt_bboxes_3d'][g]
            groups=['class_'+cls]
            if box[3]*box[4]<2: groups.append('small')
            complete=ann['gt_agent_fut_masks'][g].all()
            traj=ann['gt_agent_fut_trajs'][g].astype(float)
            if complete and cls in ('car','pedestrian'):
                groups.extend([cls,cls+('_low' if vis[token,int(ann['instance_inds'][g])]<=2 else '_high')])
                if cls=='car':
                    a,b=traj[:2].sum(0),traj[-2:].sum(0)
                    u,w=np.linalg.norm(a),np.linalg.norm(b)
                    if min(u,w)>=1 and a@b<=u*w*np.cos(np.pi/6): groups.append('turn')
                    if abs(u-w)>=2: groups.append('speed')
            item=dict(groups=groups,log=logs[info['scene_token']],scene=info['scene_token'],matched=g in pairs)
            if g in pairs:
                q=pairs[g]
                identity=int(d['instance_ids'][q])
                item.update(selected=identity in selected,evidence=bool(selected.get(identity,False)))
                if cls in groups:
                    truth=traj.cumsum(0)+box[:2]
                    item['err']=errors(d['trajs_3d'][q:q+1].numpy(),truth[None])[0].tolist()
            gt[token+':'+str(g)]=item
    with (root/'gt.pkl').open('wb') as f: pickle.dump(gt,f)
    if values:
        stats={k:np.concatenate([z[k] for z in values]) for k in values[0]}
        stats['class_change']=stats['coarse']!=stats['final']
        assert stats['error'].max()<=1e-4
        save(root/'mechanism.json',dict(active=len(stats['mi']),selected=128*len(ds),
             max_residual=float(stats['error'].max()),mean={k:float(v.mean()) for k,v in stats.items()}))


def main(name,split,stage):
    root=ROOT/(name+'_'+split)
    root.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    set_random_seed(0,deterministic=True)
    cfg,ds=dataset(split,root)
    if stage=='infer': return infer(name,split,root,cfg,ds)
    if (root/'metrics.json').exists(): return
    assert sha256(root/'pred.pkl')==read(root/'inference.json')['sha256']
    with (root/'pred.pkl').open('rb') as f: rows,records=pickle.load(f)
    for row in rows:
        row['img_bbox']={k:(z.cpu() if torch.is_tensor(z) else z) for k,z in row['img_bbox'].items()}
    cohort(ds,rows,records,root)
    assert all(cfg.eval_mode[k] for k in ('with_det','with_map','with_tracking','with_motion','with_planning'))
    start=time.monotonic()
    metrics=ds.evaluate(rows,eval_mode=cfg.eval_mode,dump_raw_results=False)
    save(root/'metrics.json',dict(seconds=time.monotonic()-start,
         metrics={k:float(z) if np.isfinite(z) else None for k,z in metrics.items()}))


if __name__=='__main__':
    main(*sys.argv[1:])
