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

from reproduction.full_eval import dataset,guard,update_hash,VARIABLE
from reproduction.checkpoints import sha256
from reproduction.omsia import W,D,Probe,Timeline,ARMS,EXTRA,tensors,frozen,inputs,indices as map_rows
from reproduction.ome import QueueReader

FORMAL=['A0','R0','R1']+[k+'_'+i for i in '01' for k in ARMS]
AUDIT=D/'shared_forward_audit.json'


def probe(k,i):
    path=W/(('extra' if k in EXTRA else 'seed')+i)
    rec=read(path/'complete.json')
    entry=rec['checkpoints'][k]
    assert rec['updates'][k]==420 and sha256(entry['path'])==entry['sha256']
    ck=torch.load(entry['path'],map_location='cpu',weights_only=False)
    assert (ck['micro'],ck['arm'],ck['seed'])==(20160,k,int(i))
    model=Probe()
    model.load_state_dict(ck['adapter'],strict=True)
    return model.eval().cuda().requires_grad_(False)


def increment(y,a):
    r=y-a[:,None,None,:2]
    return torch.cat([r[:,:,:1],r[:,:,1:]-r[:,:,:-1]],2)


def blocks():
    for entry in read(AUDIT)['chunks']:
        assert sha256(entry['path'])==entry['sha256']
        with open(entry['path'],'rb') as fd: yield pickle.load(fd)


def source():
    for block in blocks():
        for t,b,src,feat in block: yield t,b,None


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
        for k in ARMS: models[k+'_'+str(i)]=probe(k,str(i))
    timeline=Timeline()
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
    outputs={k:[] for k in FORMAL}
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
    counts=Counter()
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
        j=indices[token]
        src=timeline.step(ds,j,original,boundary.events[-1]['frame_index']==i)
        x=tensors(src,'cuda')
        feat=frozen(det,motion,capture.query,idx)
        keep=np.flatnonzero(original['scores_3d'].numpy()>=.2)
        src['keep']=keep
        src['queue_length']=history.valid[0,idx].sum(-1).cpu().numpy()
        outputs['A0'].append(original['trajs_3d'].numpy()[keep])
        counts['decoded']+=len(idx)
        counts['kept']+=len(keep)
        counts['matches']+=int((src['rows']>=0).sum())
        for name in FORMAL[1:]:
            if name[0]=='R':
                inc=models[name](det,motion,capture.query)['inc']
            else:
                arm=name.split('_')[0]
                y=models[name](feat,*inputs(x,arm))
                inc=motion['prediction'][-1].float().clone()
                inc[0,idx]=increment(y,feat[0])
            modified=dict(motion,prediction=[*motion['prediction'][:-1],inc])
            result=mp.motion_decoder.decode(det['classification'],det['prediction'],det.get('instance_id'),
                        det.get('quality'),modified)[0]
            assert torch.equal(result['trajs_score'],original['trajs_score'])
            expected=inc[0,idx].cumsum(-2)+feat[0][:,None,None,:2]
            assert torch.equal(result['trajs_3d'],expected.cpu()) and torch.isfinite(expected).all()
            item=dict(original,**result)
            update_hash(signatures[name],item)
            outputs[name].append(result['trajs_3d'].numpy()[keep])
        assert [v._version for v in protected]==versions and capture.count==history.count==i+1
        # Each cached tensor contains only score-eligible rows. All 300 rows ran above.
        rows.append((token,original,src,tuple(x[keep].cpu().numpy() for x in feat)))
        if len(rows)==100 or i+1==len(ds):
            p=folder/f'{i+1:04d}.pkl'
            with p.open('xb') as out: pickle.dump(rows,out,protocol=4)
            chunks.append(dict(path=str(p),sha256=f.sha(p),bytes=p.stat().st_size))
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
    records={}
    for k,v in outputs.items():
        p=W/(k+'.npy')
        np.save(p,np.concatenate(v))
        records[k]=dict(path=str(p),bytes=p.stat().st_size,sha256=f.sha(p))
    save(AUDIT,dict(frames=len(ds),calls=calls,scenes=len(boundary.events),before=before,after=after,
        inference_order=h.order_hash(boundary.tokens),shared_fields_sha256=hashes,outputs=records,
        counts=counts,chunks=chunks,elapsed_s=seconds,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=='__main__': infer()
