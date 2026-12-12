"""One native visual/temporal stream, four scorer inputs and an adapter-only intervention."""
import argparse
from collections import Counter
import hashlib
import pickle
import shutil
import time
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
from reproduction.checkpoints import load_strict_model, sha256
from reproduction.eb_pnp_mechanisms import match
from reproduction.gdc import Capture, digest
from reproduction.gdc_geometry import REF, CLASSES
from reproduction.gdc_train import count_calls
from reproduction.ome import (A0, WORK, OME, frozen_r, QueueReader, evidence,
                              increment, read, write_json)
from reproduction.pnp_state_scene import SceneReset
from reproduction.pnp_diagnosis_manifest import artifact
from scripts.eval_nuscenes_keyframe_subset import verify_split

ARMS = ('A0','R','C','O')
VARIABLE = {'trajs_3d','planning_score','final_planning'}


def load_adapter(seed,arm,asset):
    training = read(WORK/f'seed{seed}/complete.json')
    entry = training['checkpoints'][arm]
    assert sha256(entry['path']) == entry['sha256']
    ck = torch.load(entry['path'], map_location='cpu', weights_only=False)
    assert (ck['a0'],ck['frozen_r'],ck['arm'],ck['seed'],ck['micro']) == (A0,asset,arm,seed,20160)
    adapter = OME()
    adapter.load_state_dict(ck['adapter'],strict=True)
    return adapter.cuda().eval().requires_grad_(False)


def update_hash(h,item):
    # Canonical, device-independent comparison of every field except corrected outputs.
    def add(x):
        if isinstance(x,(list,tuple)):
            h.update(str(len(x)).encode())
            for y in x:
                add(y)
        else:
            arr = x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
            assert not arr.dtype.hasobject
            h.update(str((arr.shape,arr.dtype)).encode())
            h.update(arr.tobytes())
    for k in sorted(set(item)-VARIABLE):
        h.update(k.encode())
        add(item[k])


def collect(rows,ds,i,frames,reader,idx,args,eligible,scene_logs):
    # This is run after decoding, never on the model input side.
    ann = ds.get_ann_info(i)
    info = ds.data_infos[i]
    base = frames['A0']
    valid = ann['gt_agent_fut_masks'].astype(bool).all(1)
    for c in CLASSES:
        eligible[c] += int((valid & (ann['gt_labels_3d']==ds.CLASSES.index(c))).sum())
    labels = base['labels_3d'].numpy()
    state,mode = evidence(*args[:6])
    diagnostics = [x[0,idx].cpu().numpy() for x in (reader.valid,reader.dt,state,mode)]
    for q,g,_ in match(base['boxes_3d'].numpy()[:,:2],labels,base['scores_3d'].numpy(),ann):
        c = ds.CLASSES[int(labels[q])]
        if not valid[g] or c not in CLASSES:
            continue
        scene = info['scene_token']
        gt = ann['gt_agent_fut_trajs'][g].astype(float).cumsum(0)+ann['gt_bboxes_3d'][g,:2]
        record = dict(key=info['token']+':'+str(g),cls=c,scene=scene,log=scene_logs[scene],
                      gt=gt,identity=int(base['instance_ids'][q]),rank=q,
                      mask=diagnostics[0][q],dt=diagnostics[1][q],
                      state=diagnostics[2][q],mode=diagnostics[3][q])
        for k,item in frames.items():
            record[k] = item['trajs_3d'][q].numpy()
        rows.append(record)


@torch.no_grad()
def infer(seed,split):
    root = WORK/f'seed{seed}_{split}'
    scratch = Path(read(root/'scratch.json')['path'])
    assert scratch.is_dir() and not (root/'inference.json').exists()
    base = read(REF[split]/'subset_provenance.json')
    cfg = Config.fromfile(str(REF[split]/'resolved_config.py'))
    cfg.work_dir = cfg.data.test.work_dir = str(scratch)
    cfg.data.test.pop('samples_per_gpu',None)
    cfg.model.pretrained = cfg.model.train_cfg = None
    assert cfg.temporal_boundary_policy == 'scene_reset' and cfg.use_deformable_func
    assert not cfg.get('state_bn_source') and base['checkpoint_sha256']==A0
    cfg.dump(str(root/'resolved_config.py'))
    raw = Path(cfg.data.test.data_root)
    manifest = read(base['manifest'])
    if split=='S1':
        manifest = manifest['S1']
    selection = manifest.get('validation',manifest)
    _,n,_,infos = verify_split(raw,Path(cfg.data.test.ann_file),selection)
    assert n=={'S1':765,'H1':761}[split] and infos==base['infos_sha256']
    order = read(REF[split]/'actual_sample_order.json')
    logs = {s['token']:s['log_token'] for s in read(raw/'v1.0-trainval/scene.json')}
    cv2.setNumThreads(1)
    set_random_seed(0,deterministic=True)
    ds = build_dataset(cfg.data.test)
    assert [r['token'] for r in ds.data_infos]==order['tokens']
    loader = build_dataloader(ds,1,4,dist=False,shuffle=False)
    native = build_detector(cfg.model,test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16') is not None:
        wrap_fp16_model(native)
    load_strict_model(native,'ckpt/sparsedrive_stage2.pth',A0)
    native.cuda().eval().requires_grad_(False)
    baseline,asset = frozen_r(seed)
    adapters = {k:load_adapter(seed,k,asset) for k in 'CO'}
    models = dict(A0=native,R=baseline,**adapters)
    def hashes():
        return {k:[digest(m.named_parameters()),digest(m.named_buffers())] for k,m in models.items()}
    before = hashes()
    captured = {}
    calls = Counter()
    def hook(module,inputs,out):
        calls['native_head']+=1
        captured['out']=out
    native.head.register_forward_hook(hook)
    mp = native.head.motion_plan_head
    assert mp.planning_decoder.use_rescore
    reader = QueueReader(mp.instance_queue)
    capture = Capture(native)
    for key,bank in (('det',native.head.det_head.instance_bank),('map',native.head.map_head.instance_bank)):
        for op in ('get','cache'):
            count_calls(bank,op,calls,key+'_'+op)
    for op in ('get','cache_motion','cache_planning'):
        count_calls(mp.instance_queue,op,calls,op)
    boundary = SceneReset(native,ds)
    predictions = {k:[] for k in ARMS}
    signatures = {k:hashlib.sha256() for k in ARMS}
    rows = []
    eligible = Counter()
    counts = np.zeros(4,dtype=int)
    changes = Counter()
    trace = []
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for i,batch in enumerate(loader):
        boundary.prepare(batch)
        assert boundary.tokens[-1]==order['tokens'][i]
        data = scatter(batch,[0])[0]
        original = native(return_loss=False,rescale=True,**data)[0]['img_bbox']
        original = {k:(v.cpu() if torch.is_tensor(v) else v) for k,v in original.items()}
        det,_,motion,plan = captured.pop('out')
        protected = [det['prediction'][-1],det['classification'][-1],det['instance_id'],
                     motion['classification'][-1],motion['prediction'][-1],
                     plan['classification'][-1],plan['prediction'][-1]]
        versions = [v._version for v in protected]
        reg = baseline(det,motion,capture.query)['inc']
        D = reg.cumsum(-2)
        c = reader.inputs(det,capture.query,D,False)
        o = reader.inputs(det,capture.query,D,True)
        delta_c = adapters['C'](*c)
        delta_o = adapters['O'](*o)
        # Counterfactual replay on detached, in-memory inputs after factual decoding inputs are fixed.
        pseudo = adapters['O'](*c)
        empty = ~reader.valid.any(-1)
        assert all(torch.isfinite(x).all() and not x[empty].any() for x in (delta_c,delta_o,pseudo))
        assert reader.count==capture.count==i+1
        ids = det['instance_id'][0]
        ordered,indices = ids.sort()
        assert (ordered>=0).all() and (ordered[1:]>ordered[:-1]).all()
        idx = indices[torch.searchsorted(ordered,original['instance_ids'].cuda())]
        assert torch.equal(ids[idx].cpu(),original['instance_ids'])
        assert torch.equal(det['prediction'][-1][0,idx,:2].cpu(),original['boxes_3d'][:,:2])
        counts += np.bincount(reader.valid[0,idx].sum(-1).cpu().numpy(),minlength=4)
        trace.append([x[0] for x in reader.frames])
        frames = {'A0':original}
        for arm,d in [('R',None),('C',delta_c),('O',delta_o)]:
            variant = reg if d is None else increment(reg,d)
            modified = dict(motion,prediction=[*motion['prediction'][:-1],variant])
            motion_rows,plan_rows = mp.post_process(det,modified,plan,data)
            decoded = dict(original,**motion_rows[0],**plan_rows[0])
            for k in (*motion_rows[0],*plan_rows[0]):
                if k not in VARIABLE:
                    assert torch.equal(decoded[k],original[k]),k
            expected = variant[0,idx].cumsum(-2)+det['prediction'][-1][0,idx,None,None,:2]
            assert torch.equal(decoded['trajs_3d'],expected.cpu())
            if arm!='R':
                nohist = empty[0,idx].cpu()
                assert torch.equal(decoded['trajs_3d'][nohist],frames['R']['trajs_3d'][nohist])
            frames[arm] = decoded
        assert versions==[v._version for v in protected]
        for k,item in frames.items():
            update_hash(signatures[k],item)
            changes[k]+=int(not torch.equal(item['final_planning'],original['final_planning']))
            predictions[k].append(dict(img_bbox=item))
        cf = increment(reg,pseudo)[0,idx].cumsum(-2)+det['prediction'][-1][0,idx,None,None,:2]
        frames['O_pseudo'] = dict(trajs_3d=cf.cpu())
        collect(rows,ds,i,frames,reader,idx,o,eligible,logs)
        if i%100==0:
            print(i+1,n,len(rows),flush=True)
            assert shutil.disk_usage('.').free>8*2**30+32*2**20
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    boundary.save(root/'scene_audit.json')
    assert read(root/'scene_audit.json')==read(REF[split]/'scene_audit.json')
    assert reader.resets==19 and set(calls.values())=={n} and len(calls)==8
    signatures = {k:h.hexdigest() for k,h in signatures.items()}
    assert len(set(signatures.values()))==1 and hashes()==before
    write_json(root/'timestamps.json',trace)
    write_json(root/'actual_sample_order.json',dict(tokens=boundary.tokens,sequence_sha256=order['sequence_sha256']))
    arrays = {k:np.asarray([row[k] for row in rows]) for k in rows[0]}
    assert len(set(arrays['key']))==len(rows)
    np.savez_compressed(root/'matched.npz',**arrays)
    saved = {}
    for k,items in predictions.items():
        target = scratch/k
        target.mkdir()
        p = target/'predictions.pkl'
        with p.open('xb') as f:
            pickle.dump(items,f,protocol=4)
        saved[k] = artifact(p)
        provenance = dict(base,predictions_sha256=saved[k]['sha256'],ome_stream=root.name,
                          arm=k,adapter_seed=seed,shared_digest=signatures[k])
        write_json(target/'subset_provenance.json',provenance)
    receipt = dict(seed=seed,split=split,frames=n,calls=calls,queue_reads=reader.count,
        scenes=reader.resets,order=order['sequence_sha256'],infos=infos,eligible=eligible,
        decoded_history_counts=counts.tolist(),planning_changes_vs_A0=changes,
        equal_frozen_hashes_before_after=before,shared_fields_sha256=signatures,
        allowed_differences=sorted(VARIABLE),predictions=saved,matched=artifact(root/'matched.npz'),
        seconds=seconds,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write_json(root/'inference.json',receipt)
    print('One shared stream complete',root,n,seconds)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('split')
    args=p.parse_args()
    infer(args.seed,args.split)
