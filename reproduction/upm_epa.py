"""Observe the native filtered boxes. Reproduce both independent greedy passes."""
from pathlib import Path
from collections import Counter,defaultdict
import pickle,sys
from reproduction.full_eval import dataset,stream,ROOT,read,save,np
from nuscenes import NuScenes
from projects.mmdet3d_plugin.datasets.evaluation.motion.motion_eval_uniad import NuScenesEval
from nuscenes.eval.common.utils import center_distance
W=Path('/home/ee615/upm_pnp_v1')
D=Path('docs/research/upm_pnp_v1')
C=('car','pedestrian')


def prepare(source=stream,cache='filtered.pkl'):
    cfg,ds,m=dataset()
    boxes={t:dict(img_bbox=b) for t,b,_ in source()}
    rows=ds.format_motion_results([boxes[x['token']] for x in ds.data_infos],thresh=cfg.eval_mode.motion_threshhold)
    pointer={}
    for t,vals in rows['results'].items():
        b=boxes[t]['img_bbox']
        idx=np.flatnonzero(b['scores_3d'].numpy()>=.2)
        assert len(idx)==len(vals)
        for i,z in zip(idx,vals):
            assert np.array_equal(z['trajs'],b['trajs_3d'][i].numpy())
            pointer[id(z['trajs'])]=int(i)
    n=NuScenes(version=ds.version,dataroot=ds.data_root,verbose=False)
    ev=NuScenesEval(n,config=ds.det3d_eval_configs,result_path=rows,eval_set='val',output_dir=str(W),verbose=False,seconds=6)
    for p in ev.pred_boxes.all:
        p.row=pointer[id(p.traj)]
        p.traj=None
    logs={t:r['log_token'] for r in m['splits']['val']['scenes'] for t in r['sample_tokens']}
    with (W/cache).open('wb') as fd:
        pickle.dump((ev.gt_boxes,ev.pred_boxes,ev.cfg,logs),fd)


def replay(ev,logs,c,ref):
    counts=defaultdict(Counter)
    audit=Counter()
    matched={}
    for t in ev.pred_boxes.sample_tokens:
        rec=counts[logs[t]]
        gt=[x for x in ev.gt_boxes[t] if x.detection_name==c]
        pred=[x for x in ev.pred_boxes[t] if x.detection_name==c]
        rec['gt']+=len(gt)
        for g in gt:
            audit['gt_'+length(g)]+=1
            audit['gt_without_center']+=int(not any(center_distance(g,p)<2 for p in pred))
        center=set()
        taken=set()
        for j in sorted(range(len(pred)),key=lambda j:(pred[j].detection_score,j),reverse=True):
            p=pred[j]
            key=(t,p.row)
            ds=[center_distance(g,p) for g in gt]
            def pick(used):
                return min((d,i) for i,d in enumerate(ds) if i not in used) if len(used)<len(ds) else (np.inf,None)
            d,i=pick(center)
            if d<2: center.add(i)
            else: rec['fp']+=1
            rec['fp']+=0
            d,i=pick(taken)
            i=i if d<2 else None
            def end(i):
                if i is None or not len(gt[i].traj): return np.inf
                n=min(12,len(gt[i].traj))-1
                return np.linalg.norm(gt[i].traj[n]-p.traj[:,n],axis=-1).min()
            err=end(i)
            hit=bool(err<2)
            if hit: taken.add(i)
            rec['hit']+=int(hit)
            matched[key]=(i,hit,err)
            if i is None: audit['occupied' if min(ds,default=np.inf)<2 else 'no_center']+=1
            else: audit['candidate_'+length(gt[i])]+=1
            if ref is None: continue
            old,h,e=ref[key]
            transition=str(int(h))+str(int(hit))
            audit[transition]+=1
            audit[('reassigned_' if old!=i else 'same_')+transition]+=1
            fixed=end(old)
            audit['fixed_'+str(int(h))+str(int(fixed<2))]+=1
            audit['cascade_net']+=int(hit)-int(fixed<2)
            if old is not None:
                audit[length(gt[old])+'_'+transition]+=1
                if np.isfinite(e):
                    audit['fixed_improved' if fixed<e else 'fixed_worse' if fixed>e else 'fixed_equal']+=1
                    audit['fixed_sum_delta_m']+=float(fixed-e)
    total=sum(counts.values(),Counter())
    return dict(by_log=counts,events=audit,totals=total,epa=(total['hit']-.5*total.get('fp',0))/total['gt']),matched


def length(g):
    return 'full' if len(g.traj)>=12 else 'partial' if len(g.traj) else 'empty'


def evaluate(name,seq,reference=None,cache='filtered.pkl'):
    with open(W/cache,'rb') as fd:
        gt,pred,cfg,logs=pickle.load(fd)
    ev=NuScenesEval.__new__(NuScenesEval)
    ev.gt_boxes,ev.pred_boxes,ev.cfg,ev.verbose=gt,pred,cfg,False
    seen=set()
    for t,traj in seq:
        assert t not in seen and traj.shape[1:]==(6,12,2)
        seen.add(t)
        for p in pred[t]: p.traj=traj[p.row].copy()
    assert seen==set(logs)
    metrics,_=ev.evaluate()
    out={'metrics':{k:float(v) for k,v in metrics.items()}}
    refs={}
    for c in C:
        result,refs[c]=replay(ev,logs,c,None if reference is None else reference[c])
        assert result['epa']==metrics[c+'_EPA']
        out[c]=result
    save(W/(name+'.epa.json'),out)
    print(name,out['metrics'],flush=True)
    return refs


if __name__=='__main__':
    if not (W/'filtered.pkl').exists(): prepare()
    ref=None
    out={}
    for name in ['A0','R0','R1']:
        z=evaluate(name,((t,(b if name=='A0' else o[name])['trajs_3d'].numpy()) for t,b,o in stream()),ref)
        if ref is None: ref=z
        out[name]=read(W/(name+'.epa.json'))
        raw=read(ROOT/name/'metrics.json')['metrics']
        assert all(raw[k]==v for k,v in out[name]['metrics'].items())
    save(D/'historical_epa.json',out)
