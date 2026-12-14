"""Native motion evaluation from the shared stream plus two-pass occupancy audit."""
import pickle,time,sys
from collections import Counter
import numpy as np
from reproduction import upm_epa as e
from reproduction.omsia_eval import W,D,AUDIT,FORMAL,blocks,source,read,save,sha256
from nuscenes.eval.common.utils import center_distance
from projects.mmdet3d_plugin.datasets.evaluation.motion.motion_utils import prediction_metrics,traj_fde
e.W=W


def prepare():
    if not (W/'filtered.pkl').exists():
        e.prepare(source)
    gt,pred,cfg,logs=pickle.load(open(W/'filtered.pkl','rb'))
    offset=0
    for block in blocks():
        for t,b,x,feats in block:
            keep=x['keep']
            slots={int(q):offset+j for j,q in enumerate(keep)}
            for p in pred[t]: p.flat=slots[p.row]
            offset+=len(keep)
    assert offset==read(AUDIT)['counts']['kept']
    with (W/'compact.tmp').open('wb') as f: pickle.dump((gt,pred,cfg,logs),f,protocol=4)
    (W/'compact.tmp').replace(W/'compact.pkl')


def classify(ev,c,actual):
    out=Counter()
    hits=set()
    for t in ev.gt_boxes.sample_tokens:
        g=[x for x in ev.gt_boxes[t] if x.detection_name==c]
        p=[x for x in ev.pred_boxes[t] if x.detection_name==c]
        taken=set()
        seen=set()
        passed={}
        endpoint=set()
        for j in sorted(range(len(p)),key=lambda i:(p[i].detection_score,i),reverse=True):
            b=p[j]
            ds=[center_distance(z,b) for z in g]
            d,i=min(((v,i) for i,v in enumerate(ds) if i not in taken),default=(np.inf,None))
            # Perfect endpoint for each available greedy choice. Empty futures stay unoccupied.
            if d<2 and len(g[i].traj): taken.add(i)
            for i,d in enumerate(ds):
                if d<2:
                    seen.add(i)
                    if len(g[i].traj) and traj_fde(g[i],b,12)<2: endpoint.add(i)
            i,hit,_=actual[t,b.row]
            if hit:
                assert i not in passed
                passed[i]=bool(prediction_metrics(g[i],b)[2])
                hits.add((t,i))
        out['ideal_greedy']+=len(taken)
        for i,z in enumerate(g):
            if i not in seen: key='no_center'
            elif not len(z.traj): key='no_future'
            elif i in passed: key='hit_path_miss' if passed[i] else 'hit_path_ok'
            elif i in endpoint: key='miss_occupancy'
            else: key='miss_endpoint'
            out[key]+=1
    return out,hits


def run(names):
    if not (W/'compact.pkl').exists(): prepare()
    gt,pred,cfg,logs=pickle.load(open(W/'compact.pkl','rb'))
    ev=e.NuScenesEval.__new__(e.NuScenesEval)
    ev.gt_boxes,ev.pred_boxes,ev.cfg,ev.verbose=gt,pred,cfg,False
    ref={}
    targets={}
    for k in ['A0']+[z for z in names if z!='A0']:
        dest=W/(k+'.score.json')
        if k!='A0' and dest.exists():
            assert read(dest)['prediction']==sha256(W/(k+'.npy'))
            continue
        start=time.monotonic()
        path=W/(k+'.npy')
        arr=np.load(path,mmap_mode='r')
        assert arr.shape==(read(AUDIT)['counts']['kept'],6,12,2)
        for t in pred.sample_tokens:
            for p in pred[t]: p.traj=np.asarray(arr[p.flat]).copy()
        metrics,_=ev.evaluate()
        row=dict(metrics={x:float(y) for x,y in metrics.items()},prediction=sha256(path))
        for c in e.C:
            res,table=e.replay(ev,logs,c,ref.get(c))
            assert res['epa']==metrics[c+'_EPA']
            if not k.startswith('test_'):
                stats,hits=classify(ev,c,table)
                if k=='A0': ref[c],targets[c]=table,hits
                assert stats['hit_path_miss']+stats['hit_path_ok']==res['totals']['hit']
                stats['new_gt']=len(hits-targets[c])
                stats['lost_gt']=len(targets[c]-hits)
                stats['unrecovered_gt']=res['totals']['gt']-len(targets[c]|hits)
                stats['perfect_epa']=(stats['ideal_greedy']-.5*res['totals']['fp'])/res['totals']['gt']
                res['gt_breakdown']=stats
            row[c]=res
        row['seconds']=time.monotonic()-start
        if k=='A0' and dest.exists(): assert read(dest)['metrics']==row['metrics']
        else: save(dest,row)
        print(k,metrics['car_EPA'],metrics['pedestrian_EPA'],round(row['seconds'],2),flush=True)


if __name__=='__main__':
    run(FORMAL if len(sys.argv)==1 else read(W/(sys.argv[1]+'.json'))['names'])
