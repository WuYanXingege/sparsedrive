"""Offline GT hit-set comparison, using cached native inputs and identical greedy replay."""
import pickle
from collections import Counter
from reproduction.omsia_stats import W,D,C,table,scores,np
from reproduction import upm_epa as e


def main():
    gt,pred,cfg,logs=pickle.load(open(W/'compact.pkl','rb'))
    ev=e.NuScenesEval.__new__(e.NuScenesEval)
    ev.gt_boxes,ev.pred_boxes,ev.cfg,ev.verbose=gt,pred,cfg,False
    def replay(k,c,ref=None):
        arr=np.load(W/(k+'.npy'),mmap_mode='r')
        for p in pred.all: p.traj=arr[p.flat]
        res,assign=e.replay(ev,logs,c,ref)
        assert scores(k)[c]['totals']==res['totals']
        hits={(t,i) for (t,j),(i,b,_) in assign.items() if b}
        assert len(hits)==res['totals']['hit']
        return hits,assign,res['events']
    groups=[]
    rows=[]
    for c in C:
        den=scores('A0')[c]['totals']['gt']
        bins=[Counter() for _ in range(4)]
        for t in gt.sample_tokens:
            for g in gt[t]:
                if g.detection_name!=c: continue
                v=bins[int(np.digitize(g.ego_dist,[10,20,30]))]
                v['gt']+=1
                empty=not any(p.detection_name==c and e.center_distance(g,p)<2 for p in pred[t])
                v['no_center']+=int(empty)
                v['with_future_no_center']+=int(empty and len(g.traj)>0)
        assert sum(q['no_center'] for q in bins)==scores('A0')[c]['gt_breakdown']['no_center']
        for i,q in enumerate(bins): groups.append(dict(cls=c,lower_m=i*10,**q))
        for s in '01':
            for r in ['C000_'+s,'R'+s,'PV110_'+s]:
                h,a,_=replay(r,c)
                k='PVH111_'+s
                j,_,v=replay(k,c,a)
                rows.append(dict(cls=c,ref=r,model=k,missed=den-len(h),gained=len(j-h),lost=len(h-j),
                    net=len(j)-len(h),still_missed=den-len(h|j),cascade_net=v['cascade_net'],
                    fixed_01=v.get('fixed_01',0),fixed_10=v.get('fixed_10',0)))
    table('direct_transitions.csv',rows)
    table('center_by_distance.csv',groups)


if __name__=='__main__': main()
