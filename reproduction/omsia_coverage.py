"""Exploratory audit of prior center availability, outside all inference and training."""
import pickle
from collections import Counter,defaultdict
from reproduction.omsia_stats import W,D,C,table,scores,read
from reproduction.upm_epa import center_distance


def main():
    root=W.parent/'pnp_full_validation_v1/nuscenes/v1.0-trainval'
    labels={}
    for a in read(root/'sample_annotation.json'):
        key=(a['sample_token'],tuple(a['translation']),tuple(a['size']),tuple(a['rotation']))
        assert key not in labels
        labels[key]=(a['instance_token'],a['visibility_token'])
    samples={x['token']:x for x in read(root/'sample.json')}
    gt,pred,_,logs=pickle.load(open(W/'compact.pkl','rb'))
    out=defaultdict(Counter)
    for c in C:
        seen=defaultdict(set)
        for t in sorted(gt.sample_tokens,key=lambda t:samples[t]['timestamp']):
            prev=[]
            s=t
            for _ in range(4):
                s=samples[s]['prev']
                if not s: break
                assert samples[s]['scene_token']==samples[t]['scene_token'] and s in logs
                prev.append(s)
            for g in gt[t]:
                if g.detection_name!=c: continue
                i,vis=labels[t,tuple(g.translation),tuple(g.size),tuple(g.rotation)]
                hit=any(p.detection_name==c and center_distance(g,p)<2 for p in pred[t])
                if hit: seen[t].add(i)
                recent=any(i in seen[x] for x in prev)
                last=bool(prev and i in seen[prev[0]])
                for key in ['all','far' if g.ego_dist>=30 else 'near','visibility_'+vis]:
                    out[c,key].update(gt=1,no_center=int(not hit),previous4=int(not hit and recent),
                        previous1=int(not hit and last),previous4_valid_future=int(not hit and recent and len(g.traj)>0))
        assert out[c,'all']['no_center']==scores('A0')[c]['gt_breakdown']['no_center']
    table('prior_center.csv',[dict(cls=c,group=k,**v) for (c,k),v in sorted(out.items())])


if __name__=='__main__': main()
