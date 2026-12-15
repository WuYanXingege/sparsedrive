"""Isolated native labels. No annotations in deployable features."""
from reproduction.facs import *
from scipy.optimize import linear_sum_assignment

def match(near,end,s):
    center={};hit={};dup=fp=0
    for j in sorted((i for i in near if s[i]>=.2),key=lambda i:(s[i],i),reverse=True):
        ns=near[j]
        for g in ns:
            if g not in center:
                center[g]=j
                break
        else:
            fp+=1;dup+=int(bool(ns))
        for g in ns:
            if g not in hit:
                if end[j,g]<2:hit[g]=j
                break
    return center,hit,fp,dup

def counts(m):
    c,h,f,d=m
    return np.array([len(c),len(h),f,d,f-d])
def changed(m,n):
    c,h,f,d=m
    a,b,_,_=n
    return [sorted(b.keys()-h.keys()),sorted(h.keys()-b.keys()),[g for g in h.keys()&b.keys() if h[g]!=b[g]],
            sorted(a.keys()-c.keys()),sorted(c.keys()-a.keys()),[g for g in c.keys()&a.keys() if c[g]!=a[g]]]
def swap(s,pair,labels=None):
    z=s.copy()
    i,j=pair
    z[i],z[j]=s[j],s[i]
    if labels is not None:
        sel=np.flatnonzero((labels==labels[i])&(z>=.2))
        z[sel[np.argsort(-s[sel],kind='stable')]]=np.sort(z[sel])[::-1]
    return z
def cover(mask):
    a,b=linear_sum_assignment(~mask)
    return int(mask[a,b].sum())

def compute(a,b,gt,pr,info):
    from projects.mmdet3d_plugin.datasets.nuscenes_3d_dataset import get_T_global
    from nuscenes.eval.common.utils import center_distance
    G=[g for g in gt if g.detection_name==C[b]]
    P=[p for p in pr if p.detection_name==C[b]]
    s=a['scores_3d'];c=a['labels_3d']
    ng=len(G)
    d=np.full((len(s),ng),np.inf)
    end=d.copy();path=d.copy();ade=d.copy()
    for p in P:
        for i,g in enumerate(G):
            j=p.row
            d[j,i]=center_distance(g,p)
            if d[j,i]<2 and len(g.traj):
                dist=np.linalg.norm(p.traj[:,:len(g.traj)]-g.traj,axis=2)
                end[j,i]=dist[:,-1].min();path[j,i]=dist.max(1).min();ade[j,i]=dist.mean(1).min()
    near={p.row:np.argsort(d[p.row],kind='stable')[:(d[p.row]<2).sum()].tolist() for p in P}
    base=match(near,end,s)
    count=counts(base)
    act=actions(a,b)
    delta=[];changes=[];positive=set();possible=set()
    for pair in act:
        alt=match(near,end,swap(s,pair))
        diff=counts(alt)-count
        delta.append(diff);ch=changed(base,alt);changes.append(ch)
        possible.update(ch[0])
        if diff[1]>0 and diff[2]<=0:positive.update(ch[0])
    delta=np.array(delta,dtype=int).reshape(-1,5)
    future=np.array([len(g.traj) for g in G],int)
    assert (future<=12).all()
    xyz=np.array([g.translation for g in G]).reshape(-1,3)
    T=get_T_global(info)
    local=(xyz-T[:3,3])@T[:3,:3]
    def close(x):
        return np.linalg.norm(x[:,None]-local[None,:,:2],axis=-1)<2
    top=close(a['boxes_3d'][:,:2])&(cls(c)==b)[:,None]
    raw=close(a['xy'][cls(a['classes'])==b])
    has=np.isin(c,np.unique(c[s>=.2]))
    seen=(d[s>=.2]<2).any(0)
    window=(d[act[:,0]]<2).any(0)
    support=[raw.any(0),top.any(0),top[has].any(0),window,np.isin(np.arange(ng),list(possible)),np.isin(np.arange(ng),list(positive))]
    status=np.select([~support[0],~support[1],~support[2],~window,~support[4],~support[5]],np.arange(6),default=6)
    crowded=(close(local[:,:2]).sum(0)>1)
    ix=list(near)
    return dict(act=act,near=near,dist=d[ix],end=end[ix],ade=ade[ix],path=path[ix],base=base,
        count=count,delta=delta,changes=changes,ng=ng,future=future,status=status,seen=seen,support=np.array(support),
        far=np.array([g.ego_dist>=30 for g in G],bool),low=np.array([g.vis<=2 for g in G],bool),
        strict=np.array([g.strict for g in G],bool),crowd=crowded,uid=[g.uid for g in G],xy=local[:,:2])
def restore(y,name):
    m=np.full((300,y['ng']),np.inf)
    m[list(y['near'])]=y[name]
    return m

def test():
    n={0:[0,1],1:[0],2:[],3:[1]}
    e=np.array([[3,0],[0,4],[4,4],[0,0.]])
    assert match(n,e,[.8,.6,.5,.2])==({0:0,1:3},{0:1,1:3},2,1)
    assert match(n,e,[.6,.6,.5,.2])==({0:1,1:0},{0:1,1:0},2,1)
    e[:]=np.inf
    assert not match(n,e,[1]*4)[1]
    assert match({0:[]},np.empty((1,0)),[1])==({},{},1,0)

def native(gt,pred,cfg):
    from reproduction.upm_epa import NuScenesEval
    ev=NuScenesEval.__new__(NuScenesEval)
    ev.gt_boxes,ev.pred_boxes,ev.cfg,ev.verbose=gt,pred,cfg,False
    return ev.evaluate()[0]

def build(k):
    from reproduction.facs_export import dataset,torch,guard,DET
    from nuscenes import NuScenes
    from nuscenes.eval.common.loaders import add_center_dist,filter_eval_boxes
    from nuscenes.eval.common.data_classes import EvalBoxes
    from projects.mmdet3d_plugin.datasets.evaluation.motion.motion_utils import MotionBox,load_prediction,load_gt,category_to_detection_name
    from contextlib import redirect_stdout
    import os
    test()
    cfg,ds,m=dataset(k)
    ec=ds.det3d_eval_configs
    n=NuScenes(version=ds.version,dataroot=ds.data_root,verbose=False)
    filt=lambda x:filter_eval_boxes(n,add_center_dist(n,x),ec.class_range)
    gt=filt(load_gt(n,k,MotionBox,False,6))
    info={z['token']:z for z in ds.data_infos}
    assert set(gt.sample_tokens)==set(info)
    for t in gt.sample_tokens:
        ann=[n.get('sample_annotation',u) for u in n.get('sample',t)['anns']]
        lookup={(tuple(x['translation']),tuple(x['size']),tuple(x['rotation'])):x for x in ann}
        for g in gt[t]:
            x=lookup[tuple(g.translation),tuple(g.size),tuple(g.rotation)]
            g.vis=int(x['visibility_token']);g.uid=x['token']
            g.strict=category_to_detection_name(n.get('sample_annotation',g.uid)['category_name'])==g.detection_name
    print('ground',len(info))
    out=W/(k+'_labels');out.mkdir(exist_ok=True)
    put(out/'gt.pkl',(gt,ec,list(info)))
    collect={};tot=np.zeros((2,6),int)
    for sc,block in blocks(k):
        guard()
        ds.data_infos=[info[a['t']] for a in block]
        buf=[]
        for a in block:
            ix=a['rows']
            assert np.all(np.diff(a['scores_3d'])<=0)
            buf.append(dict(img_bbox={u:torch.from_numpy(a[u][ix]) for u in (*DET,'trajs_3d')}))
        with open(os.devnull,'w') as sink,redirect_stdout(sink):
            raw=ds.format_motion_results(buf,thresh=None)
        ptr={id(v['trajs']):int(i) for a in block for i,v in zip(a['rows'],raw['results'][a['t']],strict=True)}
        pred=filt(load_prediction(raw,ec.max_boxes_per_sample,MotionBox)[0])
        labels=[]
        for a in block:
            t=a['t']
            for p in pred[t]:
                p.row=ptr[id(p.traj)]
                assert p.detection_score==a['scores_3d'][p.row]
            collect[t]=[p for p in pred[t] if p.detection_score>=.2]
            ys=[compute(a,b,gt[t],pred[t],info[t]) for b in range(2)]
            for b,y in enumerate(ys):tot[b]+=np.r_[y['count'],y['ng']]
            labels.append((t,pred[t],ys))
        put(out/(sc['scene']+'.pkl'),labels)
        print(sc['scene'],tot[:,1])
    pred=EvalBoxes()
    for t in info:pred.add_boxes(t,collect[t])
    scores=native(gt,pred,ec)
    for b,c in enumerate(C):
        assert scores[c+'_EPA']==(tot[b,1]-.5*tot[b,2])/tot[b,5]
    save(D/(k+'_parity.json'),dict(scores=scores,totals=tot,tests=True))
if __name__=='__main__':build(sys.argv[1])
