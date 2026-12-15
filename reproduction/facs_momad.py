"""One historical H1 pre-threshold export, shared val GT and matched physical definition."""
from reproduction.facs_match import *
from reproduction.facs_export import dataset,torch
from projects.mmdet3d_plugin.datasets.evaluation.motion.motion_utils import MotionBox,load_prediction
from nuscenes import NuScenes
from nuscenes.eval.common.loaders import filter_eval_boxes,add_center_dist

def run():
    path=Path('../SparseDrive/work_dirs/pnp_platform_transition_v1/H1')
    tokens=read(path/'data.json')['tokens']
    inf=read(path/'inference.json')
    p=Path(inf['prediction']['path'])
    assert sha(p)==inf['prediction']['sha256'] and len(tokens)==761
    gt,cfg,_=get(W/'val_labels/gt.pkl')
    sums=defaultdict(Counter)
    def add(name,b,y):
        d=y['delta'];pos=d[:,1]-.5*d[:,2]>0
        missing=(y['future']>0)&~y['seen']
        sums[name,C[b]].update(GT=y['ng'],H=y['count'][1],FP=y['count'][2],actions=len(d),positive=pos.sum(),
                safe=((d[:,1]>0)&(d[:,2]<=0)).sum(),missing=missing.sum(),low=(missing&y['support'][1]).sum())
    keep=set(tokens)
    for sc in read(D/'split_manifest.json'):
        if sc['role']!='val':continue
        for t,_,ys in get(W/'val_labels'/(sc['scene']+'.pkl')):
            if t in keep:
                for b,y in enumerate(ys):add('A0',b,y)
    cfg0,ds,_=dataset('val')
    info={r['token']:r for r in ds.data_infos}
    ds.data_infos=[info[t] for t in tokens]
    n=NuScenes(version=ds.version,dataroot=ds.data_root,verbose=False)
    src=get(p);rows=[];buf=[]
    for t,raw in zip(tokens,src,strict=True):
        a={key:v.numpy() for key,v in raw['img_bbox'].items() if torch.is_tensor(v)}
        s=a['scores_3d']
        assert len(s)==300 and np.all(np.diff(s)<=0) and a['trajs_3d'].shape==(300,6,12,2)
        a.update(xy=a['boxes_3d'][:,:2],classes=a['labels_3d'])
        ix=np.unique(np.r_[np.flatnonzero(s>=.2),actions(a,0).ravel(),actions(a,1).ravel()])
        a['rows']=ix;rows.append(a)
        buf.append(dict(img_bbox={u:torch.from_numpy(a[u][ix]) for u in ('boxes_3d','scores_3d','labels_3d','trajs_3d','instance_ids')}))
    raw=ds.format_motion_results(buf,thresh=None)
    ptr={id(v['trajs']):int(i) for a,t in zip(rows,tokens) for i,v in zip(a['rows'],raw['results'][t],strict=True)}
    pred=filter_eval_boxes(n,add_center_dist(n,load_prediction(raw,cfg.max_boxes_per_sample,MotionBox)[0]),cfg.class_range)
    for a,t in zip(rows,tokens):
        for v in pred[t]:v.row=ptr[id(v.traj)]
        for b in range(2):add('MomAD',b,compute(a,b,gt[t],pred[t],info[t]))
    table('momad',[dict(model=k,cls=c,threshold=.2,frames=len(tokens),**r,density=r['positive']/max(1,r['actions']),
                epa=(r['H']-.5*r['FP'])/r['GT']) for (k,c),r in sums.items()])
if __name__=='__main__':run()
