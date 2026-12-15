"""Independent full Top300 reference. Include even raw-p winners outside the compact feature window."""
from reproduction.facs_eval import *
from reproduction.facs_export import dataset,torch,DET
from nuscenes import NuScenes
from nuscenes.eval.common.loaders import add_center_dist,filter_eval_boxes
from projects.mmdet3d_plugin.datasets.evaluation.motion.motion_utils import MotionBox,load_prediction
def run():
    cfg,ds,_=dataset('val')
    gt,ec,tokens=get(W/'val_labels/gt.pkl')
    info={r['token']:r for r in ds.data_infos}
    buf={};indices={};extra=0
    for sc,block in blocks('val'):
        for a in block:
            s=a['scores_3d']
            z=s.copy()
            for b in range(2):
                mask=cls(a['labels_3d'])==b
                z[mask]=rerank(a,b,'wide')[mask]
            ix=np.flatnonzero(z>=.2)
            extra+=np.sum(~np.isin(ix,a['rows']))
            indices[a['t']]=ix
            buf[a['t']]=dict(img_bbox={k:torch.from_numpy((z if k=='scores_3d' else a[k])[ix]) for k in (*DET,'trajs_3d')})
    raw=ds.format_motion_results([buf[t] for t in tokens],thresh=.2)
    pointer={id(v['trajs']):int(i) for t in tokens for i,v in zip(indices[t],raw['results'][t],strict=True)}
    n=NuScenes(version=ds.version,dataroot=ds.data_root,verbose=False)
    pred=filter_eval_boxes(n,add_center_dist(n,load_prediction(raw,ec.max_boxes_per_sample,MotionBox)[0]),ec.class_range)
    for p in pred.all:p.row=pointer[id(p.traj)]
    del n,raw,buf
    totals=defaultdict(Counter)
    for sc,block in blocks('val'):
        for a,(t,pr,ys) in zip(block,get(W/'val_labels'/(sc['scene']+'.pkl')),strict=True):
            assert a['t']==t
            for b,y in enumerate(ys):
                z=rerank(a,b,'wide')
                diff=np.setdiff1d(indices[t],a['rows'])
                if len(diff):
                    y=compute(a,b,gt[t],pr+[p for p in pred[t] if p.row in diff],info[t])
                r=report(a,y,b,z,[restore(y,k) for k in ('ade','end','path')])
                totals['wide',sc['log'],C[b]].update(r)
    put(W/'wide.pkl',totals)
    print('extra',extra)
    start=time.time()
    metrics=native(gt,pred,ec)
    save(D/'wide.json',dict(extra=extra,metrics=metrics,seconds=time.time()-start))
    stats=get(W/"stats.pkl")
    stats.update(totals)
    put(W/"stats.pkl",stats)
    table("logs",[dict(model=k,log=l,cls=c,**v) for (k,l,c),v in stats.items()])
    result=read(D/"native.json")
    result["wide"]=read(D/"wide.json")
    save(D/"native.json",result)
if __name__=='__main__':run()
