"""Native devkit. Parallelism is only across independent classes or distance thresholds."""
import multiprocessing as mp
import gc,copy
from reproduction.fgd_eval import (W,DET,PLAN,MAIN,AUDIT,stream,read,save,dataset,guard,time,sys,
                                  np,hashlib,update_hash,torch)
from nuscenes.eval.detection import evaluate as detection
from nuscenes.eval.tracking import evaluate as tracking
from nuscenes.eval.tracking.algo import TrackingEvaluation

accumulate=detection.accumulate
track=TrackingEvaluation.accumulate


def det_job(args):
    c,d=args
    return (c,d),accumulate(ev.gt_boxes,ev.pred_boxes,c,ev.cfg.dist_fcn_callable,d)


def track_job(c):
    a=TrackingEvaluation(ev.tracks_gt,ev.tracks_pred,c,ev.cfg.dist_fcn_callable,ev.cfg.dist_th_tp,
                         ev.cfg.min_recall,tracking.TrackingMetricData.nelem,ev.cfg.metric_worst,
                         ev.verbose,ev.output_dir,ev.render_classes)
    return c,track(a)


def parallel(cls,kind):
    orig=cls.evaluate
    def wrapper(self):
        global ev
        ev=self
        gc.collect()
        gc.freeze()
        try:
            if kind=='det':
                tasks=[(c,d) for c in self.cfg.class_names for d in self.cfg.dist_ths]
                with mp.get_context('fork').Pool(4) as pool: data=dict(pool.map(det_job,tasks,chunksize=1))
                detection.accumulate=lambda gt,pred,c,func,d:data[c,d]
            else:
                with mp.get_context('fork').Pool(7) as pool: data=dict(pool.map(track_job,self.cfg.class_names))
                TrackingEvaluation.accumulate=lambda x:data[x.class_name]
            return orig(self)
        finally:
            detection.accumulate=accumulate
            TrackingEvaluation.accumulate=track
            gc.unfreeze()
            ev=None
    cls.evaluate=wrapper


def run(k,kind):
    guard()
    folder=W/(kind+'_'+k)
    folder.mkdir(exist_ok=True)
    dest=folder/'result.json'
    if dest.exists(): return
    start=time.monotonic()
    cfg,ds,m=dataset()
    ds.work_dir=str(folder)
    rows={}
    sig=hashlib.sha256()
    for t,b in stream(k):
        keys=DET if kind in ('det','track') else PLAN if kind=='plan' else [v for v in b if v not in (*PLAN,*DET,'trajs_3d','trajs_score')]
        obj={v:b[v] for v in keys}
        update_hash(sig,{'field_'+v:y for v,y in obj.items()} if kind!='map' else obj)
        rows[t]=dict(img_bbox=obj)
    key='det' if kind=='track' else kind
    assert sig.hexdigest()==read(AUDIT)['hashes'][k][key] and len(rows)==6019
    ordered=[rows[r['token']] for r in ds.data_infos]
    if kind in ('det','track'):
        tr=kind=='track'
        ds.tracking_threshold=cfg.eval_mode.tracking_threshold
        ds.tracking=True
        path=folder/'results_nusc.json'
        if not (folder/'formatted.json').exists():
            result,_=ds.format_results(ordered,jsonfile_prefix=str(folder),tracking=tr)
            assert str(path)==result['img_bbox']
            save(folder/'formatted.json',dict(sha256=sig.hexdigest(),seconds=time.monotonic()-start))
        else: assert read(folder/'formatted.json')['sha256']==sig.hexdigest()
        del ordered,rows
        gc.collect()
        parallel(tracking.TrackingEval if tr else detection.NuScenesEval,kind)
        z=ds._evaluate_single(str(path),tracking=tr)
    elif kind=='map':
        from projects.mmdet3d_plugin.datasets.evaluation.map.vector_eval import VectorEvaluate
        VectorEvaluate.__init__.__defaults__=(4,)
        z=ds.evaluate(ordered,eval_mode=dict(cfg.eval_mode,with_det=False,with_motion=False,with_planning=False),dump_raw_results=False)
    else:
        from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import planning_eval
        z=planning_eval(ordered,ds.eval_config,None)
    save(dest,dict(seconds=time.monotonic()-start,sha256=sig.hexdigest(),
                   metrics={key:float(v) if np.isfinite(v) else None for key,v in z.items()}))


if __name__=='__main__': run(*sys.argv[1:])
