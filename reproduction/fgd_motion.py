"""Recompute filtered motion rows, unchanged native evaluator, exact two-pass replay."""
import gc
from reproduction.fgd_eval import (np,pickle,time,sys,hashlib,torch,stream,dataset,W,D,ALL,DET,read,
                                    save,AUDIT,update_hash,guard)
from nuscenes import NuScenes
from nuscenes.eval.common.loaders import add_center_dist,filter_eval_boxes
from projects.mmdet3d_plugin.datasets.evaluation.motion.motion_utils import MotionBox,load_prediction
from reproduction.upm_epa import NuScenesEval,C,replay


def run(names):
    cfg,ds,m=dataset()
    logs={t:s['log_token'] for s in m['splits']['val']['scenes'] for t in s['sample_tokens']}
    n=NuScenes(version=ds.version,dataroot=ds.data_root,verbose=False)
    gtfile=W/'ground.pkl'
    gt=pickle.load(open(gtfile,'rb')) if gtfile.exists() else None
    for k in names:
        guard()
        dest=W/(k+'.motion.json')
        if dest.exists(): continue
        start=time.monotonic()
        threshold=.025 if k=='curve' else .2
        name='A0' if k=='curve' else k
        buf={}
        sig=hashlib.sha256()
        dsig=hashlib.sha256()
        for t,b in stream(name):
            update_hash(sig,{'field_'+x:b[x] for x in ('trajs_3d','trajs_score')})
            update_hash(dsig,{'field_'+x:b[x] for x in DET})
            q=b['scores_3d']>=threshold
            buf[t]=dict(img_bbox={u:b[u][q] for u in (*DET,'trajs_3d')})
        h=read(AUDIT)['hashes'][name]
        assert sig.hexdigest()==h['motion'] and dsig.hexdigest()==h['det']
        raw=ds.format_motion_results([buf[z['token']] for z in ds.data_infos],thresh=threshold)
        pointer={}
        for t,vs in raw['results'].items():
            b=buf[t]['img_bbox']
            assert len(vs)==len(b['scores_3d'])
            for j,v in enumerate(vs): pointer[id(v['trajs'])]=int(b['instance_ids'][j])
        if gt is None:
            ev=NuScenesEval(n,ds.det3d_eval_configs,raw,'val',str(W),False,6)
            gt=ev.gt_boxes
            with open(W/'ground.tmp','wb') as f: pickle.dump(gt,f,protocol=5)
            (W/'ground.tmp').replace(gtfile)
        else:
            ev=NuScenesEval.__new__(NuScenesEval)
            ev.gt_boxes,ev.cfg,ev.verbose=gt,ds.det3d_eval_configs,False
            pred,_=load_prediction(raw,ev.cfg.max_boxes_per_sample,MotionBox)
            ev.pred_boxes=filter_eval_boxes(n,add_center_dist(n,pred),ev.cfg.class_range)
        for p in ev.pred_boxes.all: p.row=pointer[id(p.traj)]
        assert len(gt.sample_tokens)==len(ev.pred_boxes.sample_tokens)==6019
        metrics,_=ev.evaluate()
        row=dict(metrics={x:float(v) for x,v in metrics.items()},threshold=threshold)
        for c in C:
            res,_=replay(ev,logs,c,None)
            assert res['epa']==metrics[c+'_EPA']
            row[c]=res
        with open(W/(k+'.filtered.pkl'),'wb') as f: pickle.dump(ev.pred_boxes,f,protocol=5)
        row['seconds']=time.monotonic()-start
        save(dest,row)
        print('FINISHED',k,metrics['car_EPA'],metrics['pedestrian_EPA'],row['seconds'],flush=True)
        del ev,raw,buf,pointer
        gc.collect()


if __name__=='__main__': run(sys.argv[1:] or ALL+['curve'])
