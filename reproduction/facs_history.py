from reproduction.facs import *
old=W.parent/'forecast_guided_detection_v1'
prev=D.parent/old.name
rows=[]
checks=[]
audit=get(old/'audit/0100.pkl')[0]
print(audit.keys())
for folder,names in [(prev,'README.md protocol.md architecture.md reproduction.md metrics.csv coverage.csv candidate_attrition.csv threshold_curve.csv experiment_manifest.json'),(D.parent/'oracle_motion_state_v1','epa_bottleneck_decomposition.md research_decision.md'),(Path('reproduction'),'fgd.py fgd_eval.py fgd_results.py fgd_motion.py fgd_audit.py upm_epa.py'),(Path('projects/mmdet3d_plugin/datasets'),'nuscenes_3d_dataset.py evaluation/motion/motion_utils.py evaluation/motion/motion_eval_uniad.py')]:
    for p in names.split():checks.append(dict(file=str(folder/p),sha=sha(folder/p)))
save(D/'history.json',dict(sources=checks,fields=list(audit)))
ref=get(old/'A0.events.pkl')
for c in C:
    a,n0=ref[c]
    rank=np.load(old/(c+'.rank.npy'))
    fp=np.cumsum(1-rank[:,1]);hs=np.cumsum(rank[:,2])
    for k in ['A0','I0','M0','F0','I1','M1','F1']:
        e,v=get(old/(k+'.events.pkl'))[c]
        j=np.searchsorted(fp,v['fp'],side='right')-1
        assert fp[j]==v['fp'] and e.keys()==a.keys()
        gain=[u for u in a if a[u]['hit']<0<=e[u]['hit']]
        ep=(v['hit']-.5*v['fp'])/len(a)
        assert ep==read(old/(k+'.motion.json'))['metrics'][c+'_EPA']
        rows.append(dict(model=k,cls=c,epa=ep,added=len(gain),recovered=sum(int(not a[u]['seen'] and a[u]['future']>0) for u in gain),
            fp_delta=v['fp']-n0['fp'],same_fp_delta=(v['hit']-hs[j])/len(a),cutoff=rank[j,0]))
        print(rows[-1])
    for r in csv.DictReader(open(prev/'threshold_curve.csv')):
        if r['cls']!=c:continue
        j=int(r['n'])-1
        assert int(r['fp'])==fp[j] and abs(float(r['epa'])-(hs[j]-.5*fp[j])/len(a))<1e-12
table('history',rows)
