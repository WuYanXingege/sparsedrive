from reproduction.facs import *
def csvread(name):
    return list(csv.DictReader(open(D/(name+'.csv'))))
def run():
    stats=get(W/'stats.pkl')
    native=read(D/'native.json') if (D/'native.json').exists() else {}
    logs=sorted(set(l for k,l,c in stats))
    assert len(logs)==18
    names=list(dict.fromkeys(k for k,l,c in stats))
    weights=np.vstack([np.ones(18),1-np.eye(18),np.bincount([],minlength=18)[None]])[:-1]
    w=np.random.default_rng(0).integers(18,size=(5000,18))
    weights=np.vstack([weights,np.array([np.bincount(row,minlength=18) for row in w])])
    sampled={};metrics=[];trans=[]
    for k in names:
        total=[]
        for c in C:
            cnt=Counter()
            for l in logs:cnt.update(stats[k,l,c])
            total.append(cnt)
            rows=[stats[k,l,c] for l in logs]
            n,h,fp,F,P=[weights@np.array([v[key] for v in rows]) for key in ('GT','H','FP','full','unique_path')]
            sampled[k,c]=(h-.5*fp)/n
            sampled[k,c+'_path']=P/F
            r=dict(model=k,cls=c,**cnt,retention=cnt['kept']/(cnt['kept']+cnt['lost']))
            for g in ('shared','recovered','dropped','hit_gain','hit_loss'):
                for side in ('old','new'):
                    for metric in ('ADE','FDE','MR'):
                        u=g+'_'+side+'_'+metric
                        if u in cnt:r[u]=cnt[u]/cnt[g]
            trans.append(r)
        for key in ('','_path'):
            sampled[k,'macro'+key]=(sampled[k,C[0]+key]+sampled[k,C[1]+key])/2
        r=dict(model=k,macro=sampled[k,'macro'][0],path=sampled[k,'macro_path'][0],native=k in native)
        for c,v in zip(C,total):
            assert v['TP']+v['FP']==v['effective'] and v['duplicate']+v['other']==v['FP']
            r.update({c+'_'+a:v[a] for a in ['GT','TP','FP','H','K','effective','added','lost','duplicate','other','unique_path','full']})
            r[c+'_EPA']=sampled[k,c][0]
            for key in ('end1','end2','end4','unique_path'):r[c+'_'+key+'_rate']=v[key]/v['full']
            if k in native:assert native[k]['metrics'][c+'_EPA']==r[c+'_EPA']
        if k in native:r.update(native[k]['metrics'])
        metrics.append(r)
    base=metrics[0];assert base['model']=='A0'
    for r in metrics:
        for c in C:
            diff=lambda a:r[c+'_'+a]-base[c+'_'+a]
            assert diff('K')==0 and diff('H')==r[c+'_added']-r[c+'_lost']
            assert abs(diff('EPA')-(diff('H')-.5*diff('FP'))/base[c+'_GT'])<1e-12
        r.update(d_macro=r['macro']-base['macro'],d_path=r['path']-base['path'],
            d_output=sum(r[c+'_effective']-base[c+'_effective'] for c in C))
    table('metrics',metrics);table('gt_transitions',trans)
    table('baselines',[r for r in metrics if r['model'] in ('A0','R0','R1','order','wide','raw','linear','dedup','raw_fixed','linear_fixed','dedup_fixed')])
    out=[];loo=[]
    def compare(key,left,right):
        for metric in ['macro','macro_path','car','pedestrian','car_path','pedestrian_path']:
            deltas=[]
            for a,b in zip(left,right,strict=True):
                y=sampled[a,metric]-np.mean([sampled[k,metric] for k in b.split('+')],0)
                deltas.append(y)
            for seed,y in enumerate([*deltas,np.mean(deltas,axis=0)]):
                low,high=np.quantile(y[19:],[.025,.975])
                summary=seed==len(deltas)
                out.append(dict(comparison=key,metric=metric,seed='mean' if summary else seed,
                    delta=y[0],lo=low,hi=high,loo_min=y[1:19].min(),loo_max=y[1:19].max(),
                    sd=np.std(np.array(deltas)[:,0],ddof=1) if summary else ''))
                if summary:loo.extend(dict(comparison=key,metric=metric,excluded=l,delta=v) for l,v in zip(logs,y[1:19]))
    seeds=lambda a:[a+str(i) for i in range(3)]
    arms=read(D/'lock.json')['arms']
    for a in arms:
        compare(a+'-A0',seeds(a),['A0']*3)
    for a,b in [('Q','D'),('U','Q'),('J','Q'),('J','L'),('J','U')]+([('J','M')] if 'M' in arms else []):
        compare(a+'-'+b,seeds(a),seeds(b))
    for k in ['A0','Q']:compare('setJ-'+k,[a+'_set' for a in seeds('J')],['A0']*3 if k=='A0' else [a+'_set' for a in seeds(k)])
    for b in ['dedup','linear','raw','order','R0+R1']+(['wide'] if (D/'wide.json').exists() else []):
        compare('J-'+b,seeds('J'),[b]*3)
    for b in ['CV','mean','zero','permW','permAll','node','mode']:compare('J-'+b,seeds('J'),seeds(b))
    for b in ('J','JR'):compare(b+'-pairedR',seeds(b)[:2],seeds('R')[:2])
    table('paired',out);table('leave_one_out',loo)
    def vals(k,metric='macro'):return [r for r in out if r['comparison']==k and r['metric']==metric]
    def positive(k):return all(r['delta']>0 for r in vals(k)[:-1])
    def supported(k):return positive(k) and vals(k)[-1]['lo']>0
    def avg(k,m='macro'):return vals(k,m)[-1]['delta']
    J=[r for r in metrics if r['model'] in seeds('J')]
    checks=dict(A=dict(K=read(D/'budget.json')['violations']==0,output=all(r['d_output']<=0 for r in J),
                    FP=all(r[c+'_FP']<=base[c+'_FP'] for r in J for c in C),macro=positive('J-A0') and avg('J-A0')>=.001,
                    floor=all(r[c+'_EPA']-base[c+'_EPA']>=-.001 for r in J for c in C)),
        B=dict(primary=supported('J-Q'),effect=avg('J-Q')>=.0005,permutation=positive('J-permAll')),
        C=dict(U=supported('J-U'),L=supported('J-L'),shuffle=avg('J-permW')>0 and sum(r['delta']>0 for r in vals('J-permW')[:-1])>=2),
        D=dict(dedup=avg('J-dedup')>0,order=positive('setJ-Q'),path=avg('J-A0','macro_path')>0))
    save(D/'decision.json',dict(gates=checks,passed={k:all(v.values()) for k,v in checks.items()},M='M' in arms and supported('J-M')))
    print(checks)
if __name__=='__main__':run()
