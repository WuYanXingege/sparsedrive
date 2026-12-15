"""Paired log intervals and KPI gates. Descriptive threshold counterfactuals."""
import csv,pickle,json
from pathlib import Path
import numpy as np
from reproduction.fgd_jobs import W,D,MAIN,aliases

C=('car','pedestrian')
ALL=MAIN+[k+s for s in '01' for k in ('mean','shuffle','rotate','score','center')]


def read(p): return json.loads(p.read_text())


def get(p):
    with open(W/p,'rb') as f: return pickle.load(f)


def table(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def write(name,z): (D/(name+'.json')).write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')


def summarize():
    parts=[]
    values={}
    metrics={}
    for k in ALL:
        z=read(W/(k+'.motion.json'))
        values[k]={}
        m=z['metrics']
        m['macro']=(m['car_EPA']+m['pedestrian_EPA'])/2
        metrics[k]=m
        for c in C:
            q=z[c]['by_log']
            for l,v in q.items(): parts.append(dict(model=k,cls=c,log=l,**v))
            values[k][c]=np.array([[q[l].get(j,0) for j in ['hit','fp','gt']] for l in sorted(q)])
    table('log_counts',parts)
    table('motion_metrics',[dict(model=k,**v) for k,v in metrics.items()])
    w=np.vstack([np.ones(18),np.random.default_rng(0).multinomial(18,[1/18]*18,size=5000),1-np.eye(18),np.eye(18)])
    def macro(y):
        h,f,n=y.T
        return (h-.5*f)/n
    score={}
    for k in ALL:
        score[k]={c:macro(w@values[k][c]) for c in C}
        score[k]['macro']=sum(score[k].values())/2
        assert abs(score[k]['macro'][0]-metrics[k]['macro'])<1e-12
    rows=[]
    for s in '01':
        for u,v in [('F','M'),('F','C'),('F','I'),('I','A'),('F','A'),('F','R')]+[(j,'F') for j in ['mean','shuffle','rotate','center','score']]:
            left=u+s
            right='A0' if v=='A' else v+s
            for c in (*C,'macro'):
                y=score[left][c]-score[right][c]
                lo,hi=np.quantile(y[1:5001],[.025,.975])
                loo=y[5001:5019]
                rows.append(dict(seed=s,pair=u+'-'+v,cls=c,delta=y[0],lo=lo,hi=hi,
                    loo_min=min(loo),loo_max=max(loo),positive=int((y[5019:]>0).sum()),negative=int((y[5019:]<0).sum())))
    table('paired',rows)


def evaluate_events():
    meta=get('meta.pkl')
    ref=get('A0.events.pkl')
    groups=[]
    coverage=[]
    curve=[]
    error=[]
    for c in C:
        a,n0=ref[c]
        uid=list(a)
        def vector(e,field): return np.array([e[t][field] for t in uid])
        old=vector(a,'seen')
        oldhit=vector(a,'hit')
        oldmatch=vector(a,'center')
        n=len(a)
        past,far,low,hist=np.array([meta[t][1:5] for t in uid]).T
        valid=vector(a,'future')>0
        full=vector(a,'future')==12
        fixed=valid&~old
        strata=dict(all=np.ones(n,bool),past=past,no_past=~past,far=far,near=~far,low=low,high=~low,source=hist,no_source=~hist)
        rank=np.load(W/(c+'.rank.npy'))
        rec=np.cumsum(rank[:,1])
        fp=np.arange(len(rec))+1-rec
        hs=np.cumsum(rank[:,2])
        def point(count,condition):
            if count<=0 or count>len(rank): return
            j=count-1
            curve.append(dict(cls=c,condition=condition,cutoff=rank[j,0],n=count,fp=int(fp[j]),match=int(rec[j]),
                              recall=rec[j]/n,epa=(hs[j]-.5*fp[j])/n))
        for v in [.025,.05,.075,.1,.125,.15,.175,.2,.225,.25,.3,.4,.5]:
            point(int((rank[:,0]>=v).sum()),'threshold_'+str(v))
        assert int(fp[int((rank[:,0]>=.2).sum())-1])==n0['fp']
        for k in ALL:
            e,v=get(k+'.events.pkl')[c]
            assert set(a)==set(e)
            seen=vector(e,'seen')
            hit=vector(e,'hit')
            match=vector(e,'center')
            diff=hit>=0
            f=v['fp']-n0['fp']
            net=v['hit']-n0['hit']
            delta=(net-.5*f)/n
            assert abs(delta-(read(W/(k+'.motion.json'))[c]['epa']-read(W/'A0.motion.json')[c]['epa']))<1e-12
            point(int(v['output']),'output_'+k)
            point(int(np.searchsorted(fp,v['fp'],side='right')),'fp_'+k)
            inv=lambda vals:{(meta[t][0],int(q)):t for t,q in zip(uid,vals) if q>=0}
            def reassigned(x,y):
                base=inv(x)
                return sum(r in base and base[r]!=t for r,t in inv(y).items())
            coverage.append(dict(cls=c,model=k,gt=n,output=v['output'],seen=int(seen.sum()),center=int((match>=0).sum()),
                recall=(match>=0).mean(),hit=v['hit'],duplicate=v['duplicate'],fp=v['fp'],dFP=f,dHit=net,dEPA=delta,
                center_reassigned=reassigned(oldmatch,match),hit_reassigned=reassigned(oldhit,hit),
                gained_center=int((seen&~old).sum()),lost_center=int((~seen&old).sum()),
                gained_hit=int((diff&(oldhit<0)).sum()),lost_hit=int((~diff&(oldhit>=0)).sum()),
                fixed_match_coverage=((match>=0)&(oldmatch>=0)).sum()/(oldmatch>=0).sum()))
            for name,mask in strata.items():
                u=mask&fixed
                groups.append(dict(model=k,cls=c,group=name,n=int(mask.sum()),missing_future_eligible=int(u.sum()),
                        gained_legal=int((seen&u).sum()),gained_1to1=int(((match>=0)&u).sum()),
                        gained_epa=int((diff&u).sum()),all_hits=int((diff&mask).sum()),
                        lost_old_hit=int((~diff&mask&(oldhit>=0)).sum()),lost_old_center=int((~seen&old&mask).sum())))
            for flag,m in [('full',full),('all_valid',valid)]:
                both=m&(match>=0)&(oldmatch>=0)
                for role,mask in [('common',both),('new',m&(match>=0)&(oldmatch<0)),('recovered',m&(match>=0)&~old),('lost',m&(match<0)&(oldmatch>=0))]:
                    r=dict(model=k,cls=c,support=flag,group=role,n=int(mask.sum()))
                    if mask.any():
                        ids=np.asarray(uid)[mask]
                        for label,data in [('ref',a),('arm',e)]:
                            if (label=='ref' and role in ['new','recovered']) or (label=='arm' and role=='lost'): continue
                            x=np.stack([data[t]['err'] for t in ids]).mean(0)
                            r.update({label+'_'+f:z for f,z in zip(['ADE','FDE','MR'],x)})
                    error.append(r)
    table('groups',groups)
    table('coverage',coverage)
    table('threshold_curve',curve)
    table('forecast_errors',error)


def rows(key): return list(csv.DictReader(open(D/(key+'.csv'))))


def finish():
    m={r['model']:r for r in rows('motion_metrics')}
    for k in MAIN:
        for kind in ['det','track','map','plan']:
            src=aliases(kind)[k]
            z=read(W/(kind+'_'+src)/'result.json')
            assert z['sha256']==read(D/'forward.json')['hashes'][k]['det' if kind=='track' else kind]
            m[k].update({u.split('/')[-1]:v for u,v in z['metrics'].items()})
    table('metrics',[m[k] for k in MAIN])
    g=rows('groups')
    def count(k,key,group='all'):
        return sum(int(r[key]) for r in g if r['model']==k and r['group']==group)
    p={(r['pair'],r['seed']):r for r in rows('paired') if r['cls']=='macro'}
    gain=lambda pair,s:float(p[pair,s]['delta'])
    gate={}
    gate['F-M']=all(float(p['F-M',s]['lo'])>0 and gain('F-M',s)>0 for s in '01') and sum(gain('F-M',s) for s in '01')>=.002
    gate['F-C_I']=all(gain(q,s)>0 for q in ['F-C','F-I'] for s in '01')
    gate['absolute']=sum(gain('F-A',s) for s in '01')>=.006 and all(gain('F-R',s)>0 for s in '01')
    for key in ('car_EPA','pedestrian_EPA','NDS','mAP','amota'):
        gate[key]=all(float(m['F'+s][key])>=float(m['A0'][key])-.002 for s in '01')
    gate['recovered']=all(count('F'+s,'gained_epa')>count(k+s,'gained_epa') for s in '01' for k in 'MI')
    gate['destruction']=all(gain(k+'-F',s)<0 and count(k+s,'all_hits','source')<count('F'+s,'all_hits','source')
                            for k in ['shuffle','rotate'] for s in '01')
    write('decision',dict(criteria=gate,supported=all(gate.values())))


if __name__=='__main__':
    import sys
    for key in sys.argv[1:]: globals()[key]()
