from reproduction.facs_match import *
def audit(k):
    by=defaultdict(Counter);gap=defaultdict(Counter)
    tested=0
    for sc,block in blocks(k):
        role=sc['role']
        for a,(t,p,ys) in zip(block,get(W/(k+'_labels')/(sc['scene']+'.pkl')),strict=True):
            assert t==a['t']
            s=a['scores_3d'];labels=a['labels_3d']
            for b,y in enumerate(ys):
                n=len(y['act']);d=y['delta'];h=d[:,1];f=d[:,2];u=h-.5*f
                pos=(h>0)&(f<=0)
                fp_only=(u>0).any() and not ((u>0)&(h>0)).any()
                feasible=np.where(f<=0,u,-np.inf)
                best=feasible.argmax() if n and feasible.max()>0 else -1
                val=Counter(frames=1,GT=y['ng'],active=int(n>0),actions=n,H_nonzero=(h!=0).sum(),FP_nonzero=(f!=0).sum(),
                    identity_fail=(d[:,0]!=-f).sum(),any_gain=int((h>0).any()),safe_gain=int(pos.any()),
                    fp_only=int(fp_only),no_utility=int(not (u>0).any()),positive_actions=(u>0).sum(),
                    safe_actions=pos.sum(),zero=((h==0)&(f==0)).sum(),T=y['count'][0],H=y['count'][1],FP=y['count'][2],
                    oracle_H=h[best] if best>=0 else 0,oracle_FP=f[best] if best>=0 else 0,
                    global_upper=max(u.max(initial=0),0),full=(y['future']==12).sum())
                missing=(y['future']>0)&~y['seen']
                val['missing']=missing.sum()
                for j,name in enumerate(['outside900','outside300','K0','outside_window','no_recovery','unsafe','safe']):
                    val[name]=((y['status']==j)&missing).sum()
                for j,v in enumerate(y['support']):val['cross_'+str(j)]=(v&missing).sum()
                for j in np.flatnonzero(cls(np.arange(10))==b):
                    val['K0_'+str(j)]=int(not ((labels==j)&(s>=.2)).any())
                for key in ('all',sc['log']):by[role,C[b],key].update(val)
                if n:
                    dif=s[y['act'][:,1]]-s[y['act'][:,0]]
                    for j,mask in enumerate(np.digitize(dif,[.025,.05,.1,.2,.4])==np.arange(6)[:,None]):
                        gap[role,C[b],j].update(n=mask.sum(),H=h[mask].sum(),FP=f[mask].sum(),positive=(u[mask]>0).sum())
                    if int(t[:6],16)%41==0:
                        from reproduction.fgd_audit import assign
                        from nuscenes.eval.common.data_classes import EvalBoxes
                        if not tested:gt=get(W/(k+'_labels/gt.pkl'))[0]
                        import copy
                        for ix in [-1,int(t[:6],16)%n]:
                            score=s if ix<0 else swap(s,y['act'][ix])
                            pr=EvalBoxes();gg=EvalBoxes()
                            gg.add_boxes(t,gt[t])
                            ps=[copy.copy(z) for z in p if score[z.row]>=.2]
                            for z in ps:z.detection_score=float(score[z.row])
                            pr.add_boxes(t,ps)
                            events,counts2=assign(gg,pr,C[b])
                            m=match(y['near'],restore(y,'end'),score)
                            assert np.array_equal(counts(m),y['count']+(0 if ix<0 else d[ix]))
                            assert m[2]==counts2['fp'] and m[3]==counts2['duplicate']
                            for g,uid in enumerate(y['uid']):
                                assert (m[0].get(g,-1),m[1].get(g,-1))==(events[uid]['center'],events[uid]['hit'])
                            tested+=1
    rows=[]
    for (role,c,l),r in by.items():
        rows.append(dict(role=role,cls=c,log=l,**r,
            density=r['positive_actions']/max(r['actions'],1),oracle_EPA=(r['oracle_H']-.5*r['oracle_FP'])/r['GT'] if r['GT'] else None,
            **{a+'_rate':r[a]/r['frames'] for a in ['any_gain','safe_gain','fp_only','no_utility','active']}))
        if l=='all':print(rows[-1])
    table(k+'_space',rows)
    table(k+'_gaps',[dict(role=r,cls=c,bin=j,**v) for (r,c,j),v in gap.items()])
    m=read(D/(k+'_parity.json'));m['independent_checks']=tested;save(D/(k+'_parity.json'),m)
if __name__=='__main__':audit(sys.argv[1])
