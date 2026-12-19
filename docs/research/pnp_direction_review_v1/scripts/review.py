import csv,json,pickle,hashlib,resource,itertools
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import review_checks as rc
def write(path,d):
 Path(path).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item()))
def table(path,r):
 with open(path,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for x in r for k in x)),lineterminator='\n');w.writeheader();w.writerows(r)
def load(p):return json.loads(p.read_text())
def blob(p,h):
 assert p.stat().st_size<40*2**20
 x=p.read_bytes()
 assert hashlib.sha256(x).hexdigest()==h,p
 return pickle.loads(x)
D=Path('../SceneCoverage/docs/research')
S=D/'pnp_scene_coverage_v1';H=D/'pnp_dynamic_motion_v1'
root=Path.home()
ds=root/S.name;dh=root/H.name
roles=load(D/'facs_pnp_v1_1/split_manifest.json')
ls={r:{s['log'] for s in roles if s['role']==r} for r in ['train','cal','val']}
assert len(set.union(*ls.values()))==67
scenes=[s for s in roles if s['role']=='train']
seq={s['name']:s['sample_tokens'] for s in load(D/'pnp_expanded_training_v1/dataset_manifest.json')['splits']['train']['scenes'] if s['log_token'] in ls['train']}
fold={r['log_token']:int(r['fold']) for r in rc.read(S/'folds_D.csv')}
assert set(fold)==ls['train'] and (S/'folds_D.csv').read_bytes()==Path('historical/folds_D.csv').read_bytes()
logs=sorted(fold)
manifest=rc.read(S/'train_manifest.csv')
assert len(manifest)==20
for i in range(5):
 rows=[r for r in manifest if int(r['fold'])==i]
 assert len(rows)==4 and set(x['arm'] for x in rows)==set('BCDF') and len({r['init'] for r in rows})==1
 usable=[t for s in scenes if fold[s['log']]!=i for t in seq[s['scene']]]
 rng=np.random.default_rng(int(hashlib.sha256(f'2035:{i}:data'.encode()).hexdigest()[:8],16))
 order=np.concatenate([rng.permutation(len(usable)) for _ in range(8)])[:20160]
 h=hashlib.sha256(''.join(usable[j] for j in order).encode()).hexdigest()
 assert all(x['sequence']==h and x['updates']=='420' and x['seed']=='0' and x['params']=='107032' for x in rows)
a=blob(ds/'dev.pkl',load(S/'export.json')['cohort'])
b=blob(dh/'cohort.pkl',load(H/'export.json')['cohort'])
def index(z):
 assert len(set(zip(z['t'],z['id'])))==len(set(zip(z['t'],z['j'])))==len(z['i'])
 m=defaultdict(list)
 for j,t in enumerate(z['t']):m[t].append(j)
 return m
I,J=index(a),index(b)
def fast(z):return (z['cls']==0)&(z['speed']>=5)
y={'A0':a['y'],**{k:np.empty_like(a['y']) for k in list('BCDF')+['I1_'+str(i) for i in range(1,6)]+['I2_plus','I2_minus']}}
meta=load(S/'oof0.json');old=load(H/'oof0.json')
assert set(meta)==set(old)==set(seq) and len(meta)==89
def groups(x):
 near=np.linalg.norm(x[:,None]-x[None],axis=-1)<=10
 unseen=set(range(len(x)))
 while unseen:
  group={unseen.pop()};changed=True
  while changed:
   new=set(np.flatnonzero(near[list(group)].any(0)))&unseen
   changed=bool(new);group.update(new);unseen-=new
  if len(group)>1:yield sorted(group)
instances={};seen=set();stats=Counter();clusters=[];hist={};now={};cross=Counter()
for s in scenes:
 sc=s['scene'];log=s['log']
 pr=ds/(sc+'.json')
 assert hashlib.sha256(pr.read_bytes()).hexdigest()==load(S/'export.json')['files'][sc]
 assert load(pr)['files']['A']==meta[sc]['src']
 e=blob(ds/(sc+'.E.pkl'),load(pr)['files']['E'])
 x=blob(ds/('oof0-'+sc+'.pkl'),meta[sc]['sha'])
 o=blob(dh/('oof0-'+sc+'.pkl'),old[sc]['sha'])
 assert old[sc]['fold']==fold[log] and all(v['sha'] in meta[sc]['signature'] for v in manifest if int(v['fold'])==fold[log])
 for z,ix,frames,output in [(a,I,x,now),(b,J,o,hist)]:
  tracks={};assoc={};prior={};first={}
  for n,(t,row) in enumerate(zip(seq[sc],frames,strict=True)):
   assert row['t']==t
   u=np.array(ix[t],int);j=np.searchsorted(row['keep'],z['j'][u])
   assert np.array_equal(row['keep'][j],z['j'][u]) and np.all(z['fold'][u]==fold[log]) and (z['log'][u]==log).all()
   box=row['b']['boxes_3d'];ids=row['b']['instance_ids'];cls=row['b']['labels_3d']
   assert len(set(ids))==len(ids) and (row['b']['scores_3d']>=.2).all()
   sel=np.flatnonzero(np.isin(cls,[0,8]))
   graph=[sel[g] for g in groups(box[sel,:2])] if z is a else []
   for v in ids:first.setdefault(v,n)
   depth={v:min(tracks.get(v,(-2,0))[1]+1,3) if tracks.get(v,(-2,0))[0]==n-1 else 0 for v in ids}
   if z is a:
    assert t not in seen;seen.add(t)
    for k in y:
     if k!='A0':
      assert row['y'][k].shape==(len(ids),6,12,2) and np.isfinite(row['y'][k]).all()
      y[k][u]=row['y'][k][j]
    ev=e[n];match={v:i for i,v in enumerate(ev['j'])}
    assert len(match)==len(ev['j'])==len(set(ev['g']))
    assert {row['keep'][p] for p in sel if row['keep'][p] in match and ev['mask'][match[row['keep'][p]]].all()}==set(z['j'][u])
    assert all(np.array_equal(ev['gt'][match[z['j'][h]]],z['gt'][h]) for h in u)
    assert all(ev['g'][match[z['j'][h]]]==z['g'][h] and instances.setdefault(ev['id'][match[z['j'][h]]],z['id'][h])==z['id'][h] for h in u)
    assert np.array_equal(cls[j],z['cls'][u])
    ixmap=dict(zip(j,u))
    for g in graph:
     xx=box[g,:2];paired=[ixmap[l] for l in g if l in ixmap]
     matched=sum(row['keep'][l] in match for l in g)
     clusters.append((log,len(g),np.linalg.norm(xx[:,None]-xx[None],axis=-1).max(),n>=3 and any(depth[ids[l]]<3 for l in g),len(paired),matched,n<3,paired,t))
    stats.update(nodes=len(sel),unmatched=sum(row['keep'][l] not in match for l in sel),paired=len(j),first=int(n<3),zero=int(not len(sel)))
   else:assert np.array_equal(row['y']['A0'][j],z['y'][u])
   for l,h in zip(j,u):
    v=ids[l];identity=ev['id'][match[row['keep'][l]]] if z is a else z['id'][h];q=int(z['q'][h]) if z is b else depth[v]
    recent=tracks.get(v); prev=prior.get(identity)
    changed=prev is not None and prev[1]!=v
    clash=v in assoc and assoc[v]!=identity
    flags=(n<3,n-first[v]<3 and q<3,q<3 and recent is not None and recent[0]!=n-1,q==3)
    reason=('boundary' if n<3 else 'firstID' if flags[1] else 'interrupted' if q<3 and n-first[v]>=3 else 'continuous' if q==3 else 'unknown')
    if z is b and fast(z)[h]:cross[str(tuple(map(int,(n<3,n-first[v]<3,q<3,q==3))))]+=1
    output[h]=(reason,float(np.linalg.norm(box[l,:2])),changed,clash,prev is not None and prev[0]<n-1,q)
    prior[identity]=(n,v);assoc[v]=identity
   if z is a:
    for p in sel:
     if row['keep'][p] in match:
      g=ev['id'][match[row['keep'][p]]];prior[g]=(n,ids[p]);assoc[ids[p]]=g
   tracks.update({v:(n,depth[v]) for v in ids})
assert len(instances)==len(set(instances.values()))
assert len(seen)==3594 and len(now)==len(a['i']) and len(hist)==len(b['i'])
for rec in rc.read(Path('historical/per_log.csv')):
 if rec['model']=='A0' and rec['cls']=='car' and rec['group'] in ('fast','eligible'):
  v=fast(b)&(b['log']==rec['log'])
  if rec['group']=='eligible':v&=b['q']>=2
  assert (v.sum(),b['miss'][v].sum())==(int(rec['n']),float(rec['miss']))
def met(y):
 d=np.linalg.norm(y.astype(float)-a['gt'][:,None],axis=-1)
 r=d.max(2).min(1);e=d[:,:,-1].min(1)
 return r>2,r,e,d.mean(2).min(1)
M={k:met(v) for k,v in y.items()}
f=fast(a);u=M['A0'][0];assert np.array_equal(u,a['miss'])
marks={}
R={}
for k,(m,r,e,d) in M.items():
 marks[k]=np.where(m,np.where(u,'both_miss','lost'),np.where(u,'recover','keep'))
 R[k]=(~u)*np.maximum(r-2,0)+.5*np.maximum(e-a['fde'],0)
records=rc.read(S/'per_log0.csv')
out=[]
for l in logs:
 z=(a['log']==l)&f
 row=dict(log_token=l,n=int(z.sum()),miss_a0=int(u[z].sum()))
 for k in y:
  oldrow,=[x for x in records if x['log']==l and x['model']==k]
  assert int(oldrow['n'])==z.sum() and int(oldrow['miss'])==M[k][0][z].sum()
  assert abs(R[k][z].sum()-float(oldrow['risk']))<1e-9
  for action in ['recover','lost']:
   n=int(sum(marks[k][z]==action))
   assert n==int(oldrow[action])
   if k in 'CF':row[action+'_'+k.lower()]=n
  if k in 'CF':row['sum_risk_'+k.lower()]=R[k][z].sum()
 out.append({key:row[key] for key in ['log_token']+rc.FIELDS})
table('scene_d0.csv',out)
assert sum(x['n']==0 for x in out)==7
ans=rc.paired(out,logs)
for key,res in ans['matched_reference'].items():
 p=res['q']['point']
 res.update(expected_miss=743+24*p,expected_MR_pct=100*(743+24*p)/1193,expected_Risk=p*R['C'][f].mean(),stable=res['benefit_F_pp']['bootstrap_valid']>=4750)
w=rc.weights(40)
def draw(v,z=f):return (w@np.array([v[z&(a['log']==l)].sum() for l in logs]))/(w@np.array([sum(z&(a['log']==l)) for l in logs]))
mr={k:draw(v[0]) for k,v in M.items()}
diff=dict(Delta=mr['D']-mr['F'],A=mr['A0']-mr['F'],G=mr['C']-mr['F'],Pg=draw(R['C']-R['F']),M=np.mean([mr['I1_'+str(i)] for i in range(1,6)],axis=0)-mr['F'],V=(mr['I2_plus']+mr['I2_minus'])/2-mr['F'],ade_A0=draw(M['F'][3]-M['A0'][3]),fde_A0=draw(M['F'][2]-M['A0'][2]),MR_pedestrian=draw(M['F'][0].astype(float)-u,a['cls']==8))
diff['J']=diff['Delta']-(mr['B']-mr['C'])
for x in rc.read(S/'ci_0.csv'):
 if x['metric'] in diff:
  d=rc.package(diff[x['metric']])
  np.testing.assert_allclose([d['point'],*d['percentile95'],*d['loo_range']],[float(x[k]) for k in ('point','lo','hi','loo_min','loo_max')],rtol=0,atol=1e-10)
ans['original_ratio_or_m']={k:rc.package(v) for k,v in diff.items()}
ans['arms']={k:dict(Counter(marks[k][f]),miss=int(M[k][0][f].sum()),MR=mr[k][0],risk=R[k][f].mean()) for k in 'BCDF'}
for k,x in ans['arms'].items():assert x['miss']==743-x['recover']+x['lost']
ans['C_rows_F_cols']={v:dict(Counter(marks['F'][f&(marks['C']==v)])) for v in set(marks['C'][f])}
ans['scope']='D0 only, 19107 full paired forecasts, 1193 fast cars. Post hoc fleet-level expectations. No perturbation equivalence or deployment interpretation.'
ans['roles']={k:[len(v),sum(s['role']==k for s in roles),sum(s['frames'] for s in roles if s['role']==k)] for k,v in ls.items()}
ans['largest_A']=logs[np.argmax(abs(diff['A'][5001:]-diff['A'][0]))]
native=load(S/'native_base.json')['A0']
ans['native']={}
for c in ('car','pedestrian'):
 t=sum((Counter(v) for v in native['logs'][c].values()),Counter())
 assert [t['hit'],t['fp'],t['gt']]==native['counts'][c] and t['tp']+t['fp']==t['output']
 ans['native'][c]=dict(t,gt_unmatched=t['gt']-t['tp'])
for name in ('A0','B','C','D','F'):
 t=load(S/'native0.json')[name]
 ans['native'][name]=np.mean([(h-.5*fp)/gt for h,fp,gt in t['counts'].values()])
ans['limitations']=['post hoc uniform whole-set adoption, not coordinate mixing', 'not equal perturbation', 'fixed stream only; no retraining uncertainty', 'invalid numerator ratio or zero denominator excluded, not clipped']
ans['bootstrap']={'unit': 'log_token', 'draws': 5000, 'seed': 20261217, 'logs': 40, 'empty': 7}
write('coverage_check.json',ans)
support=[]
def sub(z,key,mask):
 n=mask.sum();l=Counter(z['log'][mask]);m=z['miss'][mask].sum()
 support.append(dict(stream='old' if z is b else 'D0',group=key,n=n,miss=m,MR=m/n if n else 'NA',failure_share=m/743 if np.all(~mask|fast(z)) else 'NA',ids=len(set(z['id'][mask])),frames=len(set(z['t'][mask])),logs=len(l),max_share=max(l.values())/n if n else 'NA',freq=n/1193 if np.all(~mask|fast(z)) else 'NA'))
for z,res in [(b,hist),(a,now)]:
 mask=fast(z)
 sub(z,'fast',mask)
 for reason in ['boundary','firstID','interrupted','continuous','unknown']:
  sub(z,reason,mask&np.array([res[i][0]==reason for i in range(len(mask))]))
 for k,field in [(2,'paired_id_change'),(3,'id_conflict'),(4,'paired_gap')]:
  sub(z,field,mask&np.array([res[i][k] for i in range(len(mask))]))
 if z is b:
  cells=defaultdict(list)
  for i in np.flatnonzero(mask):cells[z['log'][i],np.digitize(res[i][1],[15,30]),z['speed'][i]>=10].append(i)
  both=[v for v in cells.values() if len(set(z['q'][v]>=2))==2]
  overlap=np.isin(np.arange(len(mask)),sum(both,[]))
  for q in range(4):
   sub(z,'q'+str(q),mask&(z['q']==q))
   assert (support[-1]['n'],support[-1]['miss'])==[(121,106),(102,77),(87,66),(883,494)][q]
  for group,v in [('short',z['q']<2),('long',z['q']>=2)]:
   sub(z,group,mask&v);sub(z,group+'_common',mask&v&overlap)
  def gap(i):
   short=z['q'][i]<2
   return z['miss'][i][short].mean()-z['miss'][i][~short].mean()
  den=np.array([sum(len(i) for i in both if z["log"][i[0]]==l) for l in logs])
  num=np.array([sum(len(i)*gap(i) for i in both if z["log"][i[0]]==l) for l in logs])
  write('overlap.json',dict(stratified=rc.package(100*rc.div(w@num,w@den)),cells=len(cells),common=len(both),n=int(sum(overlap)),removed=int(sum(mask&~overlap)),gap_pp=100*np.average(list(map(gap,both)),weights=list(map(len,both))),cross=cross))
 else:
  for c in (0,8):sub(z,str(c)+'_all',z['cls']==c)
  sub(z,'continuous_and_id_conflict',mask&np.array([v[0]=='continuous' and v[3] for _,v in sorted(res.items())]))
table('support.csv',support)
def cluster(g):
 if not g:return dict(count=0)
 counts=Counter(x[0] for x in g);idx=list(itertools.chain.from_iterable(x[7] for x in g))
 return dict(count=len(g),logs=len(counts),max_share=max(counts.values())/len(g),windows=len(set(x[8] for x in g)),members=sum(x[1] for x in g),size=dict(Counter(x[1] for x in g)),diameter_quantiles=np.percentile([x[2] for x in g],[50,95,100]).tolist(),eligible_groups=sum(x[4]>=2 for x in g),missing_proxy=sum(x[3] for x in g),unpaired=sum(x[1]-x[5] for x in g),partial_or_zero=sum(x[5]-x[4] for x in g),full=len(idx),ids=len(set(a['id'][idx])),marginal_miss=int(u[idx].sum()),joint_miss=None)
write('nearby.json',dict(counts=stats,all=cluster(clusters),after_boundary=cluster([x for x in clusters if not x[6]]),incomplete=cluster([x for x in clusters if x[3]]),incomplete_evaluable=cluster([x for x in clusters if x[3] and x[4]>=2]),repeated_predicted_ID=0))
print('rss_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
