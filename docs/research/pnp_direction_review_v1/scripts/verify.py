import csv,json,hashlib,re,subprocess
from pathlib import Path as P
import numpy as np
import review_checks as rc
def obj(p):return json.loads(P(p).read_text())
def rows(p):return rc.read(P(p))
a=obj('coverage_check.json')
s=rows('scene_d0.csv')
logs=[r['log_token'] for r in s]
assert len(set(logs))==len(s)==40 and logs==sorted(logs)
assert sum(int(r['n'])==0 for r in s)==7
for bad in [s[:-1]+[s[0]], [dict(r,sum_risk_f=1) for r in s], [dict(r,lost_f=2000) for r in s]]:
 try:rc.paired(bad,logs)
 except ValueError:pass
 else:raise AssertionError
for v in [0,0.1]:
 t=rc.paired([dict(r,sum_risk_c=v*float(r['sum_risk_f'])) for r in s],logs)
 assert t['matched_reference']['risk']['q']['point'] is None
for k,m in zip('BCDF',[753,767,752,756]):
 x=a['arms'][k]
 assert m==x['miss']==743+x['lost']-x['recover']
 assert abs(x['MR']*100-100*m/1193)<1e-9
assert np.isclose(a['original_ratio_or_m']['Delta']['point']*100,-400/1193)
assert a['original_ratio_or_m']['Delta']['percentile95'][1]<.01
assert sum(sum(t.values()) for t in a['C_rows_F_cols'].values())==1193
assert sum(float(r['sum_risk_f']) for r in s)<sum(float(r['sum_risk_c']) for r in s)
assert np.isclose(a['matched_reference']['risk']['benefit_F_pp']['point'],-.05051767135)
assert a['matched_reference']['recovered']['benefit_F_pp']['bootstrap_valid']==4999
assert next(r for r in s if r['log_token']==a['largest_A'])['n']=='42'
assert len([x for x in rows('support.csv') if x['stream']=='old' and x['group']=='short' and x['miss']=='183'])==1
rc.historical(P('historical'))
for p in P('historical').glob('*.csv'):
 assert p.read_bytes()==subprocess.check_output(['git','-C','../SceneCoverage','show','acd78a5:docs/research/pnp_dynamic_motion_v1/'+p.name])
assert P('historical/per_log.csv').read_bytes()!=P('scene_d0.csv').read_bytes()
def metrics(e):
 w=np.array([.4,.6])
 return (w@e.min(1),(w@e).min())
e=np.array([[0.,4],[0.,5]])
j=e.copy();j[1]=j[1,::-1]
assert metrics(e)==metrics(e[:,::-1]) and metrics(e)[0]==metrics(j)[0]<metrics(j)[1]
assert metrics(j)==metrics(j[:,::-1])
assert obj('nearby.json')['incomplete_evaluable']['joint_miss'] is None
for f in ['papers.csv','baselines.csv','evidence.csv','decision_matrix.csv']:
 for r in rows(f):
  assert None not in r and all(r.values())
  if 'url' in r:assert r['url'].startswith('https://')
for p in P('.').glob('*.md'):
 for t in re.findall(r'\]\(([^)]+)\)',p.read_text()):
  assert t.startswith('https://') or P(t).exists(),t
assert len(rows('evidence.csv'))==24 and len(rows('papers.csv'))==24
if P('before.txt').exists():assert P('before.txt').read_bytes()==P('after.txt').read_bytes()
print('PASS independent checks: historical isolation, pairs, empty logs, transitions, ratios, signs, joint permutation, files, worktrees')
