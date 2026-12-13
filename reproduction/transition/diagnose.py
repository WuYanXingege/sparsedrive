"""Read-only diagnostics. No model construction, model forwarding or native scoring."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import LOCAL, WORK, save, digest, SHA
import ast
import json
import pickle
import runpy
import numpy as np
import torch


def literal(node):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict' and not node.args:
        return {item.arg:literal(item.value) for item in node.keywords}
    if isinstance(node,(ast.List,ast.Tuple)):
        return [literal(x) for x in node.elts]
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="dict" and len(node.args)==1:
        return literal(node.args[0])
    if isinstance(node,ast.Dict):
        return {literal(k):literal(v) for k,v in zip(node.keys,node.values)}
    try:
        return ast.literal_eval(node)
    except ValueError:
        return ast.unparse(node)


def config():
    p=LOCAL/'iter_29300.pth'
    assert digest(p)==SHA
    x=torch.load(p,map_location='cpu',weights_only=True)
    keys=('model','test_pipeline','fut_ts','ego_fut_ts','fut_mode','ego_fut_mode','class_names','img_norm_cfg','input_shape')
    previous={a.targets[0].id:literal(a.value) for a in ast.parse(x['meta']['config']).body
              if isinstance(a,ast.Assign) and a.targets[0].id in keys}
    actual=runpy.run_path(str(WORK/'S1/resolved_config.py'))
    diff={}
    def compare(k,a,b):
        if isinstance(a,dict) and isinstance(b,dict):
            for child in sorted(a.keys()|b.keys()):
                compare(k+'.'+str(child),a.get(child),b.get(child))
        elif isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)) and len(a)==len(b):
            for i,(v,w) in enumerate(zip(a,b)):
                compare(k+'.'+str(i),v,w)
        elif a!=b:
            diff[k]=[a,b]
    for k in keys:
        compare(k,previous[k],actual[k])
    return dict(config_fields=keys,checkpoint_vs_inference=diff,
                lstm_keys=[k for k in x['state_dict'] if 'lstm' in k.lower()])


def summary(split):
    data=json.loads((WORK/split/'data.json').read_text())
    starts={b['start'] for b in data['blocks']}
    pred=json.loads((WORK/split/'inference.json').read_text())['prediction']
    assert digest(pred['path'])==pred['sha256']
    with open(pred['path'],'rb') as f:
        rows=pickle.load(f)
    counts=[]
    held=total=0
    for i,r in enumerate(rows):
        a=r['img_bbox']
        scores=a['scores_3d'].numpy()
        ids=a['instance_ids'].numpy()
        assert len(set(ids))==len(ids)
        confident=scores>=0.2
        counts.append([max(scores),sum(confident),sum(a['cls_scores'].numpy()>=0.2)])
        if i not in starts:
            total+=int(sum(confident))
            held+=int(np.isin(ids[confident],last).sum())
        last=ids[confident]
    return dict(median_top_score=float(np.median(np.array(counts)[:,0])),
                mean_per_frame_score_ge_02=float(np.mean(np.array(counts)[:,1])),
                mean_per_frame_cls_score_ge_02=float(np.mean(np.array(counts)[:,2])),
                noninitial_score_ge_02=total,also_in_previous_frame_above_threshold=held)


if __name__=='__main__':
    results=config()
    print(results)
    for split in ('S1','H1'):
        results[split]=summary(split)
        print(split,results[split])
    save(WORK/'diagnosis.json',results)
