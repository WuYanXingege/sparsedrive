"""Structural equality of scoring paths, supplemented with manual inspection of differences."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import BASE, WORK, RUNTIME, PLUGIN, save, digest
import ast
import difflib


def compare():
    audit={}
    changes=[]
    pairs=[('nuscenes_3d_dataset.py','nuscenes_3d_dataset_roboAD.py'),
           ('evaluation/planning/planning_eval.py','evaluation/planning/planning_eval_roboAD.py')]
    pairs += [(f,f) for f in ('evaluation/motion/motion_utils.py','evaluation/motion/motion_eval_uniad.py',
                              'evaluation/map/AP.py','evaluation/map/distance.py','evaluation/map/vector_eval.py',
                              'utils.py','pipelines/augment.py','pipelines/loading.py','pipelines/transform.py',
                              'pipelines/vectorize.py')]
    for a,b in pairs:
        left=BASE/PLUGIN/'datasets'/a
        right=RUNTIME/PLUGIN/'datasets'/b
        def normalized(p):
            return ast.parse(p.read_text().replace('NuScenes3DDataset_roboAD','NuScenes3DDataset')
                             .replace('planning_eval_roboAD','planning_eval'))
        def funcs(tree):
            return {item.name:ast.dump(item,include_attributes=False) for item in ast.walk(tree)
                    if isinstance(item,ast.FunctionDef)}
        x,y=normalized(left),normalized(right)
        d,e=funcs(x),funcs(y)
        audit[b]=dict(sparsedrive_sha256=digest(left),runtime_sha256=digest(right),
            ast_equal=ast.dump(x)==ast.dump(y),different_functions=[k for k in sorted(d.keys()|e.keys()) if d.get(k)!=e.get(k)])
        if not audit[b]['ast_equal']:
            changes.extend(difflib.unified_diff(ast.unparse(x).splitlines(True),ast.unparse(y).splitlines(True),a,b,n=1))
        print(b,audit[b]['ast_equal'],audit[b]['different_functions'])
    save(WORK/'formula_audit.json',audit)
    (WORK/'formula.diff').write_text(''.join(changes))


if __name__=='__main__':
    compare()
