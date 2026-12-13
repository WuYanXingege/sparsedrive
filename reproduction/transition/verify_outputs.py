"""Check scene isolation and final trajectory provenance on saved outputs only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import WORK, save, digest
import json
import pickle
import numpy as np


def verify(split):
    folder=WORK/split
    data=json.loads((folder/'data.json').read_text())
    a=json.loads((folder/'inference.json').read_text())
    assert a['prediction']['sha256']==digest(a['prediction']['path'])
    assert data['infos_sha256']==digest(data['infos'])
    with open(a['prediction']['path'],'rb') as f:
        rows=pickle.load(f)
    with open(data['infos'],'rb') as f:
        info={i['token']:i for i in pickle.load(f)['infos']}
    starts={x['start'] for x in data['blocks']}
    valid=matched=0
    assert len(rows)==len(data['tokens'])
    for i,(token,row) in enumerate(zip(data['tokens'],rows)):
        x=row['img_bbox']
        h=info[token]
        cmd=int(h['gt_ego_fut_cmd'].argmax())
        valid+=int(h['gt_ego_fut_masks'].all())
        matched+=int(any(np.array_equal(t,x['final_planning']) for t in x['planning'][cmd]))
        for k in ('anchor_queue','ego_anchor_queue'):
            assert (x[k].shape[1]==1)==(i in starts)
    assert matched==len(rows)
    print(split,'all final plans found among decoded candidates under input command',matched,valid)
    return dict(eligible_planning_frames=valid,final_plan_in_command_candidates=matched,
                singleton_queue_exactly_on_scene_starts=len(starts))


if __name__=='__main__':
    save(WORK/'decoded.json',{s:verify(s) for s in ('scene','S1','H1')})
