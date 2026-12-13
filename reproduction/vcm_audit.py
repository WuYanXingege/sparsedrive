"""Offline checks on saved prediction records. No network forward."""
from reproduction.vcm_report import *
import torch


class CpuUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module,name)==('torch.storage','_load_from_bytes'):
            import io
            return lambda b: torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
        return super().find_class(module,name)


def audit():
    manifest=read(DOC/'experiment_manifest.json')
    audit={}
    for name,result in manifest['evaluations'].items():
        path=Path(result['artifacts'][0]['path'])
        assert asset(path)['sha256']==result['sha256']
        with path.open('rb') as f:
            rows,records=CpuUnpickler(f).load()
        assert len(rows)==result['frames']
        scene=read(path.parent/'scene.json')
        assert scene['scene_count']==19
        assert all(len(set(r['img_bbox']['instance_ids'].tolist()))==300 for r in rows)
        if not records:
            continue
        assert len(records)==len(rows)
        hist=np.zeros((10,10),dtype=int)
        selected=np.zeros(10,dtype=int)
        initial={e['frame_index'] for e in scene['events']}
        for i,(ids,mask,s) in enumerate(records):
            assert len(set(ids))==128 and ids.min()>=0
            if i in initial:
                assert not s and not mask.any()
                continue
            assert all(np.isfinite(x).all() for x in s.values())
            assert max(s['error'])<=1e-4
            np.add.at(hist,(s['coarse'][mask],s['final'][mask]),1)
            np.add.at(selected,s['coarse'],1)
        audit[name]=dict(active_coarse_to_final=hist.tolist(),coarse_selected_after_first=selected.tolist())
    write_json(DOC/'mode_alignment.json',audit)
    test=read(DOC/'visual_projection_audit.json')[0]
    keep=[]
    for camera,(x,y,z,_) in enumerate(test['projection']):
        if z>0 and 0<=x/z<704 and 0<=y/z<256:
            keep.append(dict(camera=camera,pixel=[x/z,y/z],grid=[2*x/z/704-1,2*y/z/256-1]))
    assert keep
    test['in_view']=keep
    write_json(DOC/'visual_projection_audit.json',[test])


if __name__=='__main__':
    audit()
