from reproduction.vcm_train import *
from reproduction.vcm import transport

@torch.no_grad()
def check():
    set_random_seed(0,deterministic=True)
    cfg=Config.fromfile(CFG)
    cfg.data.test.pop('samples_per_gpu',None)
    ds=build_dataset(cfg.data.test)
    models=[build(cfg,x).eval() for x in 'AIJ']
    resets=[SceneReset(m,ds) for m in models]
    rows=[]
    from projects.mmdet3d_plugin.models import blocks
    native=blocks.DAF
    def replay(*args):
        inputs,value=tape.pop(0)
        assert all(torch.equal(x,y) for x,y in zip(args,inputs))
        return value
    def record(*args):
        value=native(*args)
        saved.append((args,value))
        return value
    for i in (0,1,41):
        batch=next(iter(torch.utils.data.DataLoader([ds[i]],collate_fn=build_dataloader(ds,1,0,dist=False,shuffle=False).collate_fn)))
        data=scatter(batch,[0])[0]
        outputs=[]
        saved=[]
        for m,r in zip(models,resets):
            if r.previous_scene!=r.identify(batch)[1] and hasattr(m,'vcm'):
                m.vcm.history.clear()
            r.prepare(batch)
            blocks.DAF=replay if outputs else record
            tape=saved.copy()
            y=m(**data)[0]['img_bbox']
            if hasattr(m,'vcm'):
                v=m.vcm
                assert len(v.history)==(2 if i==1 else 1)
                if i==1:
                    assert not v.dm.any() and not v.delta.any()
                    assert v.stats['offset_std'].mean()>0
                else:
                    assert not v.active.any()
            outputs.append(y)
        keys=('scores_3d','trajs_3d','planning','final_planning','boxes_3d')
        rows.append([{k:float((out[k]-outputs[0][k]).abs().mean()) for k in keys} for out in outputs[1:]])
    print(rows)
    assert not any(v for row in rows for x in row for v in x.values())
    save(DOC/'replay.json',rows)

if __name__=='__main__':
    check()
