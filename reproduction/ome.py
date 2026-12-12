"""OME V1. Read the actual queue once. No cached feature or trajectory feedback."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.gdc import GDC, mlp
from reproduction.gdc_geometry import A0, read, write_json
from reproduction.checkpoints import sha256

WORK = Path('work_dirs/ome_pnp_v1')
DOC = Path('docs/research/ome_pnp_v1')
BASE = '871cec25d34dc4fb252eb5a014be7ec20951a91d'


def frozen_r(seed):
    asset = read('docs/research/gdc_pnp_v1/experiment_manifest.json')['training'][str(seed)]['checkpoints']['R']
    assert sha256(asset['path']) == asset['sha256']
    ck = torch.load(asset['path'], map_location='cpu', weights_only=False)
    assert (ck['a0'], ck['seed'], ck['arm'], ck['micro']) == (A0, seed, 'R', 20160)
    model = GDC()
    model.load_state_dict(ck['adapter'], strict=True)
    return model.cuda().eval().requires_grad_(False), asset


class QueueReader:
    """One batch, native resets, timestamps in double precision seconds."""
    def __init__(self, queue):
        self.frames = []
        self.count = 0
        self.resets = 0
        assert queue.queue_length == 4
        get = queue.get
        reset = queue.reset

        def clear():
            self.frames.clear()
            return reset()

        def capture(det, maps, metas, bs, mask, handler):
            assert bs == 1 and handler is not None
            out = get(det, maps, metas, bs, mask, handler)
            self.count += 1
            a = out[3][:, :-1].detach()
            invalid = out[4][:, :-1].detach()
            n = a.size(2)
            assert n == len(queue.anchor_queue) == min(4, len(self.frames)+1)
            meta = metas['img_metas'][0]
            stamp = float(meta['timestamp'])
            scene = meta['scene_token']
            ids = det['instance_id'][0].detach()
            assert ids.ndim == 1 and a.shape[1] == ids.numel()
            # Keep only time, scene, token and sorted predicted IDs, no geometry mirror.
            self.frames.append((stamp, scene, meta['token'], ids.sort().values))
            self.frames = self.frames[-4:]
            assert all(row[1] == scene for row in self.frames)
            if n == 1:
                self.resets += 1
            dt = a.new_tensor([stamp-row[0] for row in self.frames[:-1]], dtype=torch.float32)
            dt = dt[None,None].expand(1, len(ids), -1)
            valid = ~invalid[:,:,:-1]
            valid = valid & (queue.period[...,None] > torch.arange(n-1,0,-1,device=a.device))
            valid &= torch.isfinite(dt) & (dt > 0)
            valid &= torch.isfinite(a[:,:,:-1,:2]).all(-1)
            valid &= torch.isfinite(a[:,:,-1,[0,1,8,9]]).all(-1,keepdim=True)
            # Disallow an ambiguous ID anywhere along the native association chain.
            sorted_ids = torch.stack([x[3] for x in self.frames])
            keys = ids[None].expand(n,-1).contiguous()
            counts = torch.searchsorted(sorted_ids,keys,right=True)-torch.searchsorted(sorted_ids,keys)
            ok = ((counts == 1) & (keys >= 0)).flip(0).cumprod(0).flip(0).bool()
            valid &= ok[:-1].T[None]
            pad = 4-n
            valid = F.pad(valid, (pad,0))
            dt = F.pad(dt, (pad,0))
            xy = F.pad(a[:,:,:-1,:2].float(), (0,0,pad,0))
            self.valid = valid
            self.dt = torch.where(valid,dt,0.)
            self.xy = torch.where(valid[...,None],xy,0.)
            self.native_mask = invalid
            self.current = a[:,:,-1]
            return out

        queue.reset = clear
        queue.get = capture

    def inputs(self, det, query, displacement, observed):
        anchor = det['prediction'][-1].detach().float()
        p, v = anchor[...,:2], anchor[...,8:10]
        # C never receives observed past coordinates, velocities, or their statistics.
        hist = self.xy if observed else p[:,:,None]-self.dt[...,None]*v[:,:,None]
        return (p, v, hist, self.dt, self.valid, displacement.detach(),
                det['instance_feature'].detach(), det['anchor_embed'].detach(), query.detach())


def evidence(p,v,hist,dt,valid,D):
    clean = lambda x: torch.where(valid[...,None],x,0.)
    velocity = clean((p[:,:,None]-hist)/torch.where(valid,dt,1.)[...,None])
    state = clean(velocity-v[:,:,None])
    mode = (D[...,1,:]-D[...,0,:]) / .5
    residual = torch.where(valid[:,:,None,:,None],velocity[:,:,None]-mode[:,:,:,None],0.)
    return state, residual


class OME(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = mlp(5)
        self.mode = mlp(128+256+256+2+256+24)
        self.residual = nn.Linear(128,24)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self,p,v,hist,dt,valid,D,feat,embed,query):
        state, mode = evidence(p,v,hist,dt,valid,D)
        shared = torch.cat([state/10,dt[...,None]/2],-1)
        seq = torch.cat([shared[:,:,None].expand(-1,-1,6,-1,-1),mode/10],-1)
        h = self.history(seq).float()
        count = valid.sum(-1,keepdim=True)
        context = torch.where(valid[:,:,None,:,None],h,0.).sum(-2)/count.clamp_min(1)[...,None]
        obj = torch.cat([feat,embed,v/10],-1)
        x = torch.cat([context,obj[:,:,None].expand(-1,-1,6,-1),query,D.flatten(-2)/20],-1)
        raw = self.residual(self.mode(x)).float().view_as(D)
        return torch.where((count>0)[...,None,None],raw.tanh(),0.)


def increment(reg,delta):
    # Adding the differenced residual preserves the original increments bit for bit at zero.
    return reg + torch.cat([delta[...,:1,:],delta[...,1:,:]-delta[...,:-1,:]],-2)


def absolute_loss(pred,assignment,data):
    q,g = assignment
    if q is None or len(q)==0:
        return pred.sum()*0
    target = data['gt_bboxes_3d'][0][g,None,:2].float()+data['gt_agent_fut_trajs'][0][g].float().cumsum(-2)
    mask = data['gt_agent_fut_masks'][0][g].float()
    x = pred[0,q]
    norm = mask.sum(-1).clamp_min(1)
    distances = (x.detach()-target[:,None]).norm(dim=-1)
    best = ((distances*mask[:,None]).sum(-1)/norm[:,None]).argmin(1)
    per_step = F.huber_loss(x[torch.arange(len(q),device=q.device),best],target,reduction='none').mean(-1)
    return ((per_step*mask).sum(-1)/norm).sum()/mask.any(-1).sum().clamp_min(1)
