"""GDC-PnP V1. The frozen detector and its caches live outside the adapter."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F


def mlp(size):
    return nn.Sequential(nn.Linear(size,128),nn.LayerNorm(128),nn.SiLU())


class GDC(nn.Module):
    def __init__(self):
        super().__init__()
        self.object_encoder=mlp(256+256+11+1)
        self.origin=nn.Sequential(mlp(128),nn.Linear(128,2))
        self.motion=nn.Sequential(mlp(128+256+24),nn.Linear(128,24))
        for head in (self.origin,self.motion):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.register_buffer('limits',torch.arange(1,13).float()[:,None]/6)

    def forward(self,det,motion,query):
        anchor=det['prediction'][-1].detach().float()
        confidence=det['classification'][-1].detach().float().sigmoid().amax(-1,keepdim=True)
        reg=motion['prediction'][-1].detach().float()
        base=reg.cumsum(-2)
        state=anchor/anchor.new_tensor([55,55,5,1,1,1,1,1,10,10,10])
        obj=self.object_encoder(torch.cat([det['instance_feature'].detach(),
            det['anchor_embed'].detach(),state,confidence],-1))
        dp=2*torch.tanh(self.origin(obj).float()/2)
        feat=torch.cat([obj.unsqueeze(2).expand(-1,-1,6,-1),query.detach(),base.flatten(-2)/20],-1)
        dd=self.limits*torch.tanh(self.motion(feat).float().view_as(base)/self.limits)
        relative=base+dd
        displacement=relative+dp[:,:,None,None,:]
        inc=torch.cat([displacement[...,:1,:],displacement[...,1:,:]-displacement[...,:-1,:]],-2)
        return dict(dp=dp,dd=dd,base=base,relative=relative,inc=inc,
                    absolute=displacement+anchor[:,:,None,None,:2])


def losses(out,anchor,assignment,data):
    q,g=assignment
    if q is None or not len(q):
        zero=out['absolute'].sum()*0
        return torch.stack([zero]*3)
    pos=data['gt_bboxes_3d'][0][g,:2].float()
    gt=data['gt_agent_fut_trajs'][0][g].float().cumsum(-2)
    mask=data['gt_agent_fut_masks'][0][g].float()
    target=gt+pos[:,None]
    abs_y=out['absolute'][0,q]
    dist=torch.linalg.vector_norm(abs_y.detach()-target[:,None],dim=-1)
    mode=((dist*mask[:,None]).sum(-1)/mask.sum(-1,keepdim=True).clamp_min(1)).argmin(1)
    idx=torch.arange(len(q),device=q.device)
    def masked(pred,truth):
        loss=F.huber_loss(pred,truth,reduction='none').mean(-1)
        return ((loss*mask).sum(-1)/mask.sum(-1).clamp_min(1)).sum()/mask.any(-1).sum().clamp_min(1)
    absolute=masked(abs_y[idx,mode],target)
    origin=F.huber_loss(out['dp'][0,q],pos-anchor[0,q,:2].detach())
    relative=masked(out['relative'][0,q,mode],gt)
    return torch.stack([absolute,origin,relative])


def digest(items):
    h=hashlib.sha256()
    for key,value in items:
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Capture:
    def __init__(self,model):
        mp=model.head.motion_plan_head
        self.count=0
        self.handle=mp.layers[mp.final_refinement].register_forward_pre_hook(self.capture)

    def capture(self,module,args):
        self.query=args[0].detach()
        self.count+=1


def install(model,path):
    """Called only after strict A0 loading, before the first inference."""
    from reproduction.gdc_geometry import A0
    model.requires_grad_(False).eval()
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['a0']==A0 and state['micro']==20160
    adapter=GDC()
    adapter.load_state_dict(state['adapter'],strict=True)
    adapter.cuda().eval().requires_grad_(False)
    capture=Capture(model)
    counts=[0]
    def correct(module,args,outputs):
        assert not torch.is_grad_enabled() and not model.training
        det,mp,motion,plan=outputs
        counts[0]+=1
        assert capture.count==counts[0]
        protected=[det['prediction'][-1],det['classification'][-1],det['instance_id'],
                   motion['classification'][-1],motion['prediction'][-1],plan['prediction'][-1]]
        versions=[x._version for x in protected]
        out=adapter(det,motion,capture.query)
        assert versions==[x._version for x in protected]
        anchor=det['prediction'][-1]
        decoded=out['inc'].cumsum(-2)+anchor[:,:,None,None,:2]
        torch.testing.assert_close(decoded,out['absolute'],atol=4e-5,rtol=2e-6)
        new=dict(motion,prediction=[*motion['prediction'][:-1],out['inc']],gdc=out)
        assert new['classification'] is motion['classification']
        return det,mp,new,plan
    model.head.register_forward_hook(correct)
