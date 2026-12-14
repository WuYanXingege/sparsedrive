"""UPM V1. Local row-vector state, LiDAR trajectory, fixed external scores."""
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.gdc import GDC,mlp
from reproduction.gdc_geometry import read


def rotate(x,r):
    return (x.reshape(len(r),-1,2)@r).reshape_as(x)


def nll(err,L,velocity):
    # Top-left triangular subfactor already factors the position marginal.
    z=torch.linalg.solve_triangular(L,err[...,None],upper=False).squeeze(-1)
    v=.5*(z.square()+1.8378770664093453)+L.diagonal(dim1=-2,dim2=-1).log()
    return (v[:,:2].sum(1)+torch.where(velocity,v[:,2:].sum(1),0.)).mean()


class UPM(nn.Module):
    def __init__(self):
        super().__init__()
        prior=read('docs/research/upm_pnp_v1/prior.json')
        self.register_buffer('scale',torch.Tensor(prior['scale']))
        self.register_buffer('fixed',torch.linalg.cholesky(torch.Tensor(prior['cov'])))
        self.register_buffer('xi',2*torch.cat([torch.eye(4),-torch.eye(4)]))
        self.register_buffer('t',torch.arange(1,13).float().view(1,1,1,12,1)*.5)
        self.base=GDC()
        self.encoder=mlp(256+11+10+6)
        self.mean=nn.Linear(128,4)
        self.factor=nn.Linear(128,10)
        self.mode=nn.Linear(128+256+24+4,48)
        self.shift=nn.Linear(4,48,bias=False)
        self.response=nn.Linear(48,25)
        self.gain=nn.Linear(48,2)
        for x in (self.mean,self.factor,self.response,self.gain):
            nn.init.normal_(x.weight,std=.005)
            nn.init.zeros_(x.bias)

    def encode(self,det,motion,query,hist,q):
        a=det['prediction'][-1][0,q].float()
        score=det['classification'][-1][0,q].float().sigmoid()
        feat=det['instance_feature'][0,q].float()
        cls=score.argmax(-1)
        b=motion['prediction'][-1][0,q].float().cumsum(-2)
        p=motion['classification'][-1][0,q].float().sigmoid().clamp_min(1e-7)
        state=a/a.new_tensor([55,55,5,1,1,1,1,1,10,10,10])
        x=self.encoder(torch.cat([feat,state,score,hist.valid[0,q].float(),hist.dt[0,q]/2],-1))
        mu=self.mean(x).tanh()
        z=self.factor(x)
        d=F.softplus(z[:,:4].clamp(-5,3)+.45)+.035
        o=.35*z[:,4:].tanh()
        h=torch.zeros_like(d[:,0])
        l=torch.stack([d[:,0],h,h,h,o[:,0],d[:,1],h,h,o[:,1],o[:,2],d[:,2],h,
                       o[:,3],o[:,4],o[:,5],d[:,3]],1).reshape(-1,4,4)
        cov=l@l.mT+1e-5*torch.eye(4,device=a.device)
        L=torch.linalg.cholesky(cov)
        yaw=torch.atan2(a[:,6],a[:,7])
        c,s=yaw.cos(),yaw.sin()
        rot=torch.stack([c,-s,s,c],-1).view(-1,2,2)
        ctx=self.mode(torch.cat([x[:,None].expand(-1,6,-1),query[0,q].float(),b.flatten(2)/20,
                                 mu[:,None].expand(-1,6,-1)],-1))
        return dict(a=a,cls=cls,rot=rot,p=p,mu=mu,L=L,cov=cov,ctx=ctx)

    def transport(self,z,arm):
        L=z['L']
        if arm in ('D','mean'): L=L*0
        elif arm in ('F','fixed'): L=self.fixed[z['cls']]
        elif arm=='diag': L=torch.diag_embed(z['cov'].diagonal(dim1=-2,dim2=-1).sqrt())
        elif arm in ('half','double'): L=L*(.5 if arm=='half' else 2)
        elif arm=='shuffle':
            group=z['cls']*100+torch.linalg.vector_norm(z['a'][:,:2],dim=-1).div(10).floor().clamp_max(99)
            order=group.argsort(stable=True)
            group=group[order]
            j=torch.arange(len(group),device=L.device)
            first=torch.searchsorted(group,group)
            last=torch.searchsorted(group,group,right=True)-1
            perm=order[torch.where(j==last,first,j+1)][order.argsort()]
            L=L[perm]
            z['shuffled']=perm!=j
        else: assert arm=='U'
        delta=self.xi@L.mT
        inv=z['rot'].mT
        physical=rotate(delta*self.scale,inv)[:,None,:,None,:]
        ctx=z['ctx'][:,:,None,:]
        gate=.2*self.gain(ctx).sigmoid().unsqueeze(-2)
        move=gate[...,0:1]*physical[...,:2]+gate[...,1:]*self.t*physical[...,2:]
        response=self.response(F.silu(ctx+self.shift(delta)[:,None]))-self.response(F.silu(ctx))
        off=move+response[...,:24].tanh().unflatten(-1,(12,2))
        # Mean correction is shared, all state offsets expressed around this origin.
        mean=rotate(z['mu']*self.scale,inv)[:,None,None,None,:]
        proto=z['base']+.15*(mean[...,:2]+self.t*mean[...,2:]).squeeze(2)
        cand=proto[:,:,None]+off
        prob=(z['p'].log()[:,:,None]+response[...,24].tanh()).softmax(1)/8
        # Soft redistribution of displacement mass, anchored at the originating mode.
        # At zero offset the cross-mode fraction vanishes exactly.
        diff=cand.flatten(1,2)[:,:,None]-proto[:,None]
        d2=diff.square().sum(-1)
        soft=(-(d2.mean(-1)+d2[...,-1])/2).softmax(-1)
        frac=.5*(1-(-off.square().sum(-1).mean(-1)).exp()).flatten(1)[:,:,None]
        eye=torch.eye(6,device=L.device).repeat_interleave(8,0)
        flow=(soft*frac+eye*(1-frac))*prob.flatten(1)[:,:,None]
        mass=flow.sum(1)
        y=(flow.mT@cand.flatten(1,2).flatten(2))/mass[:,:,None].clamp_min(1e-12)
        y=y.unflatten(-1,(12,2))
        z.update(y=y,mass=mass,delta=delta,prob=prob,proto=proto)
        return z

    def forward(self,det,motion,query,hist,q,arm):
        # No stochastic layers. Mixed precision confined to the inherited R trunk.
        with torch.autocast('cuda',enabled=self.training):
            b=self.base(det,motion,query)['absolute'][0,q]
        z=self.encode(det,motion,query,hist,q)
        z['base']=b
        return self.transport(z,arm)


def objectives(z,g,data,scale):
    y=z['y']
    gt=data['gt_bboxes_3d'][0][g].float()
    pos=gt[:,:2]
    target=data['gt_agent_fut_trajs'][0][g].float().cumsum(-2)+pos[:,None]
    mask=data['gt_agent_fut_masks'][0][g].float()
    count=mask.sum(-1).clamp_min(1)
    denom=mask.any(-1).sum().clamp_min(1)
    err=rotate(gt[:,[0,1,7,8]]-z['a'][:,[0,1,8,9]],z['rot'])/scale-z['mu']
    loss_state=nll(err,z['L'],data['valid_velocity'])
    dist=(y-target[:,None])*mask[:,None,:,None]
    mode=dist.detach().norm(dim=-1).sum(-1).argmin(1)
    best=y[torch.arange(len(y),device=y.device),mode]
    traj=((F.huber_loss(best,target,reduction='none').mean(-1)*mask).sum(-1)/count).sum()/denom
    p=z['p']/z['p'].sum(-1,keepdim=True)
    f=dist.flatten(2)
    pair=torch.cdist(f,f,compute_mode='donot_use_mm_for_euclid_dist')
    es=(((f.norm(dim=-1)-.5*(pair*p[:,None]).sum(-1))*p).sum(-1)/count.sqrt()).sum()/denom
    return torch.stack([traj,loss_state,es])
