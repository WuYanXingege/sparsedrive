"""Batch-one VCM adapters installed at native module boundaries."""
import itertools
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def transport(alpha,beta,D,mask):
    valid=mask[...,None].float()
    row=D.mean(-1,keepdim=True)
    col=(D*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True)
    E=D-row-col+col.mean(-1,keepdim=True)
    a=(alpha-row.squeeze(-1)).masked_fill(~mask,-1e9).softmax(-1)+1e-7*mask
    b=(beta-col.squeeze(1)).softmax(-1)+1e-7
    a=a/a.sum(-1,True)
    b=b/b.sum(-1,True)
    la=a.clamp_min(1e-12).log()[...,None]
    lb=b.log()[:,None]
    K=la+lb-2*E
    v=torch.zeros_like(lb)
    for _ in range(40):
        u=la-(K+v).logsumexp(2,True)
        v=lb-(K+u).masked_fill(~mask[...,None],-1e9).logsumexp(1,True)
    P=(K+u+v).masked_fill(~mask[...,None],-1e9).exp()
    outer=a[...,None]*b[:,None]
    err=torch.maximum((P.sum(1)-b).abs().amax(),(P.sum(2)-a).abs().amax())
    return P,outer,a,b,err


def sample(frame,points):
    feat,proj,wh,pose,stamp,token=frame
    n,j=points.shape[:2]
    uv=F.pad(points.reshape(-1,3),(0,1),value=1)@proj.transpose(1,2)
    xy=uv[...,:2]/uv[...,2:3].clamp_min(1e-5)
    keep=(uv[...,2]>1e-5)&((xy>=0)&(xy<wh[:,None])).all(-1)
    grid=2*xy/wh[:,None]-1
    grid=grid.masked_fill(~keep[...,None],2.)
    val=F.grid_sample(feat.float(),grid.view(6,n,-1,2),align_corners=False)
    return (val.permute(2,3,0,1).reshape(n,j,4,6,64),
            keep.view(6,n,j,4).permute(1,2,3,0))


def observations(current,history,parts,vel):
    f,m=sample(current,parts[:,None])
    rows=[]
    grid=torch.cartesian_prod(*[parts.new_tensor([-1,-.5,0,.5,1])]*2)
    for old in history:
        dt=current[4]-old[4]
        assert math.isfinite(dt) and 0<dt<=4
        delta=grid[None]*min(2,max(1,dt/.5))-vel[:,None]*dt
        pts=parts[:,None]+F.pad(delta,(0,1))[:,:,None]
        trans=torch.linalg.inv(old[3])@current[3]
        past=pts@trans[:3,:3].T+trans[:3,3]
        g,v=sample(old,past)
        mask=(v&m).float()
        count=mask.sum((2,3))[...,None]
        weight=mask[...,None]/count.clamp_min(1)[...,None,None]
        corr=F.cosine_similarity(f,g,dim=-1)
        rows.append(torch.cat(((mask*corr).sum((2,3))[...,None]/count.clamp_min(1),
                     ((f-g)*weight).sum((2,3)),delta,torch.full_like(count,dt),count/24,
                     (g*weight).sum((2,3))),-1))
    return F.pad(torch.cat(rows,1),(0,0,0,50-25*len(rows)))


def net(d):
    return nn.Sequential(nn.Linear(d,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,128))


class VCM(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        self.compress=nn.Conv2d(256,64,1)
        self.encoder=net(133)
        self.null=nn.Parameter(torch.zeros(128))
        self.null_score=nn.Parameter(torch.zeros(1))
        self.mode=net(512+24+6)
        self.alpha=nn.Linear(128,1)
        self.beta=nn.Linear(128,1)
        self.phi=nn.Linear(128,32)
        self.psi=nn.Linear(128,32)
        self.state=net(256+128+256+6)
        self.offset=nn.Linear(128,12)
        self.readout=net(128+64)
        self.det=nn.Linear(256,256)
        self.motion=nn.Linear(128,256)
        for module in (self.det,self.motion):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        self.register_buffer('perms',torch.tensor(list(itertools.permutations(range(6)))),persistent=False)
        self.history=[]
        self.writes=0
        self.audit=[]
        self.local=False

    def install(self,model):
        d=model.head.det_head
        mp=model.head.motion_plan_head
        self.templates=mp.get_motion_anchor
        model.img_neck.register_forward_hook(self.fpn)
        ref=[i for i,k in enumerate(d.operation_order) if k=='refine']
        d.layers[ref[-2]].register_forward_hook(self.classify)
        d.layers[ref[-1]-3].register_forward_pre_hook(self.context)
        d.layers[ref[-1]-1].register_forward_hook(self.fuse)
        d.register_forward_hook(self.align)
        mp.layers[mp.final_refinement].register_forward_pre_hook(self.inject)
        model.register_forward_hook(self.commit)

    def fpn(self,module,args,outputs):
        self.feature=self.compress(outputs[2])
        assert self.feature.shape==(6,64,16,44)

    def classify(self,module,args,out):
        self.cls=out[1][0,:900].float()

    def commit(self,*args):
        f,*other=self.current
        self.history=[(f.detach().half(),*other)]+self.history[:1]
        self.writes+=1

    @torch.autocast('cuda',enabled=False)
    def context(self,module,args):
        q,box,emb,_,data=args
        meta=data['img_metas'][0]
        pose=torch.as_tensor(meta['T_global'],device=q.device,dtype=torch.float)
        self.current=(self.feature,data['projection_mat'][0].float(),data['image_wh'][0].float(),
                      pose,float(meta['timestamp']),meta['token'])
        ids=self.cls.max(-1).values.topk(128).indices
        self.ids=ids
        self.active=torch.zeros(128,dtype=torch.bool,device=q.device)
        self.stats={}
        if not self.history:
            return
        q,box,emb=(a[0,ids].float() for a in (q,box,emb))
        sin,cos=box[:,6],box[:,7]
        axis=torch.stack((cos,sin,-sin,cos),1).view(-1,2,2)
        local=box.new_tensor([[.25,0],[-.25,0],[0,.25],[0,-.25]])*box[:,None,3:5].exp()
        parts=box[:,None,:3]+F.pad(local@axis,(0,1))
        vel=box[:,8:10]
        raw=torch.cat([checkpoint(observations,self.current,tuple(self.history),p,v,
                     use_reentrant=False,preserve_rng_state=False) for p,v in zip(parts.split(16),vel.split(16))])
        mask=F.pad(raw[:,:,68]>0,(0,1),value=True)
        active=self.active=mask[:,:-1].any(1)
        self.coarse=box
        self.parts=parts
        modes=self.modes=self.templates(self.cls[ids][None].sigmoid(),box[None])[0]
        x=torch.cat((self.encoder(raw),self.null.expand(128,1,-1)),1)
        u=self.mode(torch.cat((torch.cat((q,emb),-1)[:,None].expand(-1,6,-1),
                    modes.flatten(2),torch.eye(6,device=q.device).expand(128,-1,-1)),2))
        cost=2*torch.tanh(self.phi(x)@self.psi(u).transpose(1,2)/math.sqrt(32))
        alpha=torch.cat((self.alpha(x[:,:50]).squeeze(-1),self.null_score.expand(128,1)),1)
        P,O,a,b,err=transport(alpha,self.beta(u).squeeze(-1),cost,mask)
        self.check=err.detach()
        geo=F.pad(raw[:,:,65:67],(0,0,0,1))
        def read(table):
            w=(table/b[:,None]).transpose(1,2)
            values=torch.cat((x,geo),2)
            mu=w@values
            var=(w@values.square()-mu.square()).clamp_min(0)
            z=self.state(torch.cat((q[:,None].expand(-1,6,-1),u,mu,var,w[:,:,-1:],
                 (mask.float().sum(1)-1)[:,None,None].expand(-1,6,1)/50),2))
            off=self.offset(z).reshape(128,6,4,3).tanh()*q.new_tensor([.5,.5,.25])
            val,ok=sample(self.current,parts[:,None]+off)
            visual=(val*ok[...,None]).sum((2,3))/ok.sum((2,3)).clamp_min(1)[...,None]
            h=self.readout(torch.cat((z,visual),2))*active[:,None,None]
            mean=(h*b[...,None]).sum(1)
            spread=((h-mean[:,None]).square()*b[...,None]).sum(1)
            delta=self.det(torch.cat((mean,spread),1))*active[:,None]
            return mu,var,off,h,delta,self.motion(h)*active[:,None,None],visual
        results=read(P if self.variant=='J' else O)
        mu,var,off,h,self.delta,self.dm,self.visual=results
        with torch.no_grad():
            def log(x): return x.clamp_min(1e-30).log()
            self.stats=dict(mi=(P*(log(P)-log(O))).sum((1,2)),l1=(P-O).abs().sum((1,2)),
                 entropy_a=-(a*log(a)).sum(1),entropy_b=-(b*log(b)).sum(1),
                 null=a[:,-1],support=mask.sum(1)-1,mean_std=mu.std(1).mean(1),
                 variance_std=var.std(1).mean(1),offset_std=off.std(1).mean((1,2)),
                 similarity=F.cosine_similarity(h,h.roll(1,1),-1).mean(1),error=err.expand(128))
            if self.local:
                for key,r,s in zip(('mu','var','offset','h','det','motion','visual'),results,read(O)):
                    self.stats['change_'+key]=(r-s).abs().flatten(1).mean(1)
            if not self.audit and active.any():
                i=int(active.nonzero()[0])
                old=self.history[0]
                trans=torch.linalg.inv(old[3])@pose
                point=parts[i,0]-F.pad(vel[i],(0,1))*(self.current[4]-old[4])
                p=F.pad(point,(0,1),value=1)
                y=old[1]@(trans@p)
                y2=(old[1]@torch.linalg.solve(old[3],pose@p))
                self.audit.append(dict(token=meta['token'],previous=old[-1],max_error=float((y-y2).abs().max()),
                        point=point.tolist(),projection=y.tolist(),transform=trans.tolist()))

    def fuse(self,module,args,out):
        self.query=out
        if self.history:
            out=out.index_add(1,self.ids,self.delta[None].to(out))
        return out

    @torch.autocast('cuda',enabled=False)
    def align(self,module,args,out):
        if not self.history:
            return
        with torch.no_grad():
            final=out['prediction'][-1][:,self.ids].float()
            cls=out['classification'][-1][:,self.ids].float()
            target=self.templates(cls.sigmoid(),final)[0]
            cost=torch.cdist(target.flatten(2),self.modes.flatten(2),compute_mode='donot_use_mm_for_euclid_dist')
            ix=torch.arange(6,device=cost.device)
            score=cost[:,ix,self.perms].sum(-1)
            perm=self.perms[score.argmin(-1)]
            yaw=lambda x: torch.atan2(x[:,6],x[:,7])
            dy=yaw(final[0])-yaw(self.coarse)
            self.stats.update(reorder=(perm!=ix).any(1),cost=score.min(1).values,
                yaw=torch.atan2(dy.sin(),dy.cos()).abs(),coarse=self.cls[self.ids].argmax(-1),final=cls[0].argmax(-1))
        self.aligned=self.dm.gather(1,perm[...,None].expand_as(self.dm))

    def inject(self,module,args):
        if self.history:
            return (args[0].index_add(1,self.ids,self.aligned[None].to(args[0])),*args[1:])
