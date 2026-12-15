"""Private candidate review. GT is confined to targets() and objective()."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as fn
from scipy.optimize import linear_sum_assignment
from projects.mmdet3d_plugin.datasets.nuscenes_3d_dataset import get_T_global
from projects.mmdet3d_plugin.ops import feature_maps_format

W=Path('/home/ee615/forecast_guided_detection_v1')
D=Path('docs/research/forecast_guided_detection_v1')
ARMS='ICMF'
B=64
J=6
local=np.array([[0,0],[.45,0],[-.45,0],[0,.55],[-.48,-.28],[.48,-.28]],np.float32)


def raw(det,motion):
    a=det['prediction'][-1][0].float()
    logits=det['classification'][-1][0].float()
    top,classes=logits.topk(2)
    cls=logits.sigmoid()
    p,c=cls.max(1)
    qual=det['quality'][-1][0,:,0].sigmoid()
    inc=motion['prediction'][-1][0].float()
    prob=motion['classification'][-1][0].float().sigmoid()
    ids=det['instance_id'][0]
    return dict(a=a,logits=logits,p=p,c=c,q=qual,s=p*qual,ids=ids,second=top[:,1],
                y=inc.cumsum(-2)+a[:,None,None,:2],prob=prob,feat=det['instance_feature'][0].float())


def select(r):
    a=r['a']
    cell=torch.floor(a[:,:2]/1.5)
    n=len(a)
    # Stable rank within each spatial cell, one per cell before filling.
    key=cell[:,0]*10000+cell[:,1]
    weak=r['s']<.2
    far=a[:,:2].norm(dim=1)>=30
    priority=r['s']+weak.float()*1.1+far.float()*.025
    order=priority.argsort(descending=True,stable=True)
    perm=key[order].argsort(stable=True)
    first=torch.ones(n,dtype=torch.bool,device=a.device)
    first[1:]=key[order[perm[1:]]]!=key[order[perm[:-1]]]
    top=torch.zeros_like(first)
    top[order[perm]]=first
    return (priority+top.float()*3).argsort(descending=True,stable=True)[:B]


class History:
    def __init__(self): self.frames=[]

    def read(self,r,ix,info,reset,intervene=False):
        if reset: self.frames.clear()
        scene=info['scene_token']
        t=info['timestamp']
        T=get_T_global(info)
        p=r['a'][ix,:2].cpu().numpy()
        c=r['c'][ix].cpu().numpy()
        best=np.full(B,np.inf)
        lag=np.zeros(B,int)
        dt=np.zeros(B)
        source=np.full(B,-1,int)
        modes=np.repeat(p[:,None],6,axis=1)
        probs=np.ones((B,6),np.float32)/6
        cv=p.copy()
        separation=[]
        for j,(s,t0,T0,a,lab,score,ids,y,w) in enumerate(reversed(self.frames),1):
            sec=(t-t0)*1e-6
            assert scene==s and sec>0
            if sec>6 or not len(a): continue
            A=np.linalg.solve(T,T0)
            pos=a[:,:3].copy()
            pos[:,:2]+=sec*a[:,8:10]
            proj=pos@A[:2,:3].T+A[:2,3]
            d=np.linalg.norm(p[:,None]-proj[None],axis=2)
            cost=np.where((lab[None]==c[:,None])&(d<3),d+.35*sec-.4*score[None],np.inf)
            q=cost.argmin(1)
            v=cost[np.arange(B),q]
            z=np.flatnonzero(v<best)
            u=q[z]
            f=sec*2
            hi=min(12,int(np.ceil(f)))
            left=a[:,:2] if hi==1 else y[:,:,hi-2]
            if hi==1: left=left[:,None]
            right=y[:,:,hi-1]
            xyz=right+(left-right)*(hi-f)
            pred=xyz@A[:2,:2].T+a[:,None,2:3]*A[:2,2]+A[:2,3]
            spread=np.linalg.norm(pred[:,:,None]-pred[:,None],axis=-1)
            separation.append((j,sec,len(pred),spread.sum()/30,spread.max((1,2)).sum(),int((spread.max((1,2))<.15).sum())))
            best[z]=v[z]
            lag[z]=j
            dt[z]=sec
            source[z]=ids[u]
            cv[z]=proj[u]
            modes[z]=pred[u]
            probs[z]=w[u]/w[u].sum(1,keepdims=True).clip(min=1e-9)
        valid=lag>0
        mean=(modes*probs[:,:,None]).sum(1)
        base=p[:,None]+local
        def points(center):
            out=base.copy()
            out[valid,3:]=center[valid,None]+local[3:]
            return out
        guided=points(mean)
        ranked=np.take_along_axis(modes,np.argsort(-probs,axis=1)[:,:,None],axis=1)
        for i in np.flatnonzero(valid):
            chosen=[]
            for x in ranked[i]:
                if all(np.linalg.norm(x-a)>=.15 for a in chosen): chosen.append(x)
                if len(chosen)==3: break
            if len(chosen)>1: guided[i,3:3+len(chosen)]=chosen
        pts=dict(I=base,C=points(cv),M=points(mean),F=guided)
        if intervene:
            offset=guided[:,3:]-mean[:,None]
            rot=guided.copy()
            rot[valid,3:]=mean[valid,None]+offset[valid,:,::-1]*[-1,1]
            perm=np.arange(B)
            key=np.stack([c,np.floor(np.linalg.norm(p,axis=1)/10),lag],1)
            for i in np.flatnonzero(valid):
                pool=np.flatnonzero((key==key[i]).all(1))
                perm[i]=pool[(list(pool).index(i)+1)%len(pool)]
            sh=guided.copy()
            change=perm!=np.arange(B)
            sh[change,3:]=mean[change,None]+offset[perm[change]]
            pts.update(S=sh,T=rot)
        assert all(np.array_equal(x[~valid],base[~valid]) for x in pts.values())
        return pts,dict(lag=lag,dt=dt,source=source,sep=separation)

    def cache(self,r,info):
        idx=r['s'].topk(300).indices
        idx=idx[r['s'][idx]>=.05]
        fields=[r[k][idx].detach().cpu().numpy() for k in ('a','c','s','ids','y','prob')]
        self.frames.append((info['scene_token'],info['timestamp'],get_T_global(info),*fields))
        self.frames=self.frames[-4:]


def sample(fmap,data,r,ix,pts):
    xy=torch.as_tensor(np.stack(list(pts.values())),device=ix.device)
    z=r['a'][ix,2][None,:,None,None].expand(len(pts),B,J,1)
    h=torch.cat([xy,z,torch.ones_like(z)],-1).reshape(-1,4)
    uv=h@data['projection_mat'][0].float().transpose(-1,-2)
    grid=uv[:,:,:2]/uv[:,:,2:3].clamp_min(.001)/data['image_wh'][0,:,None,:].float()
    good=(uv[:,:,2]>.01)&(grid>0).all(-1)&(grid<1).all(-1)
    grid=torch.where(good[:,:,None],grid*2-1,2.).view(len(grid),-1,J,2)
    maps=feature_maps_format(fmap,inverse=True)[0]
    feats=sum(fn.grid_sample(m[0].float(),grid,align_corners=False) for m in maps[:2])*.5
    mask=good.view(len(grid),-1,J)
    visual=(feats*mask[:,None]).sum(0).permute(1,2,0)/mask.sum(0).clamp_min(1)[:,:,None]
    visual=visual.reshape(len(pts),B,J,256)
    count=mask.any(0).view(len(pts),B,J)
    a=r['a']
    d=torch.cdist(a[ix,:2],a[:,:2],compute_mode='donot_use_mm_for_euclid_dist')
    d[torch.arange(B),ix]=1e5
    comp=torch.stack([(r['s']*(d<2)).max(1).values,(r['s']*(d<4)).max(1).values,
                      (d<2).float().sum(1)/10,d.min(1).values.clamp(max=10)/10],1)
    context=torch.cat([r['feat'][ix],r['logits'][ix].sigmoid(),a[ix,:2]/55,
                       r['p'][ix,None],r['q'][ix,None],comp],1)
    return {k:(context,visual[j],count[j]) for j,k in enumerate(pts)}


class Review(nn.Module):
    def __init__(self):
        super().__init__()
        self.image=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,32),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(274+32*6,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,x):
        ctx,v,mask=x
        y=self.head(torch.cat([ctx,(self.image(v)*mask[:,:,None]).flatten(1)],1)).float()
        return torch.tanh(y)*y.new_tensor([2.,1.,1.])*mask.any(1,keepdim=True)


def adjust(r,ix,y):
    val=r['logits'][ix,r['c'][ix]]
    a=torch.maximum(val+y[:,0],r['second'][ix]+1e-4)
    return torch.where(y[:,0]==0,val+y[:,0],a),y[:,1:]


def private(det,r,ix,y):
    l,dp=adjust(r,ix,y)
    logits=r['logits'].clone()
    logits[ix,r['c'][ix]]=l
    a=r['a'].clone()
    a[ix,:2]+=dp
    assert torch.equal(logits.sigmoid().argmax(1),r['c'])
    return dict(det,classification=[*det['classification'][:-1],logits[None]],
                prediction=[*det['prediction'][:-1],a[None]])


def targets(r,ix,ann):
    p=r['a'][:,:2].cpu().numpy()
    c=r['c'].cpu().numpy()
    gt=ann['gt_bboxes_3d'][:,:2]
    d=np.linalg.norm(p[:,None]-gt[None],axis=2)
    cost=np.where((c[:,None]==ann['gt_labels_3d'][None])&(d<2),d-.5*r['s'].cpu().numpy()[:,None],1e6)
    q,g=linear_sum_assignment(cost)
    mapping=np.full(len(p),-1)
    ok=cost[q,g]<1e6
    mapping[q[ok]]=g[ok]
    sel=mapping[ix.cpu().numpy()]
    positive=np.flatnonzero(sel>=0)
    rows=sel[positive]
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=ix.device)
    pos=tensor(gt[rows])
    future=pos[:,None]+tensor(ann['gt_agent_fut_trajs'][rows]).cumsum(1)
    return tensor(sel>=0),positive,pos,future,tensor(ann['gt_agent_fut_masks'][rows])


def objective(r,ix,y,labels):
    truth,j,pos,future,m=labels
    l,dp=adjust(r,ix,y)
    cls=(fn.binary_cross_entropy_with_logits(l,truth,reduction='none')*(1+2*truth)).mean()
    if not len(j): return cls,y.sum()*0,y.sum()*0
    center=fn.smooth_l1_loss(r['a'][ix[j],:2]+dp[j],pos)
    pred=r['y'][ix[j]]+dp[j,None,None]
    k=((pred.detach()-future[:,None]).norm(dim=-1)*m[:,None]).sum(2).argmin(1)
    best=pred[torch.arange(len(j)),k]
    fut=(fn.huber_loss(best,future,reduction='none').mean(2)*m).sum()/m.sum().clamp_min(1)
    return cls,center,fut
