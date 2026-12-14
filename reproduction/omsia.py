"""Oracle sources are constructed outside the probe. No future inputs."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.gdc import GDC
from reproduction.eb_pnp_mechanisms import match
from projects.mmdet3d_plugin.datasets.nuscenes_3d_dataset import get_T_global

W=Path('/home/ee615/oracle_motion_state_v1')
D=Path('docs/research/oracle_motion_state_v1')
ARMS=('C000','H001','V010','VH011','P100','PH101','PV110','PVH111')
EXTRA=('assoc','loc','dynamic')


def indices(det,b):
    ids=det['instance_id'][0]
    order,ix=ids.sort()
    assert (order>=0).all() and (order[1:]>order[:-1]).all()
    q=ix[torch.searchsorted(order,b['instance_ids'].cuda())]
    assert torch.equal(ids[q].cpu(),b['instance_ids'])
    assert torch.equal(det['prediction'][-1][0,q,:2].cpu(),b['boxes_3d'][:,:2])
    return q


def frozen(det,motion,query,q):
    return tuple(t[0,q].detach().float() for t in (det['prediction'][-1],det['classification'][-1],
        det['instance_feature'],det['anchor_embed'],query,motion['prediction'][-1]))


class Timeline:
    def __init__(self):
        self.frames=[]

    def step(self,ds,i,b,reset):
        if reset: self.frames.clear()
        info=ds.data_infos[i]
        mask=info['valid_flag'] if ds.use_valid_flag else info['num_lidar_pts']>0
        names=info['gt_names'][mask]
        gt=info['gt_boxes'][mask,:3]
        labels=np.array([ds.CLASSES.index(c) if c in ds.CLASSES else -1 for c in names])
        iid=np.asarray(info['instance_inds'],int)
        box=b['boxes_3d'].numpy()
        ids=b['instance_ids'].numpy()
        assert len(set(ids))==len(ids)
        n=len(ids)
        pairs=match(box[:,:2],b['labels_3d'].numpy(),b['scores_3d'].numpy(),
                    dict(gt_bboxes_3d=gt,gt_labels_3d=labels))
        rows=np.full(n,-1,int)
        for j,g,_ in pairs: rows[j]=g
        ok=rows>=0
        target=np.full(n,-1,int)
        target[ok]=iid[mask][rows[ok]]
        p=box[:,:2].copy()
        v=box[:,7:9].copy()
        pos=p.copy()
        pos[ok]=gt[rows[ok],:2]
        T=get_T_global(info)
        now=info['timestamp']
        scene=info['scene_token']
        H=np.zeros((4,n,8,3),np.float32) # det, full, assoc, loc
        correct=np.zeros((n,8),bool)
        mismatch=np.zeros_like(correct)
        for k,(s,t,T0,old,track,identity,raw) in enumerate(reversed(self.frames)):
            dt=(now-t)*1e-6
            assert s==scene and dt>0
            A=np.linalg.solve(T,T0)
            def transform(x): return x@A[:2,:3].T+A[:2,3]
            xyz=transform(old[:,:3])
            past=transform(raw[0])
            index=np.array([track.get(x,-1) for x in ids])
            have=index>=0
            if have.any():
                H[0,have,k,:2]=xyz[index[have]]
                H[0,have,k,2]=dt
            for j in np.flatnonzero(ok):
                key=target[j]
                at=raw[1].get(key)
                a=identity.get(key)
                if at is not None:
                    H[1,j,k]=[*past[at],dt]
                    if have[j]: H[3,j,k]=H[1,j,k]
                if a is not None:
                    H[2,j,k]=[*xyz[a],dt]
                    correct[j,k]=have[j] and index[j]==a
                    mismatch[j,k]=have[j] and index[j]!=a
        # Unmatched detections use the unaltered detector history in every arm.
        H[1:,~ok]=H[0,~ok]
        vel=v.copy()
        causal=ok & (H[1,:,0,2]>0)
        for j in np.flatnonzero(causal):
            # OLS with intercept, using the current and up to two consecutive earlier samples.
            y=np.vstack((pos[j],H[1,j,:2,:2])).astype(float)
            t=np.r_[0.,-H[1,j,:2,2]].astype(float)
            if t[-1]==0: t,y=t[:2],y[:2]
            t-=t.mean()
            vel[j]=t@y/(t@t)
        self.frames.append((scene,now,T,box.copy(),dict(zip(ids,range(n))),
                           {target[j]:j for j in np.flatnonzero(ok)},
                           (info['gt_boxes'][:,:3],dict(zip(iid,range(len(iid)))))))
        self.frames=self.frames[-8:]
        assert np.isfinite(H).all() and np.isfinite(vel).all() and np.isfinite(pos).all()
        return dict(p=p,v=v,pos=pos,vel=vel,H=H,rows=rows,target=target,causal=causal,
                    correct=correct,mismatch=mismatch)


def tensors(src,device):
    return {k:torch.as_tensor(src[k],device=device,dtype=torch.float32) for k in ('p','v','pos','vel','H')}


def inputs(x,arm):
    code={'assoc':'001','loc':'001','dynamic':'111'}.get(arm,arm[-3:])
    p=x['pos' if code[0]=='1' else 'p']
    v=x['vel' if code[1]=='1' else 'v']
    idx={'assoc':2,'loc':3}.get(arm,int(code[2]))
    return p,v,x['H'][idx,:,:4],arm=='dynamic'


class Probe(GDC):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(8,48),nn.SiLU(),nn.Linear(48,32))
        self.history=nn.Sequential(nn.Linear(7,48),nn.SiLU(),nn.Linear(48,32))
        self.fuse=nn.Sequential(nn.Linear(192,128),nn.LayerNorm(128),nn.SiLU())
        for h in (self.origin,self.motion): nn.init.normal_(h[-1].weight,std=.003)

    def forward(self,feat,p,v,h,dynamic=False):
        a,logit,f,embed,query,reg=feat
        b=reg.cumsum(-2)
        yaw=torch.atan2(a[:,6],a[:,7])
        c,s=yaw.cos(),yaw.sin()
        rot=torch.stack([c,-s,s,c],-1).view(-1,2,2)
        local=lambda x:(x[:,None]@rot).squeeze(1)
        state=torch.cat([p/55,local(v)/10,local(p-a[:,:2]),local(v-a[:,8:10])],1)
        xy=h[:,:,:2]
        dt=h[:,:,2:]
        mask=dt>0
        closest=mask.float().argmax(1,keepdim=True)
        ref=xy.gather(1,closest.expand(-1,-1,2))
        shape=(xy-ref) if not dynamic else xy-p[:,None]+dt*v[:,None]
        shape=(shape@rot)*mask
        # Difference along the surviving historical sequence, never through the current position.
        ix=torch.arange(h.shape[1],device=p.device)[None].expand(len(p),-1)
        prev=F.pad(torch.where(mask.squeeze(2),ix,-1).cummax(1).values[:,:-1],(1,0),value=-1)
        j=prev.clamp_min(0).unsqueeze(2)
        elapsed=dt-dt.gather(1,j)
        valid=(prev>=0).unsqueeze(2)&mask
        speed=(shape.gather(1,j.expand(-1,-1,2))-shape)/elapsed.clamp_min(.05)*valid
        hist=torch.cat([shape/10,speed/10,dt/2,mask.float(),valid.float()],-1)
        obj=self.object_encoder(torch.cat([f,embed,a/a.new_tensor([55,55,5,1,1,1,1,1,10,10,10]),
                                             logit.sigmoid().amax(-1,keepdim=True)],1))
        encoded=(self.history(hist)*mask).sum(1)/mask.sum(1).clamp_min(1)
        x=self.fuse(torch.cat([obj,self.state(state),encoded],1))
        dp=2*torch.tanh(self.origin(x).float()/2)
        z=torch.cat([x[:,None].expand(-1,6,-1),query,b.flatten(2)/20],-1)
        dd=self.limits*torch.tanh(self.motion(z).float().view_as(b)/self.limits)
        return a[:,None,None,:2]+b+dd+dp[:,None,None]


def loss(y,pairs,ann):
    j,g=pairs
    if not len(j): return y.sum()*0
    data=lambda k:torch.as_tensor(ann[k][g],device=y.device,dtype=torch.float32)
    target=data('gt_agent_fut_trajs').cumsum(1)+data('gt_bboxes_3d')[:,None,:2]
    m=data('gt_agent_fut_masks')
    r=y[j]
    k=((r.detach()-target[:,None]).norm(dim=-1)*m[:,None]).sum(2).argmin(1)
    best=r[torch.arange(len(k),device=y.device),k]
    err=F.huber_loss(best,target,reduction='none').mean(-1)
    return ((err*m).sum(1)/m.sum(1).clamp_min(1)).sum()/m.any(1).sum().clamp_min(1)
