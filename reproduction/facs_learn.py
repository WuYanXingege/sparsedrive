"""Training and calibration. Only features, geometry-selected edges and masks reach forward."""
from reproduction.facs import *
import torch,math,itertools
from torch import nn
from torch.nn import functional as F

GRID=list(itertools.product([0,.5,1],[0,.05,.1]))+[(0,999)]
RULES=['raw','linear','dedup']
def pack(role):
    k='val' if role=='val' else 'train'
    z=defaultdict(list)
    meta=[];targets=[];active=[]
    n=e=offset=0
    for sc in read(D/'split_manifest.json'):
        if sc['role']!=role:continue
        file=sc['scene']+'.pkl'
        feat=get(W/(k+'_inputs')/file)
        labels=get(W/(k+'_labels')/file)
        for x,(t,p,ys) in zip(feat,labels,strict=True):
            for b,y in enumerate(ys):
                l=len(y['act'])
                meta.append((t,sc['log'],b,offset,l,y['ng'],*y['count']))
                targets.append(y['delta'])
                offset+=l
            if x is None:
                assert sum(len(y['act']) for y in ys)==0
                continue
            assert t==x['t'] and np.array_equal(x['act'],np.vstack([y['act'] for y in ys]))
            active.append((offset-len(x['act']),len(x['act'])))
            x['N']+=n
            x['I'][x['I']>=0]+=e
            n+=len(x['X']);e+=len(x['E'])
            for key,v in x.items():
                if key!='t':z[key].append(v)
    return {key:np.concatenate(v) for key,v in z.items()},meta,np.vstack(targets),np.array(active)
def tensor(x):
    return torch.as_tensor(x,device='cuda')
def prepare(z,norm=None):
    v={k:tensor(a) for k,a in z.items() if k not in ('base','act')}
    if norm is None:
        norm={k:(a.mean(0),a.std(0).clamp_min(.01)) for k,a in v.items() if a.is_floating_point()}
    for k,a in v.items():
        if a.is_floating_point():
            mu,std=norm[dict(S='J',B='Z').get(k,k)]
            v[k]=((a-mu)/std).clamp(-10,10)
            assert torch.isfinite(v[k]).all()
    return v,norm
def mlp(n):
    return nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,2))
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.u=mlp(335)
        self.c=mlp(44)
    def forward(self,x,e,v,i,off=False):
        a=self.u(x[v['N'][i]])
        if not off:
            idx=v['I'][i]
            mask=idx>=0
            edges=self.c(e[idx.clamp_min(0)])
            a=a-(edges*mask.unsqueeze(-1)).sum(-2)
        return a[:,0]-a[:,1]

def view(v,k):
    z=v['B'] if k=='both' else torch.zeros_like(v['Z']) if k in ('D','Q') else v['Z']
    w=v[k] if k in ('L','J','M') else v['S'] if k in ('both','shuffle') else torch.zeros_like(v['J'])
    return torch.cat([v['X'],z],1),torch.cat([v['E'],w],1)
@torch.no_grad()
def predict(model,v,k):
    torch.cuda.synchronize();start=time.perf_counter()
    x,e=view(v,k)
    y=torch.cat([model(x,e,v,slice(i,i+4096),k=='off') for i in range(0,len(v['N']),4096)]).cpu().numpy()
    assert np.isfinite(y).all()
    return y,time.perf_counter()-start
def scores(pred,l):return pred[:,0]-(.5+l)*pred[:,1]
def choices(meta,pred,l,m):
    s=scores(pred,l)
    start,n=np.array([r[3:5] for r in meta]).T
    ids=np.flatnonzero(n)
    q=start[ids]
    maximum=np.maximum.reduceat(s,q)
    winners=np.minimum.reduceat(np.where(s==np.repeat(maximum,n[ids]),np.arange(len(s)),len(s)),q)
    assert (winners<len(s)).all()
    out=np.full(len(meta),-1)
    out[ids[maximum>m]]=winners[maximum>m]
    best=np.full(len(meta),-1);best[ids]=winners
    return out,best
def gain(meta,targets,idx):
    t=np.array([r[5] for r in meta]).reshape(-1,2).sum(0)
    h,fp=np.where(idx[:,None]>=0,targets[idx,1:3],0).reshape(-1,2,2).sum(0).T
    return dict(car_H=h[0],ped_H=h[1],car_FP=fp[0],ped_FP=fp[1],macro=((h-.5*fp)/t).mean(),accepted=(idx>=0).sum())
def calibrate(k,meta,targets,p):
    rows=[]
    for l,m in GRID:
        idx,_=choices(meta,p,l,m)
        r=gain(meta,targets,idx)
        bad=','.join(c for c,key in zip(C,['car_FP','ped_FP']) if r[key]>0)
        rows.append(dict(model=k,lam=l,margin=m,reason=bad,**r))
    best=max((r for r in rows if not r['reason']),key=lambda r:(r['macro'],-r['accepted']))
    best['chosen']=True
    return rows,[best['lam'],best['margin']],best['macro']

def train():
    import subprocess
    assert (D/'train_parity.json').exists() and not (D/'lock.json').exists()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    z,meta,y,active=pack('train')
    assert (y[:,0]!=-y[:,2]).any()
    v,norm=prepare(z)
    torch.save(norm,W/'norm.pt')
    q,cm,cy,_=pack('cal')
    cv,_=prepare(q,norm)
    policies={};rows=[];stats=[];curve=[];values={};weights={}
    def register(k,p):
        r,pol,score=calibrate(k,cm,cy,p)
        policies[k]=pol;rows.extend(r);values[k]=score
        table('calibration',rows)
    for j,name in enumerate(RULES):register(name,np.c_[q['base'][:,j],np.zeros(len(cy))])
    arms=list('DQULJ')
    for arm in arms:
        for seed in range(3):
            k=arm+str(seed)
            torch.manual_seed(seed)
            model=Head().cuda()
            init=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in model.parameters())).hexdigest()
            opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.001)
            x,e=view(v,arm)
            target=tensor(y[:,[0 if arm=='D' else 1,2]].astype('f'))
            rng=np.random.default_rng(seed)
            order=rng.integers(len(active),size=(420,48))
            torch.cuda.reset_peak_memory_stats();start=time.time()
            nonzero=[torch.zeros_like(t,dtype=torch.bool) for t in model.parameters()]
            for it,ii in enumerate(order,1):
                lr=.0003*it/20 if it<=20 else .00003+.000135*(1+math.cos(math.pi*(it-20)/400))
                opt.param_groups[0]['lr']=lr
                first,n=active[ii].T
                a=tensor(np.repeat(first-np.cumsum(n)+n,n)+np.arange(n.sum()))
                w=tensor(np.repeat(1/n,n).astype('f'))
                opt.zero_grad(set_to_none=True)
                loss=(((model(x,e,v,a)-target[a])**2).sum(1)*w).sum()/48
                loss.backward()
                g=nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
                for m,t in zip(nonzero,model.parameters()):m.logical_or_(t.grad!=0)
                opt.step()
                curve.append(dict(model=k,step=it,lr=lr,loss=loss.item(),grad=g.item()))
            p,secs=predict(model.eval(),cv,arm)
            register(k,p)
            path=W/(k+'.pt')
            torch.save(model.state_dict(),path)
            weights[k]=sha(path)
            stat=dict(model=k,init=init,order=hashlib.sha256(order.tobytes()).hexdigest(),updates=it,
                seconds=time.time()-start,cal_infer_s=secs,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                parameters=sum(t.numel() for t in model.parameters()),active=sum(t.sum().item() for t in nonzero),
                grad_mean=np.mean([r['grad'] for r in curve[-420:]]),loss_last20=np.mean([r['loss'] for r in curve[-20:]]))
            stats.append(stat);table('training',stats);table('curves',curve)
            print(k,policies[k],values[k],stat['seconds'])
        if arm=='J':
            mean=lambda l:np.mean([values[l+str(i)] for i in range(3)])
            if mean('J')>max(mean('L'),mean('U')) and any(policies['J'+str(i)][1]!=999 for i in range(3)):arms.append('M')
    save(D/'lock.json',dict(prereg=commit,arms=arms,weights=weights,norm=sha(W/'norm.pt'),policies=policies,cal=values))
if __name__=='__main__':train()
