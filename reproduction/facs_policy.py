from reproduction.facs_learn import *
from scipy.stats import spearmanr
def run():
    lock=read(D/'lock.json')
    assert sha(W/'norm.pt')==lock['norm']
    norm=torch.load(W/'norm.pt',weights_only=True)
    z,meta,y,_=pack('val')
    v,_=prepare(z,norm)
    policies=lock['policies']
    chosen={};dec=[];pairs={};predictions={}
    feasible=np.array([r[4]>0 for r in meta])
    u=y[:,1]-.5*y[:,2]
    opts=np.maximum.reduceat(u,np.array([r[3] for r in meta])[feasible])
    def record(name,p,secs,policy,ref=None):
        predictions[name]=p
        for fixed in [False,True]:
            k=name+('_fixed' if fixed else '')
            l,m=(0,0) if fixed else policy
            idx,best=choices(meta,p,l,m)
            chosen[k]=idx
            pairs[k]=best
            take=idx>=0
            h=gain(meta,y,idx)
            row=dict(model=k,lam=l,margin=m,seconds=secs,**h,accept_rate=take.sum()/feasible.sum(),
                rejection=1-take.sum()/feasible.sum(),forced_best_mean=u[best[feasible]].mean(),
                ranking=(u[best[feasible]]==opts).mean(),regret=np.maximum(opts,0).mean()-u[idx[take]].sum()/len(opts),
                reject_regret=np.maximum(opts,0).mean(),duplicate_delta=y[idx[take],3].sum(),
                gain_sum=h['car_H']+h['ped_H']-.5*(h['car_FP']+h['ped_FP']))
            if ref:
                other=chosen[ref]
                row.update(switch=(best!=pairs[ref]).sum()/feasible.sum(),decision_switch=(idx!=other).sum()/feasible.sum(),
                           reference_accept_new_best=u[best[other>=0]].sum(),reference_gain=u[other[other>=0]].sum())
            if name not in RULES:
                for j,target in enumerate(([0,2] if name.startswith('D') else [1,2])):
                    r=y[:,target];pred=p[:,j]
                    row.update({a+str(j):x for a,x in [('mse',((r-pred)**2).mean()),('null',(r**2).mean()),
                        ('bias_pos',(pred-r)[r>0].mean()),('bias_neg',(pred-r)[r<0].mean()),
                        ('bias_zero',pred[r==0].mean()),('rho',spearmanr(r,pred).statistic)]})
            dec.append(row)
    for j,name in enumerate(RULES):record(name,np.c_[z['base'][:,j],np.zeros(len(y))],0,policies[name])
    for k,h in lock['weights'].items():
        assert sha(W/(k+'.pt'))==h
        model=Head().cuda().eval()
        model.load_state_dict(torch.load(W/(k+'.pt'),weights_only=True))
        record(k,*predict(model,v,k[0]),policies[k])
        if k[0]=='J':
            for tag,mode in zip(('CV','mean','zero','permW','permAll','node'),('L','M','U','shuffle','both','off')):
                record(tag+k[1],*predict(model,v,mode),policies[k],k)
            record('mode'+k[1],predictions[k],0,policies[k],k)
    put(W/'predictions.pkl',predictions)
    put(W/'policy.pkl',(meta,chosen,z['act']))
    table('intervention',dec)
    print(len(chosen),len(meta))
if __name__=='__main__':run()
