import json
import torch
from reproduction.vcm import transport

torch.manual_seed(0)
a=torch.randn(51,51)
b=torch.randn(51,6)
mask=torch.arange(51)[None,:]<=torch.arange(51)[:,None]
row=torch.randn(51,51,1)
col=torch.randn(51,1,6)
cost=2*torch.randn(51,51,6).tanh()
result={}
for name,d in [('additive',row+col),('interaction',cost)]:
    r=d.mean(2)
    c=(d*mask[...,None]).sum(1)/mask.sum(1,True)
    p,o,x,y,e=transport(a+r,b+c,d,mask)
    assert torch.isfinite(p).all() and p.min()>=0 and p[~mask].sum()==0
    assert torch.allclose(p.sum((1,2)),torch.ones(51),atol=1e-5)
    result[name]=dict(residual=e.item(),max_difference=(p-o).abs().max().item(),
         independent_conditional_error=(o/y[:,None]-x[...,None]).abs().max().item())
    if name=='additive':
        baseline=o
        assert (p-o).abs().max()<1e-5
    else:
        assert (baseline-o).abs().max()<1e-5 and (p-o).abs().max()>.01
print(result)
assert max(r['residual'] for r in result.values())<=1e-4
json.dump(result,open('docs/research/vcm_pnp_v1/transport_constraint_report.json','w'),indent=2)
