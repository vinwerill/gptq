import contextlib,io,json,time
from pathlib import Path
import torch,gptq,opt
from column_fusion import fused_column
from rank1_kernels import update
root=Path(__file__).resolve().parents[1];torch.set_num_threads(4);torch.manual_seed(0)
result={'gpu':torch.cuda.get_device_name(),'tests':[],'runs':[]}
def save():(root/'experiments/fusion_results.json').write_text(json.dumps(result,indent=2))
# Sequential column tests include every Q/E/loss and W update, with strided H.
for rows,cols in [(37,32),(768,128),(3072,128)]:
 w=torch.randn(rows,cols,device='cuda');ref=w.clone();h=torch.randn(cols,cols*2,device='cuda')[:,:cols]*.01;h=h.t().contiguous().t();h.diagonal().add_(1)
 s=torch.rand(rows,1,device='cuda')*.2+.01;z=torch.full_like(s,7)
 q=torch.zeros_like(w);e=torch.zeros_like(w);loss=torch.zeros_like(w)
 qr=q.clone();er=e.clone();lr=loss.clone()
 for i in range(cols):
    v=ref[:,i];d=h[i,i];quant=s.flatten()*(torch.clamp(torch.round(v/s.flatten())+z.flatten(),0,15)-z.flatten())
    qr[:,i]=quant;lr[:,i]=(v-quant)**2/d**2;err=(v-quant)/d
    ref[:,i:]-=err[:,None].matmul(h[i,i:][None,:]);er[:,i]=err
    fused_column(w,q,e,loss,h,s,z,i)
 torch.cuda.synchronize()
 diffs={k:(a-b).abs().max().item() for k,a,b in [('W',w,ref),('Q',q,qr),('E',e,er),('loss',loss,lr)]}
 for a,b in [(w,ref),(q,qr),(e,er),(loss,lr)]:assert torch.allclose(a,b,atol=1e-6,rtol=1e-6),diffs
 result['tests'].append(dict(rows=rows,cols=cols,max_errors=diffs));print('TEST',rows,cols,diffs,flush=True)
base=(root/'gptq.py').read_text();small=(root/'experiments/small_opt.py').read_text(encoding='utf-8-sig')
program=small.replace("Path('experiments/result.json').write_text(json.dumps(report, indent=2))",'').replace('print(json.dumps(report, indent=2))','')
reference=None
order=['torch','rank1','column','torch','rank1','column','column','rank1','torch']
for idx,name in enumerate(order):
 src=base.replace('class GPTQ:','class ExperimentGPTQ:')
 if name=='rank1':src=src.replace('W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))','update(W1,err1,Hinv1[i,i:],i,1024,True)')
 if name=='column':
    start=src.index('                q = quantize(');end=src.index('                Err1[:, i] = err1',start)+len('                Err1[:, i] = err1')
    src=src[:start]+'                fused_column(W1,Q1,Err1,Losses1,Hinv1,self.quantizer.scale,self.quantizer.zero,i)'+src[end:]
 env=dict(gptq.__dict__);env.update(fused_column=fused_column,update=update)
 exec(compile(src,'fusion_variant','exec'),env);opt.GPTQ=env['ExperimentGPTQ'];ns={}
 with torch.no_grad(),contextlib.redirect_stdout(io.StringIO()):exec(compile(program,'small_opt','exec'),ns)
 r=ns['report'];r.update(variant=name,warmup=idx<3)
 weights={k:v.detach().cpu().clone() for k,v in ns['model'].state_dict().items() if '.layers.' in k and k.endswith('.weight')}
 if reference is None:reference=weights
 r['weight_max_abs_error']=max((weights[k].float()-reference[k].float()).abs().max().item() for k in weights)
 r['weight_different_elements']=sum((weights[k]!=reference[k]).sum().item() for k in weights)
 result['runs'].append(r);save();print('RUN',idx,name,r['quantization_seconds'],r['after']['loss'],r['weight_max_abs_error'],flush=True)
 del ns,weights;torch.cuda.empty_cache()
print('COMPLETE',flush=True)

