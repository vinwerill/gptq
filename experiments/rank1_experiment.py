import contextlib, io, json, time, hashlib, statistics
from pathlib import Path
import torch, triton
import gptq,opt
from rank1_kernels import update
root=Path(__file__).resolve().parents[1]
torch.set_num_threads(4); torch.manual_seed(0)
assert torch.cuda.is_available()
results={'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'triton':triton.__version__,'micro':[],'runs':[]}

def original(w,e,h,start):
    w[:,start:]-=e.unsqueeze(1).matmul(h.unsqueeze(0))
variants={'torch':original,'strided256':lambda w,e,h,i:update(w,e,h,i,256,False),'coalesced256':lambda w,e,h,i:update(w,e,h,i,256,True),'coalesced1024':lambda w,e,h,i:update(w,e,h,i,1024,True)}
# Representative OPT-125M output sizes, with actual strided column-vector inputs.
for rows in (768,3072):
    for start in (0,64,127):
        w=torch.randn(rows,128,device='cuda'); e=torch.randn(rows,128,device='cuda')[:,0]*.001
        h=torch.randn(128,device='cuda')[start:]
        ref=w.clone(); original(ref,e,h,start)
        for name,fn in variants.items():
            actual=w.clone(); fn(actual,e,h,start); torch.cuda.synchronize()
            err=(actual-ref).abs().max().item()
            assert torch.allclose(actual,ref,atol=1e-6,rtol=1e-6),(name,err)
            # Warm all compiled specializations. Median of CUDA-event timing batches;
            # repeated in-place updates are intentional, used identically by all variants.
            for _ in range(5): fn(actual,e,h,start)
            times=[]
            for _ in range(5):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for k in range(100): fn(actual,e,h,start)
                b.record(); b.synchronize(); times.append(a.elapsed_time(b)*1000/100)
            results['micro'].append(dict(rows=rows,start=start,variant=name,max_abs_error=err,us=statistics.median(times),batches_us=times))
        print('MICRO',rows,start,flush=True)

candidates=['coalesced256','coalesced1024']
best=min(candidates,key=lambda name:sum(r['us'] for r in results['micro'] if r['variant']==name))
results['selected']=best
print('SELECTED',best,flush=True)
base=(root/'gptq.py').read_text()
small=(root/'experiments/small_opt.py').read_text(encoding='utf-8-sig')
program=small.replace("Path('experiments/result.json').write_text(json.dumps(report, indent=2))",'').replace('print(json.dumps(report, indent=2))','')
baseline=None
for index,name in enumerate(['torch',best,'torch',best,'torch',best]):
    src=base.replace('class GPTQ:','class ExperimentGPTQ:')
    if name!='torch':
        src=src.replace('W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))','rank_update(W1, err1, Hinv1[i, i:], i)')
    env=dict(gptq.__dict__);env['rank_update']=variants[name]
    exec(compile(src,'rank1_variant','exec'),env);opt.GPTQ=env['ExperimentGPTQ']
    ns={}
    with torch.no_grad(),contextlib.redirect_stdout(io.StringIO()):exec(compile(program,'opt_experiment','exec'),ns)
    r=ns['report'];r.update(variant=name,warmup=index<2)
    weights={k:v.detach().cpu().clone() for k,v in ns['model'].state_dict().items() if '.layers.' in k and k.endswith('.weight')}
    if name=='torch':baseline=weights
    else:
        r['weight_max_abs_error']=max((weights[k].float()-baseline[k].float()).abs().max().item() for k in weights)
        r['weight_different_elements']=sum((weights[k]!=baseline[k]).sum().item() for k in weights)
    results['runs'].append(r)
    print('RUN',index,name,r['quantization_seconds'],r['after']['loss'],r.get('weight_max_abs_error'),flush=True)
    del ns,weights;torch.cuda.empty_cache()
    (root/'experiments/rank1_results.json').write_text(json.dumps(results,indent=2))
print('COMPLETE',flush=True)
