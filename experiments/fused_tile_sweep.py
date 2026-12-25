import contextlib,io,json,random,statistics
from pathlib import Path
import torch,triton,gptq,opt
from fused_tiled_kernel import fused_column
root=Path(__file__).resolve().parents[1]
torch.set_num_threads(4);torch.manual_seed(0);rng=random.Random(42)
configs=[(r,p) for r in (1,2,4,8,16,32) for p in ((1,2,4,8) if r<=4 else (4,8))]
result={'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'triton':triton.__version__,'micro':[],'runs':[]}
def save():(root/'experiments/fused_tile_results.json').write_text(json.dumps(result,indent=2))
for rows in (768,3072):
 source=torch.randn(rows,128,device='cuda')
 h=torch.randn(128,256,device='cuda')[:,:128].t().contiguous().t()*.001;h.diagonal().add_(1)
 s=torch.rand(rows,1,device='cuda')*.2+.01;z=torch.full_like(s,7)
 ref=source.clone();qr=torch.zeros_like(ref);er=qr.clone();lr=qr.clone()
 for i in range(128):
    w=ref[:,i];d=h[i,i];q=s.flatten()*(torch.clamp(torch.round(w/s.flatten())+z.flatten(),0,15)-z.flatten())
    qr[:,i]=q;lr[:,i]=(w-q)**2/d**2;err=(w-q)/d;er[:,i]=err
    ref[:,i:]-=err[:,None].matmul(h[i,i:][None,:])
 entries=[]
 for layout in ('row','column'):
  for tile,warps in configs:
    w=source.clone() if layout=='row' else source.t().contiguous().t()
    q=torch.zeros_like(source);e=q.clone();l=q.clone()
    def sequence(w=w,q=q,e=e,l=l,t=tile,p=warps):
        for i in range(128):fused_column(w,q,e,l,h,s,z,i,t,p)
    sequence();torch.cuda.synchronize()
    diffs={name:(a-b).abs().max().item() for name,a,b in [('W',w,ref),('Q',q,qr),('E',e,er),('loss',l,lr)]}
    assert all(x==0 for x in diffs.values()),(rows,layout,tile,warps,diffs)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):sequence()
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):sequence()
    for _ in range(3):graph.replay()
    torch.cuda.synchronize()
    entries.append(dict(layout=layout,row_tile=tile,warps=warps,fn=sequence,graph=graph,graph_ms=[],eager_ms=[],max_errors=diffs))
    print('COMPILED',rows,layout,tile,warps,flush=True)
 for repeat in range(5):
    order=list(range(len(entries)));rng.shuffle(order)
    for ix in order:
        item=entries[ix];modes=['graph','eager'];rng.shuffle(modes)
        for mode in modes:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            if mode=='graph':item['graph'].replay()
            else:item['fn']()
            b.record();b.synchronize();item[mode+'_ms'].append(a.elapsed_time(b))
 for item in entries:
    result['micro'].append({k:v for k,v in item.items() if k not in ('fn','graph')}|{'rows':rows,'graph_median_ms':statistics.median(item['graph_ms']),'eager_median_ms':statistics.median(item['eager_ms'])})
 del entries;save();print('SHAPE COMPLETE',rows,flush=True)
policy={}
for layout in ('row','column'):
 for rows in (768,3072):
    best=min((x for x in result['micro'] if x['rows']==rows and x['layout']==layout),key=lambda x:x['graph_median_ms'])
    policy[f'{layout}:{rows}']=[best['row_tile'],best['warps']]
result['policy']=policy;save();print('POLICY',policy,flush=True)
base=(root/'gptq.py').read_text();small=(root/'experiments/small_opt.py').read_text(encoding='utf-8-sig')
program=small.replace("Path('experiments/result.json').write_text(json.dumps(report, indent=2))",'').replace('print(json.dumps(report, indent=2))','')
reference=None
names=['fused8','tuned_row','tuned_column']
for idx,name in enumerate(names+names+list(reversed(names))):
 layout='column' if name=='tuned_column' else 'row'
 def configured(w,q,e,l,h,s,z,i):
    tile,warps=(8,4) if name=='fused8' else policy[f'{layout}:{w.shape[0]}']
    fused_column(w,q,e,l,h,s,z,i,tile,warps)
 src=base.replace('class GPTQ:','class ExperimentGPTQ:')
 start=src.index('                q = quantize(');end=src.index('                Err1[:, i] = err1',start)+len('                Err1[:, i] = err1')
 src=src[:start]+'                configured(W1,Q1,Err1,Losses1,Hinv1,self.quantizer.scale,self.quantizer.zero,i)'+src[end:]
 if layout=='column':src=src.replace('W1 = W[:, i1:i2].clone()','W1 = W[:, i1:i2].t().contiguous().t()')
 for var in ('Q1','Err1','Losses1'):src=src.replace(var+' = torch.zeros_like(W1)',var+' = torch.zeros_like(W1, memory_format=torch.contiguous_format)')
 env=dict(gptq.__dict__);env['configured']=configured;exec(compile(src,'fused_tiled_variant','exec'),env);opt.GPTQ=env['ExperimentGPTQ'];ns={}
 with torch.no_grad(),contextlib.redirect_stdout(io.StringIO()):exec(compile(program,'small_opt','exec'),ns)
 r=ns['report'];r.update(variant=name,warmup=idx<3)
 weights={k:v.detach().cpu().clone() for k,v in ns['model'].state_dict().items() if '.layers.' in k and k.endswith('.weight')}
 if reference is None:reference=weights
 r['weight_max_abs_error']=max((weights[k].float()-reference[k].float()).abs().max().item() for k in weights)
 r['weight_different_elements']=sum((weights[k]!=reference[k]).sum().item() for k in weights)
 result['runs'].append(r);save();print('RUN',idx,name,r['quantization_seconds'],r['after']['loss'],r['weight_max_abs_error'],flush=True)
 del ns,weights;torch.cuda.empty_cache()
print('COMPLETE',flush=True)
