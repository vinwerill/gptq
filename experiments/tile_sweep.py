"""Offline tile/warp sweep with graph and eager timing, then full OPT validation."""
import contextlib,io,json,time,random,statistics
from pathlib import Path
import torch,triton
import gptq,opt
from rank1_kernels import update
root=Path(__file__).resolve().parents[1]
torch.set_num_threads(4);torch.manual_seed(0)
rng=random.Random(42)
configs=[(t,w) for t in (128,256,512,1024,2048) for w in ((1,2,4,8) if t<=512 else (4,8))]
remaining=[1,8,32,64,96,128]
result={'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'triton':triton.__version__,'micro':[],'runs':[],'method':'100-update CUDA Graph vs 100-update eager event batches; five randomized rounds; compile/warmup excluded; full-model warmup each variant then two measured rounds with reversed order'}
def save(): (root/'experiments/tile_results.json').write_text(json.dumps(result,indent=2))
def original(w,e,h,i):w[:,i:]-=e[:,None].matmul(h[None,:])
for rows in (768,3072):
 for rem in remaining:
    start=128-rem;w=torch.randn(rows,128,device='cuda');e=torch.randn(rows,128,device='cuda')[:,0]*1e-5;h=torch.randn(rem,device='cuda')
    reference=w.clone();original(reference,e,h,start)
    entries=[]
    for tile,warps in [(0,0)]+configs:
        fn=(lambda:original(w,e,h,start)) if tile==0 else (lambda t=tile,p=warps:update(w,e,h,start,t,True,p))
        reference=w.clone();original(reference,e,h,start)
        trial=w.clone()
        if tile: update(trial,e,h,start,tile,True,warps)
        else: original(trial,e,h,start)
        error=(trial-reference).abs().max().item();assert torch.equal(trial,reference),(rows,rem,tile,warps,error)
        # Warm on a side stream before graph capture, with explicit dependencies.
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):fn()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(100):fn()
        for _ in range(3):graph.replay()
        torch.cuda.synchronize()
        entries.append({'tile':tile,'warps':warps,'fn':fn,'graph':graph,'graph_us':[],'eager_us':[],'max_abs_error':error})
    # Interleave configurations and timing modes to reduce ordering bias.
    for repeat in range(5):
        order=list(range(len(entries)));rng.shuffle(order)
        for ix in order:
            item=entries[ix]
            modes=['graph','eager'];rng.shuffle(modes)
            for mode in modes:
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                if mode=='graph':item['graph'].replay()
                else:
                    for _ in range(100):item['fn']()
                b.record();b.synchronize();item[mode+'_us'].append(a.elapsed_time(b)*10)
    for item in entries:
        result['micro'].append({k:v for k,v in item.items() if k not in ('fn','graph')}|{'rows':rows,'remaining':rem,'graph_median_us':statistics.median(item['graph_us']),'eager_median_us':statistics.median(item['eager_us'])})
    del entries;save();print('SHAPE',rows,rem,flush=True)
# Shape buckets chosen by minimum graph median. Full-model validation is independent.
policy={}
for rows in (768,3072):
 for rem in remaining:
    best=min((x for x in result['micro'] if x['rows']==rows and x['remaining']==rem and x['tile']),key=lambda x:x['graph_median_us'])
    policy[f'{rows}:{rem}']=[best['tile'],best['warps']]
result['policy']=policy;save();print('POLICY',policy,flush=True)
def tuned(w,e,h,start):
    rem=w.shape[1]-start;bucket=min(remaining,key=lambda x:abs(x-rem))
    tile,warps=policy[f'{w.shape[0]}:{bucket}']
    update(w,e,h,start,tile,True,warps)
def fixed(w,e,h,start):update(w,e,h,start,1024,True,4)
variants={'torch':original,'fixed1024':fixed,'tuned':tuned}
base=(root/'gptq.py').read_text();small=(root/'experiments/small_opt.py').read_text(encoding='utf-8-sig')
program=small.replace("Path('experiments/result.json').write_text(json.dumps(report, indent=2))",'').replace('print(json.dumps(report, indent=2))','')
reference_weights=None
order=['torch','fixed1024','tuned','torch','fixed1024','tuned','tuned','fixed1024','torch']
for idx,name in enumerate(order):
    src=base.replace('class GPTQ:','class ExperimentGPTQ:')
    if name!='torch':src=src.replace('W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))','rank_update(W1,err1,Hinv1[i,i:],i)')
    env=dict(gptq.__dict__);env['rank_update']=variants[name];exec(compile(src,'tile_variant','exec'),env);opt.GPTQ=env['ExperimentGPTQ']
    ns={}
    with torch.no_grad(),contextlib.redirect_stdout(io.StringIO()):exec(compile(program,'small_opt','exec'),ns)
    r=ns['report'];r.update(variant=name,warmup=idx<3)
    weights={k:v.detach().cpu().clone() for k,v in ns['model'].state_dict().items() if '.layers.' in k and k.endswith('.weight')}
    if reference_weights is None:reference_weights=weights
    r['weight_max_abs_error']=max((weights[k].float()-reference_weights[k].float()).abs().max().item() for k in weights)
    r['weight_different_elements']=sum((weights[k]!=reference_weights[k]).sum().item() for k in weights)
    result['runs'].append(r);save();print('RUN',idx,name,r['quantization_seconds'],r['after']['loss'],r['weight_max_abs_error'],flush=True)
    del ns,weights;torch.cuda.empty_cache()
print('COMPLETE',flush=True)

