import contextlib, collections, statistics, json, time, io
from pathlib import Path
import torch
import gptq, opt

ROOT=Path(__file__).resolve().parents[1]
base=(ROOT/'gptq.py').read_text()
small=(ROOT/'experiments/small_opt.py').read_text(encoding='utf-8-sig')
records=[]
@contextlib.contextmanager
def stage(name):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    yield
    b.record(); b.synchronize()
    records.append((name,a.elapsed_time(b)))

def install(block, fused=False, profile=False):
    source=base.replace('class GPTQ:', 'class ExperimentGPTQ:').replace('self, blocksize=128,','self, blocksize=%d,'%block)
    if fused:
        source=source.replace('W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])', 'if i2 < self.columns:\n                W[:, i2:].addmm_(Err1, Hinv[i1:i2, i2:], beta=1, alpha=-1)')
    if profile:
        # Synchronizing stage timers are used ONLY in the separate profiling pass.
        lines=source.splitlines()
        ranges=[('hessian','        self.H += inp.matmul(inp.t())','        self.H += inp.matmul(inp.t())'),('factorization','        H = torch.linalg.cholesky(H)','        H = torch.linalg.cholesky(H, upper=True)'),('column_loop','            for i in range(count):','                Err1[:, i] = err1'),('outer_gemm','            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])','            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])')]
        for name,start,end in ranges:
            lo=lines.index(start); hi=lines.index(end,lo)
            indent=len(start)-len(start.lstrip())
            lines[lo:hi+1]=[' '*indent+"with stage('%s'):"%name]+['    '+s for s in lines[lo:hi+1]]
        source='\n'.join(lines)
    ns=dict(gptq.__dict__); ns['stage']=stage
    exec(compile(source,'experiment_gptq','exec'), ns)
    opt.GPTQ=ns['ExperimentGPTQ']

# Profile one representative square projection using real OPT-125M activations.
from transformers import AutoTokenizer, OPTForCausalLM
torch.set_num_threads(4); torch.manual_seed(0)
tok=AutoTokenizer.from_pretrained('facebook/opt-125m',local_files_only=True)
m=OPTForCausalLM.from_pretrained('facebook/opt-125m',torch_dtype=torch.float16,local_files_only=True).eval().cuda()
install(128,profile=True)
q=opt.GPTQ(m.model.decoder.layers[0].self_attn.q_proj)
q.quantizer=gptq.Quantizer(); q.quantizer.configure(4,perchannel=True,sym=False,mse=False)
h=m.model.decoder.layers[0].self_attn.q_proj.register_forward_hook(lambda mod,inp,out:q.add_batch(inp[0].data,out.data))
with torch.no_grad():
    ids=tok(('Science advances through observation and careful experiments. ')*20,return_tensors='pt',truncation=True,max_length=128).input_ids.cuda()
    m(ids)
    h.remove()
    q.fasterquant(groupsize=128)
summary=collections.defaultdict(float)
for key,value in records: summary[key]+=value
del q,m; torch.cuda.empty_cache()

# Full-model runs reuse the exact previous calibration/evaluation text and seed.
# One warmup, then two repeats in reverse order to reduce ordering bias.
variants=[(64,False),(128,False),(256,False),(128,True)]
results=[]
for run,(block,fused) in enumerate([(128,False)]+variants+list(reversed(variants))):
    install(block,fused)
    program=small.replace("Path('experiments/result.json').write_text(json.dumps(report, indent=2))",'').replace('print(json.dumps(report, indent=2))','')
    ns={'__name__':'__experiment__'}
    with torch.no_grad(),contextlib.redirect_stdout(io.StringIO()): exec(compile(program,'small_opt_reused','exec'),ns)
    r=ns['report']; r.update(blocksize=block,addmm=fused,warmup=(run==0))
    results.append(r)
    print('RUN',run,block,fused,r['quantization_seconds'],r['after']['loss'],flush=True)
    del ns; torch.cuda.empty_cache()
    (ROOT/'experiments/matmul_results.json').write_text(json.dumps({'profile_ms':dict(summary),'profile_scope':'one 768x768 q_proj; real activation, one calibration sample; synchronized instrumentation; column_loop includes quantization and rank-1 update','runs':results},indent=2))
print('COMPLETE',flush=True)
