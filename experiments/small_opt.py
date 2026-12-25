import json, time
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer, OPTForCausalLM
import opt

torch.manual_seed(0)
torch.set_num_threads(4)
assert torch.cuda.is_available()
name = 'facebook/opt-125m'
tok = AutoTokenizer.from_pretrained(name)
model = OPTForCausalLM.from_pretrained(name, torch_dtype=torch.float16).eval().cuda()
texts = [
 'The history of science is a story of observation, experiments, and new ideas. Researchers test explanations against evidence and share their results.',
 'A computer program describes a sequence of instructions. Memory stores information while processors perform calculations and communicate with other devices.',
 'Cities grow around rivers and trade routes. People build homes, schools, libraries, and markets to support their communities.',
 'Plants use sunlight to produce energy. Water and nutrients move through their roots and leaves, supporting growth throughout the seasons.'
]
cal = [(tok((s+' ')*12, return_tensors='pt', truncation=True, max_length=128).input_ids, None) for s in texts]
eval_ids = tok(('Learning a language takes practice. Reading books and writing stories help people communicate their ideas clearly. ')*8, return_tensors='pt', truncation=True, max_length=128).input_ids.cuda()
@torch.no_grad()
def measure():
    loss = model(eval_ids, labels=eval_ids).loss.item()
    prompt = tok('The future of artificial intelligence is', return_tensors='pt').to('cuda')
    result = model.generate(**prompt, max_new_tokens=24, do_sample=False)
    return {'loss': loss, 'perplexity': float(torch.exp(torch.tensor(loss))), 'text': tok.decode(result[0], skip_special_tokens=True)}
before = measure()
model.cpu()
model.seqlen = 128
opt.args = SimpleNamespace(nsamples=4, wbits=4, sym=False, trits=False, percdamp=.01, groupsize=128, act_order=False, static_groups=False)
tick = time.time()
quantizers = opt.opt_sequential(model, cal, torch.device('cuda:0'))
seconds = time.time()-tick
model.cuda()
after = measure()
report = {'model': name, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'bits':4, 'groupsize':128, 'calibration_samples':4, 'sequence_length':128, 'data':'handwritten English smoke-test text, not a benchmark dataset', 'quantized_layers':len(quantizers), 'quantization_seconds':seconds, 'before':before, 'after':after, 'storage':'fake quantization: dequantized FP16 weights, no packed INT4 kernel'}
Path('experiments/result.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
