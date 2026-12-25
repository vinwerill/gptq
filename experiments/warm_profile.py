from pathlib import Path
import json
source=Path('experiments/matmul_experiment.py').read_text(encoding='utf-8-sig').split('# Full-model runs')[0]
profiles=[]
for i in range(3):
    ns={"__file__":str(Path('experiments/matmul_experiment.py').resolve())}
    exec(compile(source,'warm_profile','exec'),ns)
    profiles.append(dict(ns['summary']))
    print(i,profiles[-1],flush=True)
Path('experiments/warm_profile.json').write_text(json.dumps({'warmup':profiles[0],'measured':profiles[1:]},indent=2))
