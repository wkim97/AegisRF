import json
import sys

import numpy as np

results = [json.load(open(path)) for path in sys.argv[1:]]
for model in ('nerf', 'aegisrf'):
    keys = results[0][model].keys()
    print(f'{model:8s} ' + '  '.join(f'{k} {np.mean([r[model][k] for r in results]):.4f}' for k in keys))
