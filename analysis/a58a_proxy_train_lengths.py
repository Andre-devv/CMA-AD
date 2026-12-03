"""Full native training length per entity of the injected-label study (input of a58_dataset_table.py, Table 5.2).
Loads the clean training split of every entity in bias_study_protocol.json as the pipeline does (downsampling 10,
min_length 256) and writes proxy_train_lengths.pkl with columns ds, e, n (length), nf (channels).
Run from CMA-AD/experiments."""
import json, sys
sys.path.insert(0, '..')
import pandas as pd
from shared.datasets.load import load_data
from shared.utils.utils import get_args_from_cmdline
A = sys.argv[1] if len(sys.argv) > 1 else '../analysis/'
sys_argv, sys.argv = sys.argv, sys.argv[:1]
data_dir = get_args_from_cmdline()['dataset_path']
sys.argv = sys_argv
rows = []
for ds, ents in json.load(open('bias_study_protocol.json'))['entity_sets'].items():
    for e in ents:
        d = load_data(dataset=ds, group='train', entities=e, downsampling=10, min_length=256, root_dir=data_dir,
                      normalize=True, verbose=False)
        Y = d.entities[0].Y
        rows.append(dict(ds=ds, e=e, n=int(Y.shape[1]), nf=int(Y.shape[0])))
P = pd.DataFrame(rows)
P.to_pickle(A + 'proxy_train_lengths.pkl')
print(P.groupby('ds').n.agg(['size', 'median']).to_string())
