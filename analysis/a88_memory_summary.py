"""Summary of a88_memory.jsonl: per method, the increase in resident memory during the weight-learning step (MB), averaged over the two repeats per entity,
then median / mean / 95th percentile / maximum over the 67 entities, plus time. Also the repeatability (mean absolute difference between the repeats)."""
import json, pandas as pd, numpy as np
A = '../analysis/'
d = pd.DataFrame([json.loads(l) for l in open(A + 'a88_memory.jsonl')]); print('rows', len(d), '| errors', int(d.get('error', pd.Series(dtype=object)).notna().sum()))
d = d[d.get('error', pd.Series(index=d.index, dtype=object)).isna()]
rep = d.groupby(['method', 'entity']).delta.agg(lambda s: abs(s.max() - s.min())).groupby('method').mean()
e = d.groupby(['method', 'entity'])[['delta', 'seconds', 'rss0']].mean()
order = ['cma_pr_auc', 'cma_ap', 'cma_f1', 'greedy_forward', 'best_single', 'ges_replacement', 'ga_rf']
print(f'{"method":<16} {"n":>3} {"median MB":>10} {"mean MB":>8} {"p95 MB":>7} {"max MB":>7} {"mean s":>7} {"repeat diff MB":>15}')
for m in order:
    x = e.loc[m]; print(f'{m:<16} {len(x):>3} {x.delta.median():>10.1f} {x.delta.mean():>8.1f} {x.delta.quantile(.95):>7.1f} {x.delta.max():>7.1f} {x.seconds.mean():>7.1f} {rep[m]:>15.2f}')
print('baseline RSS before the method (imports, one entity loaded): median %.0f MB' % e.rss0.median())
