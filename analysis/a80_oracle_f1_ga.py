"""GA-Ens row of Table tab:results-main with oracle F1: CMA-ES (linear, exact PR-AUC) minus GA-Ens (random forest, exact PR-AUC) on the 48 entities
where GA-Ens could be fitted; paired Wilcoxon per metric (VUS-PR, PR-AUC, oracle F1), Holm over the three. Inputs thesis_real.pkl, a79_oracle_f1.pkl.
Run from CMA-AD/experiments."""
import sys; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd
from common import paired
A = '../analysis/'
T = pd.read_pickle(A + 'thesis_real.pkl')['t']; D = pd.read_pickle(A + 'a79_oracle_f1.pkl')
E = T.groupby(['arm', 'entity'])[['vus', 'ap']].mean().join(D.groupby(['arm', 'entity']).oracle.mean())
c, g = E.loc['cma_linear_pr_auc'], E.loc['ga_rf_pr_auc']; ents = g.index.intersection(c.index)
res = {m: paired(c.loc[ents, m], g.loc[ents, m]) for m in ['vus', 'ap', 'oracle']}
ps = np.array([res[m]['p'] for m in res]); order = np.argsort(ps); holm = np.empty(3); run = 0
for rank, i in enumerate(order): run = max(run, (3 - rank) * ps[i]); holm[i] = min(run, 1)
print(f'{len(ents)} entities | CMA-ES: VUS {c.loc[ents].vus.mean():.3f} PR-AUC {c.loc[ents].ap.mean():.3f} oracle F1 {c.loc[ents].oracle.mean():.3f} | GA-Ens: VUS {g.loc[ents].vus.mean():.3f} PR-AUC {g.loc[ents].ap.mean():.3f} oracle F1 {g.loc[ents].oracle.mean():.3f}')
for (m, r), h in zip(res.items(), holm): print(f'  {m:<7} diff {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f} Holm over three {h:.4f}')
print('done')
