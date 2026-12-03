"""Efficiency on matched entities (Results, Efficiency and Convergence; abstract and conclusion speed ratio):
mean wall time per entity of CMA-ES and GA-Ens (random forest) with the AP surrogate and with exact PR-AUC,
on all entities and on the entities on which GA-Ens could be fitted. Seeds are averaged per entity first.
Input thesis_real.pkl (a48). Run from anywhere."""
import pandas as pd
d = pd.read_pickle('../analysis/thesis_real.pkl'); t = d['t']
W = t.groupby(['arm', 'entity']).wall.mean()
ga = {o: set(t[(t.arm == f'ga_rf_{o}') & t.vus.notna()].entity) for o in ('ap', 'pr_auc')}
print('GA-Ens entities: ap', len(ga['ap']), '| pr_auc', len(ga['pr_auc']), '| identical', ga['ap'] == ga['pr_auc'])
for o in ('ap', 'pr_auc'):
    c, g = W.loc[f'cma_linear_{o}'], W.loc[f'ga_rf_{o}']; e = sorted(ga[o])
    print(f'{o:<7} CMA-ES all {c.mean():.1f}s (n={len(c)}) | CMA-ES on GA entities {c.loc[e].mean():.1f}s | GA-Ens {g.loc[e].mean():.1f}s | ratio matched {g.loc[e].mean() / c.loc[e].mean():.1f}')
