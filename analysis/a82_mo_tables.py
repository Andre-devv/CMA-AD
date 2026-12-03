"""LaTeX rows for the injected-study tables with exact PR-AUC, from a81_mo.pkl (a81_mo_injection.py): Table tab:results-modes (by injection mode),
tab:results-proxy (by dataset family), tab:results-shared (47 shared entities), and with --ga also tab:results-base. Run from CMA-AD/experiments."""
import sys, json; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from common import paired, holm
A = '../analysis/'
ENT = json.load(open('proxy_holdout_entities.json'))['entity_sets']
t = pd.read_pickle(A + 'a81_mo.pkl'); E = t.groupby(['arm', 'mode', 'entity'])[['vus', 'ap', 'f1o']].mean()
Pm = E.drop(index='random', level='mode').groupby(['arm', 'entity']).mean(); Rn = E.xs('random', level='mode'); main = 'cma_linear_pr_auc'
def sgn(x, d=3, star=''): return ('$+%.*f%s$' % (d, x, star)) if x >= 0 else ('$-%.*f%s$' % (d, -x, star))
def pfmt(p): return '$<0.001$' if p < 0.001 else ('%.2f' % p if p >= 0.01 else '%.3f' % p)
out = []
modes = ['cutoff', 'spike', 'speedup', 'noise', 'contextual', 'scale']; names = dict(cutoff='Cutoff', spike='Spike', speedup='Speed-up', noise='Noise', contextual='Contextual', scale='Scale')
rows = []
for md in modes:
    x = E.xs(md, level='mode'); c = x.loc[main].vus
    ru, rz, rr = paired(c, x.loc['uniform'].vus), paired(c, x.loc['zero_iter_linear'].vus), paired(c, Rn.loc[main].vus)
    rows.append((md, c.mean(), x.loc['best_single_pr_auc'].vus.mean(), ru, rz, rr))
pu, pz, pr = [holm([r[i]['p'] for r in rows]) for i in (3, 4, 5)]
out.append('%% tab:results-modes'); x = Rn
out.append(f"    Random (control) & {x.loc[main].vus.mean():.3f} & {x.loc['best_single_pr_auc'].vus.mean():.3f} & {sgn(paired(x.loc[main].vus, x.loc['uniform'].vus)['diff'])} & {sgn(paired(x.loc[main].vus, x.loc['zero_iter_linear'].vus)['diff'])} & --- \\\\")
out.append('    \\midrule')
for i, (md, c, b, ru, rz, rr) in enumerate(sorted(rows, key=lambda r: -r[1])):
    j = [r[0] for r in rows].index(md)
    f = lambda r, p: sgn(r['diff'], star=('^{\\ast}' if p[j] < 0.05 else ''))
    out.append(f"    {names[md]:<10} & {c:.3f} & {b:.3f} & {f(ru, pu)} & {f(rz, pz)} & {f(rr, pr)} \\\\")
out.append('%% tab:results-proxy (Holm over the four families)')
fam = {}
dsof = t.drop_duplicates('entity').set_index('entity').ds
for ds in ['SKAB', 'SMD', 'TSB-AD-M', 'UCR-Ind']:
    ents = [e for e in Pm.loc[main].index if dsof[e] == ds]
    fam[ds] = (len(ents), paired(Pm.loc[main].vus[ents], Pm.loc['best_single_pr_auc'].vus[ents]), paired(Pm.loc[main].vus[ents], Pm.loc['uniform'].vus[ents]))
pb = holm([fam[d][1]['p'] for d in fam]); pun = holm([fam[d][2]['p'] for d in fam])
for k, d in enumerate(fam):
    n, rb, ru = fam[d]; lab = 'UCR' if d == 'UCR-Ind' else d
    out.append(f"    {lab:<8} & {n} & {sgn(rb['diff'])} & {rb['W']}/{rb['L']} & {pfmt(pb[k])} & {sgn(ru['diff'])} & {pfmt(pun[k])} \\\\")
out.append('%% tab:results-shared')
Tr = pd.read_pickle(A + 'thesis_real.pkl')['t']; Re = Tr.groupby(['arm', 'entity']).vus.mean()
shared = sorted(set(Pm.loc[main].index) & set(Re.loc['cma_linear_pr_auc'].index))
gi = (Pm.loc[main].vus - Pm.loc['uniform'].vus).loc[shared]; gr = (Re.loc['cma_linear_pr_auc'] - Re.loc['uniform']).loc[shared]
for lab, g, cm, un in [('Injected (proxy-label study)', gi, Pm.loc[main].vus.loc[shared].mean(), Pm.loc['uniform'].vus.loc[shared].mean()), ('Real (real-label study)     ', gr, Re.loc['cma_linear_pr_auc'].loc[shared].mean(), Re.loc['uniform'].loc[shared].mean())]:
    r = paired(g, pd.Series(0.0, index=g.index)); out.append(f"    {lab} & {cm:.3f} & {un:.3f} & {sgn(g.mean())} & $[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]$ & {(g>0).sum()}/{(g<0).sum()} \\\\")
r = paired(gr, gi); out.append(f"    Real minus injected          & ---   & ---   & {sgn(r['diff'])} & $[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]$ & --- \\\\   % p={r['p']:.4f}")
if '--ga' in sys.argv:
    out.append('%% tab:results-base')
    ga = 'ga_rf_pr_auc'; comps = [ga, 'ges_replacement', 'greedy_forward_pr_auc', 'best_single_pr_auc', 'zero_iter_linear', 'uniform', 'random_k_subset']
    rr = {c: paired(Pm.loc[main].vus, Pm.loc[c].vus) for c in comps}; ph = dict(zip(comps, holm([rr[c]['p'] for c in comps])))
    nm = {main: 'CMA-ES linear', ga: 'GA-Ens (RF)', 'greedy_forward_pr_auc': 'Greedy forward', 'ges_replacement': 'GES with replacement', 'best_single_pr_auc': 'Best single', 'zero_iter_linear': 'Zero-iteration', 'uniform': 'Uniform', 'random_k_subset': 'Random $k$-subset'}
    for a in [main, 'zero_iter_linear', 'uniform', 'random_k_subset', 'greedy_forward_pr_auc', 'ges_replacement', 'best_single_pr_auc', ga]:
        f1 = Pm.loc[a].f1o.mean(); f1s = '%.3f' % f1 if f1 == f1 else '---'
        if a == main: out.append(f"    {nm[a]:<17} & {Pm.loc[a].vus.mean():.3f} & {Pm.loc[a].ap.mean():.3f} & {f1s} & ---      & ---                & ---      & {Rn.loc[a].vus.mean():.3f} \\\\")
        else: r = rr[a]; out.append(f"    {nm[a]:<17} & {Pm.loc[a].vus.mean():.3f} & {Pm.loc[a].ap.mean():.3f} & {f1s} & {sgn(r['diff'])} & $[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]$ & {pfmt(ph[a])} & {Rn.loc[a].vus.mean():.3f} \\\\")
print('\n'.join(out)); print('done')
