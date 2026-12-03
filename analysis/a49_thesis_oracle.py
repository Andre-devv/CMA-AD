"""Oracle, adjusted ceiling and gating capacity on the corrected pipeline (reference matrices from a48).
Run from CMA-AD/experiments, pinned."""
import sys; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings, cma; warnings.filterwarnings('ignore')
from scipy import stats
from scipy.special import expit
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from common import boot_ci
A = '../analysis/'; D = pd.read_pickle(A + 'thesis_real.pkl'); t, ref, te_ap = D['t'], D['ref'], D['te_ap']; ENT = sorted(ref)
Wd = lambda a: t[t.arm == a].groupby('entity').w.apply(list)
CM, GR, BS, BSF, CMA_AP, ZI = Wd('cma_linear_pr_auc'), Wd('greedy_forward_pr_auc'), Wd('best_single_pr_auc'), Wd('best_single'), Wd('cma_linear_ap'), Wd('zero_iter_linear')
def fit_lin(X, y, seed, starts=None, popsize=14, maxiter=60, ntop=2):
    starts = starts or [np.eye(10)[j] for j in range(10)] + [np.ones(10) / 10]; top = sorted(starts, key=lambda w: -AP(y, X @ w))[:ntop]; best, bw = -1, None
    for k, w0 in enumerate(top):
        es = cma.CMAEvolutionStrategy(np.sqrt(w0 + 1e-3), 0.15, {'popsize': popsize, 'maxiter': maxiter, 'seed': seed + k + 1, 'verbose': -9})
        while not es.stop():
            xs = es.ask(); ws = [np.square(x) / np.square(x).sum() for x in xs]; fs = [AP(y, X @ w) for w in ws]; es.tell(xs, [-f for f in fs]); j = int(np.argmax(fs))
            if fs[j] > best: best, bw = fs[j], ws[j]
    return bw, best
def gs(X, w, tau):
    from scipy.special import expit
    return (X * expit(10 * (X - tau))) @ w
def fit_gate(X, y, w0, seed):
    best, bp = AP(y, gs(X, w0, np.full(10, -5.0))), (w0, np.full(10, -5.0))
    for k, t0 in enumerate([-5.0, 0.5]):
        es = cma.CMAEvolutionStrategy(np.concatenate([np.sqrt(w0 + 1e-3), np.full(10, t0)]), 0.3, {'popsize': 16, 'maxiter': 80, 'seed': seed + k + 1, 'verbose': -9})
        while not es.stop():
            xs = es.ask(); ps = [(np.square(x[:10]) / np.square(x[:10]).sum(), x[10:]) for x in xs]; fs = [AP(y, gs(X, w, tt)) for w, tt in ps]; es.tell(xs, [-f for f in fs]); j = int(np.argmax(fs))
            if fs[j] > best: best, bp = fs[j], ps[j]
    return bp, best
def one(e):
    X, y = ref[e]['X'], ref[e]['y']; n = len(y); o = dict(entity=e)
    wo, o['oracle'] = fit_lin(X, y, 0, popsize=16, maxiter=80, ntop=3); o['w_oracle'] = wo
    (wg, tg), o['gate'] = fit_gate(X, y, wo, 0)
    for name, nb, k in [('tenths', 10, 2), ('halves2', 2, 2), ('twentieths', 20, 2), ('fold4', 20, 4)]:
        g = (np.arange(n) * nb // n) % k
        if min(y[g == i].sum() for i in range(k)) < 3: continue
        acc = {key: [] for key in ['leak', 'oracle', 'cma', 'greedy', 'bs', 'uniform', 'bsf', 'gate_l', 'gate_g']}; mains = []
        for i in range(k):
            te, tr = g == i, g != i; w, _ = fit_lin(X[tr], y[tr], 100 * i); mains.append(int(np.argmax(w)))
            acc['oracle'].append(AP(y[te], X[te] @ w)); wl, _ = fit_lin(X[te], y[te], 200 + i); acc['leak'].append(AP(y[te], X[te] @ wl))
            acc['cma'].append(np.mean([AP(y[te], X[te] @ v) for v in CM[e]])); acc['greedy'].append(AP(y[te], X[te] @ GR[e][0])); acc['bs'].append(AP(y[te], X[te] @ BS[e][0]))
            acc['uniform'].append(AP(y[te], X[te].mean(1))); acc['bsf'].append(np.mean([AP(y[te], X[te] @ v) for v in BSF[e]]))
            if name == 'tenths':
                (wg2, tg2), _ = fit_gate(X[tr], y[tr], w, 300 + i); acc['gate_l'].append(AP(y[te], X[te] @ w)); acc['gate_g'].append(AP(y[te], gs(X[te], wg2, tg2)))
        for key, v in acc.items():
            if v: o[f'{name}_{key}'] = np.mean(v)
        if name == 'tenths': o['tenths_same_main'] = int(mains[0] == mains[1])
    return o
o = pd.DataFrame(Parallel(n_jobs=4)(delayed(one)(e) for e in ENT)).set_index('entity'); o.to_pickle(A + 'thesis_oracle.pkl')
print('== adjusted ceiling, alternating tenths ==')
x = o.dropna(subset=['tenths_oracle']); print('n =', len(x))
for key, lab in [('leak', 'leaked'), ('oracle', 'adjusted'), ('cma', 'CMA-ES pr_auc'), ('greedy', 'greedy pr_auc'), ('bs', 'best single pr_auc'), ('uniform', 'uniform'), ('bsf', 'best single F1')]:
    d = x[f'tenths_{key}'] - x.tenths_oracle; ci = boot_ci(d.values); print(f'  {lab:<20} {x[f"tenths_{key}"].mean():.3f} | minus adjusted {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={stats.wilcoxon(d).pvalue if d.abs().sum() else 1:.3f}')
print('  margin adjusted ceiling over uniform %.3f | halves agree on main detector %.0f%%' % ((x.tenths_oracle - x.tenths_uniform).mean(), 100 * x.tenths_same_main.mean()))
for name, lab in [('halves2', 'first/second half'), ('twentieths', 'alternating twentieths'), ('fold4', '4-fold (fit 3/4)')]:
    y_ = o.dropna(subset=[f'{name}_oracle']); d = y_[f'{name}_cma'] - y_[f'{name}_oracle']; ci = boot_ci(d.values)
    print(f'  {lab:<24} n={len(y_)} ceiling {y_[f"{name}_oracle"].mean():.3f} CMA {y_[f"{name}_cma"].mean():.3f} uniform {y_[f"{name}_uniform"].mean():.3f} | CMA - ceiling {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={stats.wilcoxon(d).pvalue:.3f} | margin over uniform {(y_[f"{name}_oracle"] - y_[f"{name}_uniform"]).mean():.3f}')
print('\n== oracle on full test labels ==')
O = np.stack(o.w_oracle.values); print('  oracle PR-AUC %.3f (best single detector on test %.3f)' % (o.oracle.mean(), np.mean([te_ap[e].max() for e in o.index])))
def prof(W): S = -np.sort(-W, 1); return S[:, :3].mean(0).round(2), (W > 0.01).sum(1).mean(), (1 / np.square(W).sum(1)).mean()
Cs = np.stack([np.mean(CM[e], 0) for e in o.index]); print('  oracle profile', prof(O), '| CMA profile (seed-mean weights)', prof(np.stack([CM[e][0] for e in o.index])))
om = O.argmax(1)
def agree(Wlist):
    same = np.mean([np.mean([np.argmax(w) == om[i] for w in Wlist[e]]) for i, e in enumerate(o.index)])
    on = np.mean([np.mean([w[O[i] > 0.01].sum() / w.sum() for w in Wlist[e]]) for i, e in enumerate(o.index)])
    found = np.mean([np.mean([((w > 0.01) & (O[i] > 0.01)).sum() / max((O[i] > 0.01).sum(), 1) for w in Wlist[e]]) for i, e in enumerate(o.index)])
    return same, on, found
for lab, Wl in [('CMA pr_auc', CM), ('greedy pr_auc', GR), ('best single pr_auc', BS), ('CMA ap', CMA_AP), ('zero-iter', ZI)]:
    s, on, f = agree(Wl); print(f'  {lab:<20} same main as oracle {100*s:.0f}% | weight on oracle detectors {100*on:.0f}% | oracle detectors found {100*f:.0f}%')
print('  chance: weight on oracle detectors %.0f%% | found %.0f%%' % (100 * np.mean((O > 0.01).sum(1) / 10), 100 * np.mean([np.mean([(w > 0.01).sum() / 10 for w in CM[e]]) for e in o.index])))
from shared.metrics import get_range_vus_roc
from cma_es.fitness import _minmax
vw = t[t.arm == 'cma_linear_pr_auc'].groupby('entity').vw.first()
def ovus(X, y, w, win):
    from shared.metrics import get_range_vus_roc
    from cma_es.fitness import _minmax
    return get_range_vus_roc(_minmax(X @ w), y, win)['VUS_PR']
ov = Parallel(n_jobs=4)(delayed(ovus)(ref[e]['X'], ref[e]['y'], O[i], int(vw[e])) for i, e in enumerate(o.index))
print('  oracle VUS-PR %.3f' % np.mean(ov))
print('\n== gating capacity ==')
d = o.gate - o.oracle; ci = boot_ci(d.values); print('  fitted on test labels: linear %.3f gated %.3f gain %+.3f [%+.3f,%+.3f]' % (o.oracle.mean(), o.gate.mean(), d.mean(), ci[0], ci[1]))
h = o.dropna(subset=['tenths_gate_g']); dd = h.tenths_gate_g - h.tenths_gate_l; ci = boot_ci(dd.values); print('  held-out halves n=%d: linear %.3f gated %.3f gain %+.3f [%+.3f,%+.3f] p=%.3f' % (len(h), h.tenths_gate_l.mean(), h.tenths_gate_g.mean(), dd.mean(), ci[0], ci[1], stats.wilcoxon(dd).pvalue))
