"""Why does train not transfer? (1) time structure of per-event detector quality, (2) transfer vs number of
training events, (3) blend of CMA-ES weights with uniform. Stored scores only."""
import sys; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
from common import *
import glob, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from shared.metrics import get_range_vus_roc
from cma_es.fitness import _minmax
from newref import Wm, ents, idx, first, Z

LAM = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]; LAMV = [0, .25, .5, .75, 1]
def events(y):
    d = np.diff(np.concatenate([[0], y, [0]])); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
def ev_quality(X, y):
    neg = y == 0; out = []
    for a, b in events(y):
        m = neg.copy(); m[a:b] = True; yy = np.zeros(len(y), int); yy[a:b] = 1
        out.append(((a + b) / 2 / len(y), np.array([AP(yy[m], X[m, j]) for j in range(10)])))
    return out
def one(e):
    z = Z(e); Xt, yt = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int)
    X, y = z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int); w = Wm['CMA-ES'][idx[e]]; u = np.ones(10) / 10; vw = int(first.vus_window[e])
    o = dict(entity=e, ntr=len(events(yt)), nte=len(events(y)), ntrpos=int(yt.sum()))
    atr = np.array([AP(yt, Xt[:, j]) for j in range(10)]); ate = np.array([AP(y, X[:, j]) for j in range(10)]); o['rho_tr_te'] = stats.spearmanr(atr, ate)[0]; o['same_best'] = int(atr.argmax() == ate.argmax())
    for l in LAM: o[f'ap{l}'] = AP(y, X @ (l * w + (1 - l) * u))
    for l in LAMV: o[f'vus{l}'] = get_range_vus_roc(_minmax(X @ (l * w + (1 - l) * u)), y, vw)['VUS_PR']
    # pairwise event similarity
    pairs = []
    qe = ev_quality(X, y)[:40]; qt = ev_quality(Xt, yt)[:40]
    for i in range(len(qe)):
        for j in range(i + 1, len(qe)):
            pairs.append(dict(entity=e, kind='test-test', gap=abs(qe[i][0] - qe[j][0]), adj=int(j == i + 1), rho=stats.spearmanr(qe[i][1], qe[j][1])[0], same=int(qe[i][1].argmax() == qe[j][1].argmax())))
    for i in range(len(qt)):
        for j in range(i + 1, len(qt)):
            pairs.append(dict(entity=e, kind='train-train', gap=abs(qt[i][0] - qt[j][0]), adj=int(j == i + 1), rho=stats.spearmanr(qt[i][1], qt[j][1])[0], same=int(qt[i][1].argmax() == qt[j][1].argmax())))
    for a in qt:
        for b in qe: pairs.append(dict(entity=e, kind='train-test', gap=np.nan, adj=0, rho=stats.spearmanr(a[1], b[1])[0], same=int(a[1].argmax() == b[1].argmax())))
    return o, pairs
res = Parallel(n_jobs=4)(delayed(one)(e) for e in ents); t = pd.DataFrame([a for a, _ in res]).set_index('entity'); p = pd.DataFrame([x for _, b in res for x in b])
pd.to_pickle(dict(t=t, p=p), '../analysis/transfer_diag_v2.pkl')
print('== (1) per-event detector quality: similarity between events (entity-level means) ==')
print('events per series: train median %d, test median %d' % (t.ntr.median(), t.nte.median()))
for k in ['test-test', 'train-train', 'train-test']:
    g = p[p.kind == k].groupby('entity')[['rho', 'same']].mean(); print(f'{k:<12} n entities {len(g):<3} rank corr of detector quality {g.rho.mean():+.2f} | same best detector {100*g.same.mean():.0f}%')
tt = p[p.kind == 'test-test']; g = tt.groupby(['entity', 'adj'])[['rho', 'same']].mean().unstack('adj').dropna()
print('test events, adjacent vs non-adjacent (n=%d entities with both): rho %.2f vs %.2f (p=%.3f) | same best %.0f%% vs %.0f%% (p=%.3f)' % (len(g), g[('rho', 1)].mean(), g[('rho', 0)].mean(), stats.wilcoxon(g[('rho', 1)] - g[('rho', 0)]).pvalue, 100 * g[('same', 1)].mean(), 100 * g[('same', 0)].mean(), stats.wilcoxon(g[('same', 1)] - g[('same', 0)]).pvalue))
rg = tt.groupby('entity').filter(lambda x: len(x) >= 6).groupby('entity').apply(lambda x: stats.spearmanr(x.gap, x.rho)[0]).dropna()
print('within-entity corr(time gap, similarity): mean %+.2f, median %+.2f, n=%d, sign test p=%.3f' % (rg.mean(), rg.median(), len(rg), stats.wilcoxon(rg).pvalue))
c = p[p.kind == 'train-test'].groupby('entity').rho.mean(); w_ = tt.groupby('entity').rho.mean(); k = c.index.intersection(w_.index)
print('same series: train-test similarity %.2f vs test-test similarity %.2f (n=%d, p=%.3f)' % (c[k].mean(), w_[k].mean(), len(k), stats.wilcoxon(c[k] - w_[k]).pvalue))
print('\n== (2) transfer vs number of training events ==')
gain = t['ap1'] - t['ap0']
print('rho(#train events, train-test rank corr of detectors) = %+.2f (p=%.3f)' % stats.spearmanr(t.ntr, t.rho_tr_te, nan_policy='omit'))
print('rho(#train events, CMA-ES gain over uniform PR-AUC) = %+.2f (p=%.3f)' % stats.spearmanr(t.ntr, gain))
for lab, m in [('1 event', t.ntr == 1), ('2-3', (t.ntr >= 2) & (t.ntr <= 3)), ('4-9', (t.ntr >= 4) & (t.ntr <= 9)), ('10+', t.ntr >= 10)]:
    print(f'  {lab:<8} n={m.sum():<3} train-test rank corr {t.rho_tr_te[m].mean():+.2f} | same best {100*t.same_best[m].mean():.0f}% | CMA-ES {t.ap1[m].mean():.3f} uniform {t.ap0[m].mean():.3f} gain {gain[m].mean():+.3f} | VUS gain {(t["vus1"]-t["vus0"])[m].mean():+.3f}')
print('\n== (3) blend lambda*CMA-ES + (1-lambda)*uniform ==')
print('PR-AUC:', ' '.join(f'{l}:{t[f"ap{l}"].mean():.3f}' for l in LAM)); print('VUS-PR:', ' '.join(f'{l}:{t[f"vus{l}"].mean():.3f}' for l in LAMV))
for l in [.5, .75]:
    v = paired(t[f'vus{l}'], t['vus1']); print(f'  VUS lambda={l} minus pure CMA-ES: {v["diff"]:+.3f} CI[{v["ci"][0]:+.3f},{v["ci"][1]:+.3f}] p={v["p"]:.3f} W/L {v["W"]}/{v["L"]}')
best = t[[f'ap{l}' for l in LAM]].values.argmax(1); print('per-series best lambda (PR-AUC): share at 0: %.0f%%, interior: %.0f%%, at 1: %.0f%% ; oracle-lambda PR-AUC %.3f' % (100 * (best == 0).mean(), 100 * ((best > 0) & (best < 10)).mean(), 100 * (best == 10).mean(), t[[f'ap{l}' for l in LAM]].max(1).mean()))
