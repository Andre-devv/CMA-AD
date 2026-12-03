"""Does detector quality on OTHER labeled series predict a series' own test quality? Leave-one-series-out,
compared with the series' own training labels. Stored scores only."""
import sys; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
from common import *
import glob, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from newref import Wm, ents, idx, first, Z

def one(e):
    z = Z(e); Xt, yt, X, y = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int), z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int)
    return np.array([AP(yt, Xt[:, j]) for j in range(10)]), np.array([AP(y, X[:, j]) for j in range(10)]), AP(y, X.mean(1))
res = Parallel(n_jobs=4)(delayed(one)(e) for e in ents); TR = np.stack([a for a, _, _ in res]); TE = np.stack([b for _, b, _ in res]); UNI = np.array([c for _, _, c in res])
cl = np.array([cluster(first.dataset[e], e) for e in ents]); rank = lambda A: np.apply_along_axis(stats.rankdata, 1, A)
RTR, RTE = rank(TR), rank(TE); ALL = (RTR + RTE) / 2; n = len(ents); rows = []
for i in range(n):
    same = (cl == cl[i]) & (np.arange(n) != i); oth = np.arange(n) != i; sig = {'own training labels': RTR[i]}
    sig['other series, same source'] = ALL[same].mean(0) if same.any() else None
    sig['other series, all sources'] = ALL[oth].mean(0)
    sig['other series, different sources only'] = ALL[oth & (cl != cl[i])].mean(0)
    if same.any():
        sig['own labels + same source'] = stats.rankdata(RTR[i]) + stats.rankdata(sig['other series, same source'])
        for k in [1, 2, 3, 5]:
            if same.sum() >= k: pass
    rk = (-TE[i]).argsort().argsort() + 1
    for k, v in sig.items():
        if v is None: continue
        j = int(np.argmax(v)); rows.append(dict(entity=ents[i], cl=cl[i], nsame=int(same.sum()), signal=k, rho=stats.spearmanr(v, TE[i])[0], top3=int(rk[j] <= 3), pick=TE[i, j], uni=UNI[i], best=TE[i].max()))
t = pd.DataFrame(rows); t.to_pickle('../analysis/cross_series_v2.pkl')
print('sources:', dict(pd.Series(cl).value_counts()))
def show(g, lab):
    print(f'\n== {lab} =='); print(f"{'signal':<38} {'rho with own test quality':<28} top-3 hit   PR-AUC of pick")
    for k, x in g.groupby('signal', sort=False):
        ci = boot_ci(x.rho.dropna().values); print(f"{k:<38} {x.rho.mean():+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={len(x):<6} {100*x.top3.mean():>5.0f}%      {x.pick.mean():.3f}")
    print(f"(uniform average {g.drop_duplicates('entity').uni.mean():.3f} | best detector, oracle {g.drop_duplicates('entity').best.mean():.3f})")
has = t[t.nsame > 0]; show(has, f'series with at least one other series from the same source (n={has.entity.nunique()})')
tsb = has[has.cl.str.startswith('TSB')]; show(tsb, f'TSB-AD-M only, independent series (n={tsb.entity.nunique()})')
p = has.pivot(index='entity', columns='signal', values='rho'); v = paired(p['other series, same source'], p['own training labels']); print('\nsame source minus own labels (rho): %+.2f CI[%+.2f,%+.2f] p=%.3f' % (v['diff'], *v['ci'], v['p']))
v = paired(p['own labels + same source'], p['own training labels']); print('combined minus own labels (rho): %+.2f CI[%+.2f,%+.2f] p=%.3f' % (v['diff'], *v['ci'], v['p']))
q = has.pivot(index='entity', columns='signal', values='pick'); 
for a in ['other series, same source', 'own labels + same source']:
    v = paired(q[a], q['own training labels']); print(f'{a} minus own labels (PR-AUC of pick): %+.3f CI[%+.3f,%+.3f] p=%.3f W/L %d/%d' % (v['diff'], *v['ci'], v['p'], v['W'], v['L']))
print('\nby number of other same-source series:'); s = has[has.signal == 'other series, same source']
for lab, m in [('1-2', s.nsame <= 2), ('3-6', (s.nsame >= 3) & (s.nsame <= 6)), ('7+', s.nsame >= 7)]: print(f'  {lab:<4} n={m.sum():<3} rho {s.rho[m].mean():+.2f} | top-3 {100*s.top3[m].mean():.0f}% | pick {s.pick[m].mean():.3f}')
