"""Thesis numbers for the real-label study on the corrected pipeline (pool 20261008-231242).
Writes thesis_real.pkl (run table + reference matrices). Run from CMA-AD/experiments, pinned."""
import sys, json, csv, glob; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.metrics import average_precision_score as AP
from common import paired, holm, boot_ci
A = '../analysis/'
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']; SH = ['LOF','KNN','CBLOF','IFOR','RM','RNN','AE','HBOS','LODA','MCD']
m = json.load(open('pools/20261008-231242-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/real_label_suite.csv'))); R = []
for rid, r in zip(m, rows):
    s = json.load(open(f'runs/{rid}/status.json'))
    if s['phase'] != 'done': continue
    pe = s['results']['per_entity'][0]; g = r['run_id'].split('-')[0]
    if r['mode'] == 'ga_baseline': arm = f"ga_{r['meta_model_type']}_{r['fitness_metric']}"
    elif r['mode'] == 'naive_baseline': arm = r['baseline_type'] + ('_' + r['fitness'] if r['fitness'] else '')
    else: arm = f"cma_{r['config']}_{r['fitness']}" + ('_cap' if r['max_weight_share'] else '') + ('_10gen' if r['maxiter'] == '10' else '')
    w = pe.get('weights'); w = np.array([w.get(d, 0.0) for d in DET]) if isinstance(w, dict) else None
    R.append(dict(rid=rid, arm=arm, entity=r['entity'], ds=r['dataset'], seed=int(r['seed_base']), vus=pe['vus']['VUS_PR'] if pe.get('vus') else np.nan, ap=pe['test_pr_auc'], f1=pe['test_f1_transfer'],
                  w=w, wall=pe.get('total_wall_time_s') or pe.get('wall_time_s'), nev=pe.get('n_evals'), rss=pe.get('peak_rss_mb'), ngen=pe.get('n_generations'), cond=pe.get('cond_final'), vw=pe.get('vus_window')))
t = pd.DataFrame(R)
def tele(rid): return np.load(glob.glob(f'runs/{rid}/telemetry/**/*.npz', recursive=True)[0])
ref = {}
for r in t[(t.arm == 'cma_linear_pr_auc') & (t.seed == 1)].itertuples():
    z = tele(r.rid); ref[r.entity] = dict(Xtr=z['base_model_predictions_train'].astype(float), ytr=z['y_true_train'].astype(int), X=z['base_model_predictions_test'].astype(float), y=z['y_true_test'].astype(int))
ENT = sorted(ref); print('entities', len(ENT), '| runs', len(t))
te_ap = {e: np.array([AP(ref[e]['y'], ref[e]['X'][:, j]) for j in range(10)]) for e in ENT}
tr_ap = {e: np.array([AP(ref[e]['ytr'], ref[e]['Xtr'][:, j]) for j in range(10)]) for e in ENT}
pd.to_pickle(dict(t=t, ref=ref, te_ap=te_ap, tr_ap=tr_ap), A + 'thesis_real.pkl')
E = t.groupby(['arm', 'entity'])[['vus', 'ap', 'f1']].mean()
def P(a, b, met='vus'): return paired(E.loc[a][met], E.loc[b][met])
def fmt(r): return f"{r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] p={r['p']:.4f} W/L {r['W']}/{r['L']} n={r['n']}"
C = 'cma_linear_pr_auc'
print('\n=== T main: means over entities (seeds averaged) ===')
for a in [C, 'zero_iter_linear', 'uniform', 'greedy_forward', 'random_k_subset', 'best_single', 'ga_rf_pr_auc', 'ga_rf_ap']:
    x = E.loc[a]; print(f'  {a:<22} n={len(x)} VUS {x.vus.mean():.3f} PR {x.ap.mean():.3f} F1 {x.f1.mean():.3f}')
B = ['zero_iter_linear', 'uniform', 'greedy_forward', 'random_k_subset', 'best_single']; res = [P(C, b) for b in B]; ph = holm([r['p'] for r in res])
for b, r, p in zip(B, res, ph): print(f'  CMA - {b:<18} VUS {fmt(r)} Holm {p:.4f} | median {np.median((E.loc[C].vus - E.loc[b].vus).dropna()):+.3f}')
for b in B: print(f'  CMA - {b:<18} PR {fmt(P(C, b, "ap"))} | F1 {fmt(P(C, b, "f1"))}')
g48 = E.loc['ga_rf_pr_auc'].index; print('  CMA on GA-48: VUS %.3f PR %.3f F1 %.3f' % tuple(E.loc[C].loc[g48][['vus', 'ap', 'f1']].mean()))
rr = [P(C, 'ga_rf_pr_auc', m_) for m_ in ['vus', 'ap', 'f1']]; ph = holm([r['p'] for r in rr])
for m_, r, p in zip(['vus', 'ap', 'f1'], rr, ph): print(f'  CMA - GA(pr_auc) {m_}: {fmt(r)} Holm(3) {p:.4f}')
print('  GA(ap) VUS %.3f ; CMA - GA(ap) VUS %s' % (E.loc['ga_rf_ap'].vus.mean(), fmt(P(C, 'ga_rf_ap'))))
print('  GA failures:', 67 - len(g48), dict(t[t.entity.isin(set(ENT) - set(g48))].drop_duplicates('entity').ds.value_counts()))
print('\n=== T weight share (test-quality ranking of detectors per entity) ===')
def share(a, seed=None):
    x = t[t.arm == a]; out = []
    for r in x.itertuples():
        o = np.argsort(-te_ap[r.entity]); w = r.w / r.w.sum(); out.append((w[o[:3]].sum(), w[o[5:]].sum(), r.entity))
    o = pd.DataFrame(out, columns=['top3', 'worse', 'e']).groupby('e').mean(); return o.top3.mean(), o.worse.mean()
for a in ['greedy_forward_pr_auc', C, 'best_single_pr_auc', 'zero_iter_linear', 'uniform', 'random_k_subset']:
    s3, sw = share(a); print(f'  {a:<22} VUS {E.loc[a].vus.mean():.3f} top3 {100*s3:.0f}% worse half {100*sw:.0f}%')
print('  pool: best detector test PR-AUC %.3f, median %.3f, detectors below the anomaly rate (worse than random) per entity %.1f' % (np.mean([v.max() for v in te_ap.values()]), np.mean([np.median(v) for v in te_ap.values()]), np.mean([(te_ap[e] < ref[e]['y'].mean()).sum() for e in ENT])))
print('\n=== T selection (same objective) ===')
sz = lambda a: np.mean([(r.w > 0.01).sum() for r in t[t.arm == a].itertuples()])
for a in ['best_single', 'greedy_forward', 'best_single_ap', 'greedy_forward_ap', 'cma_linear_ap', 'best_single_pr_auc', 'greedy_forward_pr_auc', C]:
    x = E.loc[a]; print(f'  {a:<22} size {sz(a):.1f} VUS {x.vus.mean():.3f} PR {x.ap.mean():.3f} F1 {x.f1.mean():.3f}')
for f in ['pr_auc', 'ap', 'range_pr_auc', 'profiled_sigmoid_f1', 'f1']:
    for b in ['greedy_forward', 'best_single']:
        for met in ['vus', 'ap', 'f1']:
            r = P(f'cma_linear_{f}', f'{b}_{f}', met); d = (E.loc[f'cma_linear_{f}'][met] - E.loc[f'{b}_{f}'][met]).dropna()
            print(f'  CMA({f}) - {b}({f}) {met}: {fmt(r)} median {d.median():+.3f}')
# tie-rate of point-adjusted F1 selection is a property of the stored baseline; skipped
print('\n=== why the tie (exact PR-AUC objective, CMA-ES per seed) ===')
cm = t[t.arm == C]; gw = t[t.arm == 'greedy_forward_pr_auc'].set_index('entity').w; bw = t[t.arm == 'best_single_pr_auc'].set_index('entity').w
def main_det(w, e): c = np.flatnonzero(w >= w.max() - 1e-9); return c[np.argmax(tr_ap[e][c])]
ident = np.mean([set(np.flatnonzero(r.w > 0.01)) == set(np.flatnonzero(gw[r.entity] > 0.01)) for r in cm.itertuples()])
mainbs = np.mean([main_det(r.w, r.entity) == main_det(bw[r.entity], r.entity) for r in cm.itertuples()])
print(f'  sizes: greedy {sz("greedy_forward_pr_auc"):.1f} CMA {sz(C):.1f} | identical sets {100*ident:.0f}% | CMA main = best single pick {100*mainbs:.0f}%')
dv = E.loc[C].vus; print('  |VUS diff|>0.10: vs best single %.0f%%, vs greedy %.0f%%' % (100 * ((dv - E.loc['best_single_pr_auc'].vus).abs() > .1).mean(), 100 * ((dv - E.loc['greedy_forward_pr_auc'].vus).abs() > .1).mean()))
d = dv - E.loc['greedy_forward_pr_auc'].vus; print('  CMA vs greedy: better on %d by %.3f, worse on %d by %.3f' % ((d > 0).sum(), d[d > 0].mean(), (d < 0).sum(), -d[d < 0].mean()))
rk = lambda e, j: int(stats.rankdata(-te_ap[e])[j])
for lab, src in [('best single', lambda e: [bw[e]]), ('greedy main', lambda e: [gw[e]]), ('CMA main', lambda e: list(cm[cm.entity == e].w))]:
    v = [np.mean([rk(e, main_det(w, e)) for w in src(e)]) for e in ENT]; tp = [np.mean([rk(e, main_det(w, e)) <= 3 for w in src(e)]) for e in ENT]
    print(f'  {lab:<12} mean test rank {np.mean(v):.1f} | among top3 {100*np.mean(tp):.0f}%')
u = E.loc['uniform'].vus; print('  best single share of CMA gain over uniform (VUS): %.0f%%' % (100 * (E.loc['best_single_pr_auc'].vus - u).mean() / (dv - u).mean()))
print('  best single detector inside CMA ensemble: %.0f%%' % (100 * np.mean([r.w[main_det(bw[r.entity], r.entity)] > 0.01 for r in cm.itertuples()])))
eq = [(AP(ref[r.entity]['y'], ref[r.entity]['X'] @ ((r.w > 0.01) / (r.w > 0.01).sum())) - AP(ref[r.entity]['y'], ref[r.entity]['X'] @ r.w), r.entity) for r in cm.itertuples()]
eq = pd.DataFrame(eq, columns=['d', 'e']).groupby('e').d.mean(); ci = boot_ci(eq.values); print('  equal weights on CMA set minus CMA weights (PR-AUC): %+.3f [%+.3f,%+.3f] p=%.3f' % (eq.mean(), ci[0], ci[1], stats.wilcoxon(eq).pvalue))
trc = pd.Series([AP(ref[r.entity]['ytr'], ref[r.entity]['Xtr'] @ r.w) for r in cm.itertuples()], index=cm.entity).groupby(level=0).mean(); trg = pd.Series({e: AP(ref[e]['ytr'], ref[e]['Xtr'] @ gw[e]) for e in ENT}); trb = pd.Series({e: AP(ref[e]['ytr'], ref[e]['Xtr'] @ bw[e]) for e in ENT})
print('  train PR-AUC: CMA %.3f greedy %.3f best single %.3f | CMA>=greedy on %d/67' % (trc.mean(), trg.mean(), trb.mean(), (trc >= trg - 1e-9).sum()))
def prof(W):
    S = -np.sort(-W, 1); return (W > 0.01).sum(1).mean(), S[:, 0].mean(), S[:, :2].sum(1).mean(), (1 / np.square(W).sum(1)).mean()
for a in [C, 'cma_linear_ap', 'greedy_forward_pr_auc', 'greedy_forward_ap']:
    W = np.stack([w / w.sum() for w in t[t.arm == a].w]); print('  profile %-22s detectors>0.01 %.1f largest %.2f top2 %.2f effective %.1f' % ((a,) + prof(W)))
print('\n=== transfer train->test ===')
rho = [stats.spearmanr(tr_ap[e], te_ap[e])[0] for e in ENT]; same = [tr_ap[e].argmax() == te_ap[e].argmax() for e in ENT]
print('  rank corr train-test detector PR-AUC %.2f | same best detector %.0f%%' % (np.nanmean(rho), 100 * np.mean(same)))
print('\n=== fitness ablation (linear) ===')
for f in ['range_pr_auc', 'pr_auc', 'ap', 'profiled_sigmoid_f1', 'f1']:
    a = f'cma_linear_{f}'; x = t[t.arm == a]; print(f'  {f:<20} VUS {E.loc[a].vus.mean():.3f} PR {E.loc[a].ap.mean():.3f} F1 {E.loc[a].f1.mean():.3f} wall {x.wall.mean():.1f}s evals {x.nev.mean():.0f}')
cmp = [('ap', 'f1'), ('range_pr_auc', 'ap'), ('pr_auc', 'ap'), ('ap', 'profiled_sigmoid_f1'), ('range_pr_auc', 'pr_auc')]; rr = [P(f'cma_linear_{a}', f'cma_linear_{b}') for a, b in cmp]; ph = holm([r['p'] for r in rr])
for (a, b), r, p in zip(cmp, rr, ph): print(f'  {a} - {b} VUS {fmt(r)} Holm {p:.4f} | F1 {fmt(P(f"cma_linear_{a}", f"cma_linear_{b}", "f1"))}')
print('\n=== encodings ===')
for f in ['ap', 'range_pr_auc', 'profiled_sigmoid_f1', 'f1']:
    for enc in ['polynomial', 'threshold']:
        a, b = f'cma_{enc}_{f}', f'cma_linear_{f}'; r = P(a, b); ev = t[t.arm == a].nev.mean() / t[t.arm == b].nev.mean()
        print(f'  {enc}-{f} minus linear: VUS {fmt(r)} | PR {fmt(P(a, b, "ap"))} | evals x{ev:.1f}')
same_w = np.mean([np.allclose(a_.w, b_.w, atol=1e-3) for a_, b_ in zip(t[t.arm == 'cma_polynomial_ap'].sort_values(['entity', 'seed']).itertuples(), t[t.arm == 'cma_linear_ap'].sort_values(['entity', 'seed']).itertuples())])
print('  polynomial linear part identical to linear (same seed): %.0f%% of runs' % (100 * same_w))
print('\n=== cap and budget (AP surrogate) ===')
print(f"  sizes: ap {sz('cma_linear_ap'):.1f} cap {sz('cma_linear_ap_cap'):.1f} 10gen {sz('cma_linear_ap_10gen'):.1f}")
for b in ['cma_linear_ap_cap', 'cma_linear_ap_10gen']:
    for met in ['vus', 'ap', 'f1']: print(f'  ap - {b} {met}: {fmt(P("cma_linear_ap", b, met))}')
print('\n=== GA meta-learners (AP fitness), 48 entities ===')
GA = ['ga_rf_ap', 'ga_svm_ap', 'ga_gbm_ap', 'ga_lr_ap']; ents = [set(E.loc[g].index) for g in GA]; print('  same failing entities:', all(s == ents[0] for s in ents), len(ents[0]))
rr = [P('cma_linear_ap', g, 'ap') for g in GA]; ph = holm([r['p'] for r in rr]); rv = [P('cma_linear_ap', g, 'vus') for g in GA]; phv = holm([r['p'] for r in rv])
for g, r, p, v, pv in zip(GA, rr, ph, rv, phv):
    x = E.loc[g]; print(f'  {g:<10} VUS {x.vus.mean():.3f} PR {x.ap.mean():.3f} F1 {x.f1.mean():.3f} time {t[t.arm == g].wall.mean():.1f}s | CMA-GA PR {r["diff"]:+.3f} Holm {p:.4f} | VUS {v["diff"]:+.3f} [{v["ci"][0]:+.3f},{v["ci"][1]:+.3f}] Holm {pv:.4f}')
x = E.loc['cma_linear_ap'].loc[list(ents[0])]; print('  CMA(ap) on 48: VUS %.3f PR %.3f F1 %.3f time %.1fs' % (x.vus.mean(), x.ap.mean(), x.f1.mean(), t[(t.arm == 'cma_linear_ap') & t.entity.isin(ents[0])].wall.mean()))
print('  RF - GBM PR', fmt(P('ga_rf_ap', 'ga_gbm_ap', 'ap')), '| RF - LR VUS', fmt(P('ga_rf_ap', 'ga_lr_ap')), 'PR', fmt(P('ga_rf_ap', 'ga_lr_ap', 'ap')), '| RF - SVM VUS', fmt(P('ga_rf_ap', 'ga_svm_ap')))
print('\n=== efficiency ===')
for a in ['cma_linear_ap', C, 'ga_rf_ap', 'greedy_forward_pr_auc', 'uniform']:
    x = t[t.arm == a]; print(f'  {a:<22} wall {x.wall.mean():.1f}s evals {x.nev.mean():.0f} peak RSS {x.rss.mean():.0f} MB')
print('\n=== convergence (AP surrogate, decoded mean per generation) ===')
G = [1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200]; rows_ = []
for r in t[t.arm == 'cma_linear_ap'].itertuples():
    z = tele(r.rid); W = z['mean_w_history']; fb = z['fit_best_so_far']; n = len(W); X, y, Xtr, ytr = ref[r.entity]['X'], ref[r.entity]['y'], ref[r.entity]['Xtr'], ref[r.entity]['ytr']; o = dict(e=r.entity, seed=r.seed)
    for g in G: w = W[min(g, n) - 1]; o[f'te{g}'] = AP(y, X @ w) if w.sum() > 0 else np.nan; o[f'tr{g}'] = AP(ytr, Xtr @ w) if w.sum() > 0 else np.nan
    stop = n
    for g in range(20, n):
        if fb[g] - fb[g - 20] <= 0.01 * abs(fb[g - 20]): stop = g + 1; break
    o['stop'] = stop; o['te_stop'] = AP(y, X @ W[stop - 1]); rows_.append(o)
cv = pd.DataFrame(rows_); ce = cv.groupby('e').mean(); ce.to_pickle(A + 'traj_entity_v2.pkl')
print('  test PR-AUC by gen:', {g: round(ce[f'te{g}'].mean(), 3) for g in G}); print('  train by gen:', {g: round(ce[f'tr{g}'].mean(), 3) for g in G})
for g in [10, 20, 50]: d = ce[f'te{g}'] - ce['te200']; ci = boot_ci(d.values); print(f'  gen{g} - gen200: {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={stats.wilcoxon(d).pvalue:.3f}')
d = ce.te_stop - ce.te200; print('  stall rule N=20: median stop gen %d | cost mean %+.3f worst entity %+.3f' % (cv.stop.median(), d.mean(), d.min()))
print('\n=== interpretability ===')
cmA = t[t.arm == 'cma_linear_ap']; cor = []
for e, g in cmA.groupby('entity'):
    W = np.stack(g.w); cc = [np.corrcoef(W[i], W[j])[0, 1] for i in range(len(W)) for j in range(i + 1, len(W)) if W[i].std() > 0 and W[j].std() > 0]; cor.append(np.median(cc) if cc else np.nan)
print('  seed weight correlation median %.2f' % np.nanmedian(cor))
szv = pd.DataFrame({'n': [(w > 0.01).sum() for w in cmA.w], 'vus': cmA.vus.values, 'e': cmA.entity.values})
print('  size vs VUS across entities rho %.2f | within entity mean rho %.2f' % (stats.spearmanr(szv.groupby('e').n.mean(), szv.groupby('e').vus.mean())[0], np.nanmean([stats.spearmanr(g.n, g.vus)[0] for _, g in szv.groupby('e') if g.n.nunique() > 1])))
iu = np.triu_indices(10, 1); cc = []
for r in cmA.itertuples():
    z = tele(r.rid); cc.append(dict(e=r.entity, seed=r.seed, cf=z['corr_final'][iu], sc=np.nan_to_num(stats.spearmanr(ref[r.entity]['Xtr']).correlation)[iu], cond=r.cond))
cc = pd.DataFrame(cc); agree = cc.apply(lambda r: stats.spearmanr(r.cf, r.sc)[0], axis=1).groupby(cc.e).mean(); ci = boot_ci(agree.dropna().values)
print('  corr_final vs detector score corr: %+.2f [%+.2f,%+.2f]' % (agree.mean(), ci[0], ci[1]))
seedrep = [np.nanmean([stats.spearmanr(a_, b_)[0] for i, a_ in enumerate(g.cf) for b_ in list(g.cf)[i + 1:]]) for _, g in cc.groupby('e')]; print('  seed reproducibility of corr_final %.2f | median condition number %.1e' % (np.nanmean(seedrep), cc.cond.median()))
s1 = cc[cc.seed == 1].set_index('e').cf; be = [stats.spearmanr(s1.iloc[i], s1.iloc[j])[0] for i in range(len(s1)) for j in range(i + 1, len(s1))]; print('  between-entity corr_final similarity %.2f' % np.nanmean(be))
