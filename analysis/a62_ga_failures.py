"""Why GA-Ens cannot be fitted on some real-label entities (Results 6.6.1, Setup, abstract): GA-Ens needs an
anomaly on both sides of a chronological cut of the training split that leaves 5 to 50 % for validation
(ga_rf/ensemble_ga.py, split_train_validation). Per failing entity: number of anomalous events in the training split
and whether any admissible cut has anomalies on both sides. Input thesis_real.pkl (a48). Run from anywhere."""
import numpy as np, pandas as pd
d = pd.read_pickle('../analysis/thesis_real.pkl'); t, ref = d['t'], d['ref']
ev = lambda y: int((np.diff(np.r_[0, np.asarray(y).astype(int)]) == 1).sum())
def splittable(y):
    y = np.asarray(y).astype(int); n = len(y)
    return any(y[:int(round(n * (1 - f)))].sum() > 0 and y[int(round(n * (1 - f))):].sum() > 0 for f in np.linspace(0.05, 0.5, 451))
for arm in ('ga_rf_pr_auc', 'ga_rf_ap'):
    ok = set(t[(t.arm == arm) & t.vus.notna()].entity); fail = sorted(set(ref) - ok)
    E = pd.Series({e: ev(ref[e]['ytr']) for e in ref})
    print(f'{arm}: fitted {len(ok)} | failed {len(fail)} | failed with one training event {(E[fail] == 1).sum()} | '
          f'failed entities with an admissible cut {sum(splittable(ref[e]["ytr"]) for e in fail)} | fitted entities without one {sum(not splittable(ref[e]["ytr"]) for e in ok)}')
