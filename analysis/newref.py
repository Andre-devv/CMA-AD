"""Shim: corrected-pipeline real-label matrices and weights (from a48's thesis_real.pkl) in the shape the a24-a28 scripts expect."""
import numpy as np, pandas as pd
_D = pd.read_pickle('../analysis/thesis_real.pkl'); _t, _ref = _D['t'], _D['ref']
ents = sorted(_ref); idx = {e: i for i, e in enumerate(ents)}
_c1 = _t[(_t.arm == 'cma_linear_pr_auc') & (_t.seed == 1)].set_index('entity'); _g = _t[_t.arm == 'greedy_forward_pr_auc'].set_index('entity')
Wm = {'CMA-ES': np.stack([_c1.w[e] for e in ents]), 'Greedy': np.stack([_g.w[e] for e in ents])}
first = pd.DataFrame({'vus_window': _c1.vw, 'dataset': _c1.ds}).loc[ents]
def Z(e):
    r = _ref[e]; return {'base_model_predictions_train': r['Xtr'], 'y_true_train': r['ytr'], 'base_model_predictions_test': r['X'], 'y_true_test': r['y']}
