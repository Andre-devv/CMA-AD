import pickle, json, re, numpy as np, pandas as pd
from scipy import stats
def real_arm(r):
    if r['mode'] == 'ga_baseline': return 'ga_' + str(r['meta'])
    if r['mode'] == 'naive_baseline': return r['baseline']
    if r['pool'] == 'real':
        if r['mws'] == r['mws'] and r['mws']: return 'cmaes_linear_capped'
        if r['maxiter'] == 10: return 'cmaes_linear_100evals'
        return 'cmaes_linear'
    return f"{r['config']}{'+cap' if (r['mws']==r['mws'] and r['mws']) else ''}" + (f"_{r['fitness']}" if r['pool']=='abl' else '')
def cluster(ds, ent):
    """Source collection: TSB-AD-M entities come from ~12 source datasets; WADI/SWAT
    'entities' are chunks of ONE continuous attack run each."""
    if ds != 'TSB-AD-M': return ds
    m = re.match(r'\d+_([A-Za-z0-9]+)_id', ent); return 'TSB:' + (m.group(1) if m else ent)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return adj
def boot_ci(d, clusters=None, B=10000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    if clusters is None:
        idx = rng.integers(0, len(d), (B, len(d))); m = d[idx].mean(1)
    else:
        cl = pd.Series(clusters).values; u = np.unique(cl); groups = [d[cl == c] for c in u]; m = np.empty(B)
        for b in range(B):
            pick = rng.integers(0, len(u), len(u)); m[b] = np.concatenate([groups[i] for i in pick]).mean()
    return np.percentile(m, [2.5, 97.5])
def paired(a, b, clusters=None):
    """a, b: Series indexed by entity. Entity-level Wilcoxon + bootstrap CI (+cluster CI and cluster sign test)."""
    c = a.index.intersection(b.index); d = (a[c] - b[c]).values
    out = dict(n=len(c), diff=d.mean(), W=int((d > 0).sum()), L=int((d < 0).sum()),
               p=stats.wilcoxon(d).pvalue if np.any(d != 0) else np.nan, ci=boot_ci(d))
    if clusters is not None:
        cl = clusters[c]; out['cci'] = boot_ci(d, cl.values)
        cm = pd.Series(d, index=c).groupby(cl.values).mean()
        out['nclus'] = len(cm); out['clusW'] = int((cm > 0).sum())
        out['clus_p'] = stats.wilcoxon(cm.values).pvalue if len(cm) >= 6 else np.nan
    return out
