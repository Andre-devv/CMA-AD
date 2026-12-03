"""Injected-label study: CMA-ES linear test VUS-PR per seed (six informative modes, mean per entity, then over
120 entities), from a81_mo.pkl. Shows that seed 42, the only seed of the injection-rate sweep (a90), lies above
the five-seed mean. Used for Appendix sec:app-inject-rate."""
import pandas as pd, warnings; warnings.filterwarnings('ignore')
t = pd.read_pickle('../analysis/a81_mo.pkl')
c = t[(t['mode'] != 'random') & t.arm.isin(['cma_linear_pr_auc', 'cma_linear_ap'])]
for a, g in c.groupby('arm'):
    per = {s: round(x.groupby('entity').vus.mean().mean(), 3) for s, x in g.groupby('seed')}
    oth = g[g.seed != 42].groupby('entity').vus.mean().mean()
    print(f"{a:<20} per seed {per} | five-seed mean {g.groupby('entity').vus.mean().mean():.3f} | seeds 43-46 {oth:.3f}")
