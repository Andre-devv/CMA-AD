"""Per-source robustness of the real-label methods (Results, per-source paragraph): largest and mean deficit
of each method to the best method of a source. GA-Ens is excluded from both the reference set and the
comparison, because it cannot be fitted on every entity. Also: CMA-ES minus uniform per source (sign count, Wilcoxon,
bootstrap CI over the 13 sources). Reuses the per-source table of a53. Run from anywhere."""
import sys; sys.path.insert(0, '../analysis')
import runpy, contextlib, io
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.savefig = lambda *a, **k: None; plt.Figure.savefig = lambda *a, **k: None  # do not overwrite the thesis figure
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('../analysis/a53_per_source.py')
S = g['S']
for excl in (True, False):
    T = S.drop(columns='GA-Ens') if excl else S
    gap = T.max(axis=1).values[:, None] - T.values
    print('== deficit to the best method per source,', 'GA-Ens excluded ==' if excl else 'GA-Ens included ==')
    for j, c in enumerate(T.columns):
        print(f'  {c:<12} largest {gap[:, j].max():.3f} | mean {gap[:, j].mean():.3f}')
from scipy import stats
from common import boot_ci
d = (S['CMA-ES'] - S['Uniform']); ci = boot_ci(d.values)
print(f'== CMA-ES minus uniform per source (n={len(d)}) ==\n  ahead on {(d > 0).sum()} of {len(d)} | mean {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] | Wilcoxon p={stats.wilcoxon(d).pvalue:.3f}')
