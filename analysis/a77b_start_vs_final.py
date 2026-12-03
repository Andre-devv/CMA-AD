"""Follow-up to a77: the decoded leave-one-out warm start (no search) against the cold CMA-ES result after 200 generations (stored cma_linear_ap, seed-averaged), paired over the 67 entities."""
import sys; sys.path.insert(0, '../analysis')
import a77_warmstart as W
from a73_harness import *
from common import paired
S = pd.DataFrame([W.start(e) for e in ENTS]).set_index('entity'); cold200 = W.T[W.T.arm == 'cma_linear_ap'].groupby('entity').vus.mean()
for lab, a, b in [('warm start without search minus cold CMA-ES (200 generations)', S.warm_vus, cold200), ('warm start without search minus uniform average', S.warm_vus, W.T[W.T.arm == 'uniform'].groupby('entity').vus.mean()), ('warm start without search minus Globally Best (a64 not reused)', None, None)][:2]:
    r = paired(a, b.loc[a.index]); print(f'{lab}: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.3f} (means {a.mean():.3f}, {b.mean():.3f})')
