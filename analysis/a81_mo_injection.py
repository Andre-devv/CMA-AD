"""Injected-label study with all objectives and encodings (pool 20261031-holdout-multiobjective, finished through 20261031-holdout-multiobjective-resume),
next to the label-free arms and GA-Ens of the earlier pool 20261010-075221 (a50 loader). Same 120 entities, seven injection modes, seeds 42-46.
Per run: VUS-PR on the real test anomalies, PR-AUC, composite event F1 at the best test threshold (stored as test_f1_composite_oracle, oracle F1).
Seeds are averaged per entity, then the six informative modes are pooled per entity (random mode = control, reported separately). Paired Wilcoxon,
Holm, 95 % bootstrap intervals over entities (common.paired). Optional GA-Ens with exact PR-AUC from pool 20261101-holdout-ga-prauc (--ga).
Run from CMA-AD/experiments, pinned."""
import sys, json, csv, os, glob; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from common import paired, holm
A = '../analysis/'
ENT = json.load(open('proxy_holdout_entities.json'))['entity_sets']
SHORT = {'f1': 'f1', 'sig': 'sigmoid_f1', 'prauc': 'pr_auc', 'range': 'range_pr_auc', 'ap': 'ap'}


def row(rid, arm, ds, mode, seed, pe):
    return dict(arm=arm, ds=ds, mode=mode, seed=int(seed), entity=pe['entity'], vus=(pe.get('vus') or {}).get('VUS_PR', np.nan),
                ap=pe['test_pr_auc'], f1o=pe.get('test_f1_composite_oracle'), w=pe.get('weights'))


def load_old():
    m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv'))); R = []
    for rid, r in zip(m, rows):
        res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
        arm = {'dataset': f"cma_{r['config']}" + ('_cap' if r['max_weight_share'] else '') + '_ap', 'ga_baseline': 'ga_rf_ap'}.get(r['mode'], r['baseline_type'])
        for pe in res.get('per_entity') or []: R.append(row(rid, arm, r['dataset'], r['inject_mode'], r['seed_base'], pe))
    return R


def load_new(pool, prefix):
    R = []
    for rid in json.load(open(f'pools/{pool}/manifest.json'))['runs']:
        body = rid[len(prefix) + 1:]
        ds = next(d for d in sorted(ENT, key=len, reverse=True) if body.startswith(d + '-')); rest = body[len(ds) + 1:].split('-')
        mode, seed = rest[0], rest[1][1:]; tail = rest[2:]
        if prefix == 'HOLDGA': arm = 'ga_rf_pr_auc'
        elif tail[0] in ('linear', 'threshold', 'polynomial'): arm = f'cma_{tail[0]}_{SHORT[tail[1]]}'
        else: arm = f"{'_'.join(tail[:-1])}_{SHORT[tail[-1]]}"
        res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
        for pe in res.get('per_entity') or []: R.append(row(rid, arm, ds, mode, seed, pe))
    return R


if __name__ == '__main__':
    use_ga = '--ga' in sys.argv
    old = load_old(); new = load_new('20261031-holdout-multiobjective', 'HOLDMO')
    ga = load_new('20261101-holdout-ga-prauc', 'HOLDGA') if use_ga else []
    t = pd.DataFrame(old + new + ga)
    if use_ga and os.path.exists(A + 'a83_ga_f1.pkl'):   # GA-Ens results store no oracle F1: from the stored test scores (a83)
        g = pd.read_pickle(A + 'a83_ga_f1.pkl').set_index(['ds', 'mode', 'seed', 'entity']).f1o; msk = t.arm == 'ga_rf_pr_auc'
        t.loc[msk, 'f1o'] = [g.get((r.ds, r.mode, r.seed, r.entity), np.nan) for r in t[msk].itertuples()]
    if os.path.exists(A + 'a86_ges.pkl'):   # greedy ensemble selection with replacement (a86), injected study
        g = pd.read_pickle(A + 'a86_ges.pkl'); g = g.assign(arm='ges_replacement')[['arm', 'ds', 'mode', 'seed', 'entity', 'vus', 'ap', 'f1o']]; t = pd.concat([t, g], ignore_index=True)
    t.drop(columns='w').to_pickle(A + 'a81_mo.pkl')
    print('entity-runs', len(t), '| entities', t.entity.nunique(), '| arms', t.arm.nunique())
    E = t.groupby(['arm', 'mode', 'entity'])[['vus', 'ap', 'f1o']].mean()
    Pm = E.drop(index='random', level='mode').groupby(['arm', 'entity']).mean(); Rn = E.xs('random', level='mode')
    for a in ['cma_linear_pr_auc', 'greedy_forward_pr_auc', 'best_single_pr_auc']: assert a in Pm.index.get_level_values(0), a
    main = 'cma_linear_pr_auc'
    comps = (['ga_rf_pr_auc'] if use_ga else []) + ['ga_rf_ap', 'ges_replacement', 'greedy_forward_pr_auc', 'best_single_pr_auc', 'zero_iter_linear', 'uniform', 'random_k_subset']
    print(f'\n== T1 main table, exact PR-AUC, six real modes pooled ({len(Pm.loc[main])} entities) ==')
    comp_t = [c for c in comps if c != 'ga_rf_ap'] if use_ga else comps
    rr = {c: paired(Pm.loc[main].vus, Pm.loc[c].vus) for c in comp_t}; ph = dict(zip(comp_t, holm([rr[c]['p'] for c in comp_t])))
    for a in [main] + comps:
        line = f'  {a:<24} VUS {Pm.loc[a].vus.mean():.3f} PR {Pm.loc[a].ap.mean():.3f} oracleF1 {Pm.loc[a].f1o.mean():.3f} | random-label VUS {Rn.loc[a].vus.mean():.3f}'
        if a in rr: r = rr[a]; line += f" | CMA - it {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] p={r['p']:.4f} Holm={ph[a]:.4f}"
        print(line)
    print('\n== T1b PR-AUC and oracle F1 differences (CMA minus method) ==')
    for c in comp_t:
        for k in ['ap', 'f1o']: r = paired(Pm.loc[main][k], Pm.loc[c][k]); print(f'  {c:<24} {k:<4} {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
    print('\n== T2 by injection mode, CMA-ES exact PR-AUC (VUS-PR) ==')
    modes = ['spike', 'scale', 'noise', 'cutoff', 'contextual', 'speedup']; rows2 = []
    for md in modes + ['random']:
        c = E.xs(md, level='mode').loc[main].vus; u = E.xs(md, level='mode').loc['uniform'].vus; z = E.xs(md, level='mode').loc['zero_iter_linear'].vus; r = E.xs(md, level='mode').loc[main].vus
        ru = paired(c, u); rz = paired(c, z); rows2.append((md, c.mean(), ru, rz))
    pu = holm([x[2]['p'] for x in rows2[:6]]) ; pz = holm([x[3]['p'] for x in rows2[:6]])
    for i, (md, cm, ru, rz) in enumerate(rows2):
        extra = f' Holm {pu[i]:.4f} / {pz[i]:.4f}' if i < 6 else ' (control)'
        print(f'  {md:<11} CMA {cm:.3f} | minus uniform {ru["diff"]:+.3f} p={ru["p"]:.4f} | minus zero-iter {rz["diff"]:+.3f} p={rz["p"]:.4f}{extra}')
    print('  random-label CMA (mean over entities) %.3f | uniform %.3f' % (Rn.loc[main].vus.mean(), Rn.loc['uniform'].vus.mean()))
    print('  best single (exact PR-AUC) by mode:', {md: round(E.xs(md, level='mode').loc['best_single_pr_auc'].vus.mean(), 3) for md in modes + ['random']})
    print('\n== T2b training objective and the random-label control (CMA-ES linear, mean VUS-PR over entities) ==')
    for a in ['cma_linear_ap', 'cma_linear_pr_auc', 'best_single_pr_auc', 'greedy_forward_pr_auc', 'uniform']:
        r = paired(Pm.loc[a].vus, Rn.loc[a].vus); print(f'  {a:<24} six modes {Pm.loc[a].vus.mean():.3f} | random labels {Rn.loc[a].vus.mean():.3f} | difference {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
    c6 = Pm.loc[main].vus; rl = Rn.loc[main].vus; r = paired(c6, rl); print(f'  CMA six modes minus CMA random labels: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
    print('\n== T3 all arms, six real modes pooled: VUS-PR, minus uniform, minus zero-iteration ==')
    arms3 = sorted(a for a in Pm.index.get_level_values(0).unique() if a.startswith(('cma_', 'best_single_', 'greedy_forward_')) and not a.endswith('_cap_ap'))
    for a in arms3:
        ru = paired(Pm.loc[a].vus, Pm.loc['uniform'].vus); rz = paired(Pm.loc[a].vus, Pm.loc['zero_iter_linear'].vus)
        print(f'  {a:<32} VUS {Pm.loc[a].vus.mean():.3f} | minus uniform {ru["diff"]:+.3f} [{ru["ci"][0]:+.3f},{ru["ci"][1]:+.3f}] p={ru["p"]:.4f} | minus zero-iter {rz["diff"]:+.3f} p={rz["p"]:.4f}')
    print('\n== T4 by dataset family, CMA exact PR-AUC ==')
    dsof = t.drop_duplicates('entity').set_index('entity').ds
    for ds in ENT:
        ents = [e for e in Pm.loc[main].index if dsof[e] == ds]
        for b in ['best_single_pr_auc', 'uniform']:
            r = paired(Pm.loc[main].vus[ents], Pm.loc[b].vus[ents]); print(f'  {ds:<9} n={len(ents):<3} CMA minus {b:<20} {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] W/L {r["W"]}/{r["L"]} p={r["p"]:.4f}')
    print('\n== T5 shared 47 TSB-AD-M entities: injected vs real labels, exact PR-AUC, CMA-ES minus uniform ==')
    Tr = pd.read_pickle(A + 'thesis_real.pkl')['t']; Re = Tr.groupby(['arm', 'entity']).vus.mean()
    shared = sorted(set(Pm.loc[main].index) & set(Re.loc['cma_linear_pr_auc'].index)); print('  shared', len(shared))
    gi = (Pm.loc[main].vus - Pm.loc['uniform'].vus).loc[shared]; gr = (Re.loc['cma_linear_pr_auc'] - Re.loc['uniform']).loc[shared]
    for lab, d in [('injected', gi), ('real', gr)]:
        r = paired(d, pd.Series(0.0, index=d.index)); print(f'  {lab:<9} mean {d.mean():+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f} wins/losses {(d>0).sum()}/{(d<0).sum()}')
    r = paired(gr, gi); print(f'  gain real minus gain injected: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
    print('  means on shared: injected CMA %.3f uniform %.3f | real CMA %.3f uniform %.3f' % (Pm.loc[main].vus.loc[shared].mean(), Pm.loc['uniform'].vus.loc[shared].mean(), Re.loc['cma_linear_pr_auc'].loc[shared].mean(), Re.loc['uniform'].loc[shared].mean()))
    print('done')
