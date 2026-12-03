"""Clean memory measurement of the weight-learning step (RQ2). One fresh Python process per (method, entity) on the stored float64 score
matrices of the real-label study (ref64.pkl, training split only). Each process imports the libraries, loads one entity's training matrix, records its
resident set size (RSS0), runs the method while a sampler thread reads RSS every 5 ms, and reports peak - RSS0 (increase), the time, and ru_maxrss.
Methods: CMA-ES linear with exact PR-AUC / AP surrogate / hard F1 (project optimizer, maxiter 200 as in the real-label grid), greedy forward and best
single (project baselines, exact PR-AUC), greedy ensemble selection with replacement (a79 procedure), and a GA-Ens probe (population 20, 20 generations,
mutation 0.1, random-forest meta-model, fitness = PR-AUC on the last 20 % of the training split; project GA operators, run on score matrices instead of
Dataset objects, so it is a probe of the same search and not the stored GA-Ens runs). OMP_NUM_THREADS=1.
Usage: python a88_memory.py prepare | python a88_memory.py worker <method> <entity> | python a88_memory.py all <jobs> [repeats]. Run from CMA-AD/experiments."""
import sys, os, json, time, threading, subprocess, resource
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
A = '../analysis/'; D = '../analysis/memprobe/'
METHODS = ['cma_pr_auc', 'cma_ap', 'cma_f1', 'greedy_forward', 'best_single', 'ges_replacement', 'ga_rf']
def rss_mb():
    import psutil; return psutil.Process().memory_info().rss / 2**20
def worker(method, entity):
    import numpy as np, psutil, random
    from sklearn.metrics import average_precision_score as AP
    from sklearn.ensemble import RandomForestClassifier
    from cma_es.optimizer import optimize_ensemble
    from cma_es.fitness import make_fitness
    from naive_baseline.baselines import linear_baseline
    from ga_rf import ensemble_ga as G
    z = np.load(D + entity + '.npz'); X, y = z['Xtr'], z['ytr'].astype(int); M = X.shape[1]
    peak = [rss_mb()]; stop = threading.Event()
    def sample():
        while not stop.is_set(): peak[0] = max(peak[0], rss_mb()); time.sleep(0.005)
    r0 = rss_mb(); peak[0] = r0; th = threading.Thread(target=sample, daemon=True); th.start(); t0 = time.time()
    if method.startswith('cma_'): optimize_ensemble(X, y, M, config='linear', fitness=method[4:], seed=1, maxiter=200, continuous=True)
    elif method in ('greedy_forward', 'best_single'): linear_baseline(method, X, y, M, max_size=None, n_buckets=None, seed=1, S_clean_train=None, score_fn=make_fitness('pr_auc'))
    elif method == 'ges_replacement':
        counts = np.zeros(M); first = int(np.argmax([AP(y, X[:, j]) for j in range(M)])); counts[first] = 1
        for _ in range(49): sc = [AP(y, X @ (counts + np.eye(M)[j])) for j in range(M)]; counts[int(np.argmax(sc))] += 1
    elif method == 'ga_rf':
        rng = random.Random(1); names = list(range(M)); cut = int(len(y) * 0.8); Xa, ya, Xv, yv = X[:cut], y[:cut], X[cut:], y[cut:]
        def fit(ens):
            if ya.sum() == 0 or yv.sum() == 0: return 0.0
            m = RandomForestClassifier(random_state=1).fit(Xa[:, ens], ya); return float(AP(yv, m.predict_proba(Xv[:, ens])[:, 1]))
        pop = G.initialize_population(names, 20, rng=rng); cache = {}
        for _ in range(20):
            fs = []
            for e in pop:
                k = tuple(e); cache.setdefault(k, fit(list(k))); fs.append(cache[k])
            sel = G.selection(pop, fs, 10); pop = [G.mutate(G.crossover(rng.choice(sel), rng.choice(sel), rng=rng), 0.1, names, rng=rng) for _ in range(20)]
    el = time.time() - t0; stop.set(); th.join(); mx = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(dict(method=method, entity=entity, rss0=round(r0, 1), peak=round(peak[0], 1), delta=round(peak[0] - r0, 1), maxrss=round(mx, 1), seconds=round(el, 2))))
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'prepare':
        import numpy as np, pandas as pd; os.makedirs(D, exist_ok=True); ref = pd.read_pickle(A + 'ref64.pkl')
        for e, v in ref.items(): np.savez(D + e + '.npz', Xtr=np.asarray(v['Xtr'], float), ytr=np.asarray(v['ytr']).astype(int))
        print(len(ref), 'entities written')
    elif c == 'worker': worker(sys.argv[2], sys.argv[3])
    else:
        from concurrent.futures import ThreadPoolExecutor
        ents = sorted(f[:-4] for f in os.listdir(D) if f.endswith('.npz')); rep = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        jobs = [(m, e) for e in ents for m in METHODS for _ in range(rep)]
        def go(j):
            p = subprocess.run([sys.executable, __file__, 'worker', *j], capture_output=True, text=True); l = [x for x in p.stdout.splitlines() if x.startswith('{')]
            return l[-1] if l else json.dumps(dict(method=j[0], entity=j[1], error=p.stderr[-300:]))
        with ThreadPoolExecutor(int(sys.argv[2])) as ex, open(A + 'a88_memory.jsonl', 'w') as f:
            for l in ex.map(go, jobs): f.write(l + '\n'); f.flush()
        print('done', len(jobs))
