"""Optimisation telemetry for analysis & interpretability.

``TelemetryRecorder`` captures the *development* of the CMA-ES search — not
just its final answer — so that convergence behaviour, sparsity dynamics,
and covariance structure can be analysed after the fact.

The recorder is filled by the ask/tell loop in ``optimizer.optimize_ensemble``
(one ``record_generation`` call per generation, one ``finalize`` at the end)
and serialised by ``save`` to a compressed ``.npz`` (all array histories) plus
a ``.json`` sidecar (scalars, names, and run metadata).

pycma representation notes (verified against pycma 4.4.4):
  * full-covariance configs (A/B): ``es.C`` is the (d, d) covariance,
    ``es.condition_number`` its condition number;
  * sep-CMA-ES (config C, ``CMA_diagonal=True``): ``es.C`` degenerates to a
    scalar and the adapted per-coordinate scales live in ``es.stds`` — the
    recorder therefore always stores ``es.stds`` (valid in both modes) and
    stores ``C`` snapshots only when a genuine matrix exists.
"""
import json
import os
import time

import numpy as np

from cma_es.encodings import explicit_ges

_EPS = 1e-12

try:
    import psutil
    _PROCESS = psutil.Process(os.getpid())
except Exception:  # pragma: no cover - psutil always present in this repo's venv
    _PROCESS = None


def _current_rss_mb():
    """Current (not peak) resident set size, in MB — lets memory-over-
    generations be plotted rather than only the final peak. Falls back to
    the peak-so-far via ``resource`` if psutil is unavailable, since that's
    still informative even though it never drops."""
    if _PROCESS is not None:
        try:
            return _PROCESS.memory_info().rss / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return float('nan')


def _stds(es):
    """Effective per-coordinate standard deviations (valid in both variants)."""
    try:
        return np.asarray(es.stds, dtype=np.float64).copy()
    except Exception:
        D = np.asarray(es.D, dtype=np.float64).ravel()
        return float(es.sigma) * D


def _full_C(es):
    """The covariance matrix, or None when it is not a genuine matrix
    (sep-CMA-ES keeps only a scalar / diagonal representation)."""
    C = getattr(es, 'C', None)
    if C is None:
        return None
    C = np.asarray(C, dtype=np.float64)
    return C.copy() if C.ndim == 2 else None


def _fitness_diversity(vals, tol=1e-9):
    """Ranking-degeneracy statistics for one generation's fitness values --
    the measurable signature of the flat-landscape problem.

    Returns a dict with n_unique (distinct fitness values), top_tie_size
    (size of the group tied for the BEST fitness), largest_tie_size
    (largest tie group anywhere), and entropy_norm (Shannon entropy of the
    tie-group sizes, normalised to [0, 1]; 1.0 = every candidate distinct).
    """
    v = np.sort(np.asarray(vals, dtype=np.float64))
    n = v.size
    if n == 0:
        return dict(n_unique=0, top_tie_size=0, largest_tie_size=0, entropy_norm=1.0)
    breaks = np.flatnonzero(np.diff(v) > tol)
    group_ids = np.zeros(n, dtype=np.int64)
    group_ids[breaks + 1] = 1
    group_ids = np.cumsum(group_ids)
    sizes = np.bincount(group_ids)
    if n > 1:
        probs = sizes / n
        entropy = float(-np.sum(probs * np.log2(probs)))
        entropy_norm = entropy / np.log2(n)
    else:
        entropy_norm = 1.0
    return dict(
        n_unique=int(sizes.size),
        top_tie_size=int(sizes[-1]),      # v is ascending -> last group is the max
        largest_tie_size=int(sizes.max()),
        entropy_norm=float(entropy_norm),
    )


class TelemetryRecorder:
    """Per-generation history of one CMA-ES ensemble optimisation run.

    Parameters
    ----------
    encoding : Encoding
        The Layer-1 encoding of the run; used to decode the distribution mean
        each generation (weight/threshold/interaction trajectories) and to
        measure the population's one-hot decode rate.
    snapshot_every : int
        Interval (in generations) at which full covariance-matrix snapshots
        are stored (full-covariance configs only; per-coordinate stds are
        stored every generation in all configs). The final C is always stored.
    """

    def __init__(self, encoding=None, snapshot_every=1,
                 stream_path=None, stream_every=1):
        # encoding may be None at construction time: optimize_ensemble builds
        # the encoding itself and rebinds `telemetry.encoding` before the
        # first record_generation call.
        self.encoding = encoding
        self.snapshot_every = int(snapshot_every)
        # Optional live stream: every `stream_every` generations, write the scalar
        # histories to `stream_path` as JSON (atomic rename). No effect on the search.
        self.stream_path = stream_path
        self.stream_every = max(1, int(stream_every))
        self._t_start = time.time()
        self._t_last = self._t_start

        # -- per-generation scalar histories --------------------------------
        self.gen = []                 # generation index (1-based, = es.countiter)
        self.evals = []               # cumulative fitness evaluations
        self.fit_best = []            # best fitness in this generation (maximisation scale)
        self.fit_median = []
        self.fit_worst = []
        self.fit_mean = []
        self.fit_best_so_far = []     # running best over all generations
        self.sigma = []               # global step size
        self.cond = []                # condition number of the sampling distribution
        self.axis_ratio = []          # max/min effective coordinate std
        self.gen_wall_time = []       # seconds spent in this generation
        self.mem_rss_mb = []          # current resident memory (MB) at this generation
        self.onehot_rate = []         # fraction of candidates decoding to a single detector
        self.mean_support = []        # active detectors in the decoded mean
        self.mean_interaction_mass = []  # ||W_int(mean)||_1 (polynomial; else 0)

        # -- ranking-degeneracy / flat-landscape diagnostics ---
        self.n_unique_fitness = []    # distinct fitness values in the generation
        self.unique_fitness_ratio = []   # n_unique_fitness / popsize, in (0, 1]
        self.top_tie_size = []        # candidates tied for the BEST fitness
        self.top_tie_fraction = []    # top_tie_size / popsize
        self.largest_tie_size = []    # largest tie group anywhere in the population
        self.largest_tie_fraction = []   # largest_tie_size / popsize
        self.fitness_entropy = []     # normalised Shannon entropy of tie-group sizes, in [0, 1]
        self.stall_count = []         # consecutive gens with no fit_best_so_far improvement
        self.best_repeat_run = []     # consecutive gens with (near-)identical fit_best

        # -- per-generation vector histories ---------------------------------
        self.stds_history = []        # (d,) effective per-coordinate stds
        self.eigval_history = []      # (d,) sqrt-eigenvalue spectrum es.D (sorted)
        self.mean_w_history = []      # (M,) decoded weights of the distribution mean
        self.mean_tau_history = []    # (M,) decoded thresholds (config B only)

        # -- sparse covariance snapshots -------------------------------------
        self.C_snapshots = []         # list of (generation, (d, d) matrix)

        # -- filled by finalize() ---------------------------------------------
        self.final = {}

    # ------------------------------------------------------------------
    def _decode_mean(self, es):
        return self.encoding.decode(np.asarray(es.mean, dtype=np.float64))

    def _onehot_fraction(self, X):
        """Fraction of candidates whose weight block decodes to a single
        active detector -- the collapse diagnostic. Returns NaN for
        stage-2-only encodings with no weight sub-block (marked by
        w_fixed)."""
        if getattr(self.encoding, 'w_fixed', None) is not None:
            return float('nan')
        M, k = self.encoding.M, self.encoding.k
        hits = 0
        for x in X:
            w = explicit_ges(np.asarray(x, dtype=np.float64)[:M], k)
            if np.count_nonzero(w) == 1:
                hits += 1
        return hits / max(1, len(X))

    # ------------------------------------------------------------------
    def record_generation(self, es, fitness_values, X):
        """Record one generation.

        Parameters
        ----------
        es : cma.CMAEvolutionStrategy, already ``tell()``-ed for this generation.
        fitness_values : list[float]
            The *maximisation-scale* fitness of each candidate (i.e. the
            un-negated values, penalised objective included).
        X : list[np.ndarray]
            The raw candidate vectors of this generation.
        """
        now = time.time()
        vals = np.asarray(fitness_values, dtype=np.float64)

        self.gen.append(int(es.countiter))
        self.evals.append(int(es.countevals))
        self.fit_best.append(float(vals.max()))
        self.fit_median.append(float(np.median(vals)))
        self.fit_worst.append(float(vals.min()))
        self.fit_mean.append(float(vals.mean()))
        prev = self.fit_best_so_far[-1] if self.fit_best_so_far else -np.inf
        self.fit_best_so_far.append(float(max(prev, vals.max())))
        self.stall_count.append(
            0 if self.fit_best_so_far[-1] > prev + _EPS
            else (self.stall_count[-1] + 1 if self.stall_count else 0))
        prev_best = self.fit_best[-2] if len(self.fit_best) >= 2 else None
        self.best_repeat_run.append(
            1 if prev_best is None or abs(self.fit_best[-1] - prev_best) > _EPS
            else self.best_repeat_run[-1] + 1)

        diversity = _fitness_diversity(vals)
        self.n_unique_fitness.append(diversity['n_unique'])
        self.unique_fitness_ratio.append(diversity['n_unique'] / vals.size)
        self.top_tie_size.append(diversity['top_tie_size'])
        self.top_tie_fraction.append(diversity['top_tie_size'] / vals.size)
        self.largest_tie_size.append(diversity['largest_tie_size'])
        self.largest_tie_fraction.append(diversity['largest_tie_size'] / vals.size)
        self.fitness_entropy.append(diversity['entropy_norm'])

        self.sigma.append(float(es.sigma))
        self.gen_wall_time.append(now - self._t_last)
        self._t_last = now
        self.mem_rss_mb.append(_current_rss_mb())

        stds = _stds(es)
        self.stds_history.append(stds)
        self.axis_ratio.append(float(stds.max() / max(stds.min(), _EPS)))
        try:
            self.cond.append(float(es.condition_number))
        except Exception:
            self.cond.append(float((stds.max() / max(stds.min(), _EPS)) ** 2))
        D = np.sort(np.asarray(es.D, dtype=np.float64).ravel())
        self.eigval_history.append(D)

        self.onehot_rate.append(self._onehot_fraction(X))

        mean_params = self._decode_mean(es)
        w = np.asarray(mean_params['w'], dtype=np.float64)
        self.mean_w_history.append(w)
        self.mean_support.append(int(np.count_nonzero(w)))
        if 'tau' in mean_params:
            self.mean_tau_history.append(
                np.asarray(mean_params['tau'], dtype=np.float64))
        W_int = mean_params.get('W_int')
        self.mean_interaction_mass.append(
            float(np.sum(np.abs(W_int))) if W_int is not None else 0.0)

        gen_idx = int(es.countiter)
        if gen_idx == 1 or gen_idx % self.snapshot_every == 0:
            C = _full_C(es)
            if C is not None:
                self.C_snapshots.append((gen_idx, C))

        if self.stream_path and (gen_idx == 1 or gen_idx % self.stream_every == 0):
            self._write_stream()

    def _write_stream(self):
        """Atomically dump the scalar histories for live monitoring."""
        try:
            payload = {
                'gen': self.gen, 'evals': self.evals,
                'fit_best_so_far': self.fit_best_so_far,
                'fit_best': self.fit_best, 'fit_median': self.fit_median,
                'sigma': self.sigma, 'cond': self.cond,
                'onehot_rate': self.onehot_rate,
                'mean_support': self.mean_support,
                'mean_interaction_mass': self.mean_interaction_mass,
                'mem_rss_mb': self.mem_rss_mb,
                'unique_fitness_ratio': self.unique_fitness_ratio,
                'top_tie_fraction': self.top_tie_fraction,
                'fitness_entropy': self.fitness_entropy,
                'stall_count': self.stall_count,
                'mean_w_latest': (
                    self.mean_w_history[-1].tolist()
                    if self.mean_w_history else []),
            }
            tmp = f"{self.stream_path}.tmp"
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(payload, f)
            os.replace(tmp, self.stream_path)
        except Exception:
            pass    # monitoring must never break the optimisation

    # ------------------------------------------------------------------
    def finalize(self, es, best_params):
        """Store the terminal artefacts of the run."""
        self.final['total_wall_time'] = time.time() - self._t_start
        self.final['stop'] = {str(k): str(v) for k, v in dict(es.result.stop).items()}
        self.final['n_generations'] = int(es.countiter)
        self.final['n_evals'] = int(es.countevals)
        self.final['sigma_final'] = float(es.sigma)
        self.final['xbest'] = np.asarray(es.result.xbest, dtype=np.float64)
        self.final['fbest'] = -float(es.result.fbest)   # back to maximisation scale
        self.final['mean_final'] = np.asarray(es.mean, dtype=np.float64)
        self.final['stds_final'] = _stds(es)
        self.final['best_params'] = {
            k: np.asarray(v, dtype=np.float64) for k, v in best_params.items()
        }

        C = _full_C(es)
        if C is not None:
            self.final['C_final'] = C
            d = np.sqrt(np.clip(np.diag(C), _EPS, None))
            self.final['corr_final'] = C / np.outer(d, d)
            eigval, eigvec = np.linalg.eigh(C)
            order = np.argsort(eigval)[::-1]
            self.final['C_eigenvalues'] = eigval[order]
            self.final['C_eigenvectors'] = eigvec[:, order]   # columns = principal axes
        try:
            import resource
            self.final['peak_rss_mb'] = (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
        except Exception:
            self.final['peak_rss_mb'] = float('nan')

        if self.stream_path:
            self._write_stream()   # flush the complete history for monitors

    # ------------------------------------------------------------------
    def arrays(self):
        """All histories as named numpy arrays (the .npz payload)."""
        out = {
            'gen': np.asarray(self.gen, dtype=np.int64),
            'evals': np.asarray(self.evals, dtype=np.int64),
            'fit_best': np.asarray(self.fit_best),
            'fit_median': np.asarray(self.fit_median),
            'fit_worst': np.asarray(self.fit_worst),
            'fit_mean': np.asarray(self.fit_mean),
            'fit_best_so_far': np.asarray(self.fit_best_so_far),
            'sigma': np.asarray(self.sigma),
            'cond': np.asarray(self.cond),
            'axis_ratio': np.asarray(self.axis_ratio),
            'gen_wall_time': np.asarray(self.gen_wall_time),
            'mem_rss_mb': np.asarray(self.mem_rss_mb),
            'onehot_rate': np.asarray(self.onehot_rate),
            'mean_support': np.asarray(self.mean_support, dtype=np.int64),
            'mean_interaction_mass': np.asarray(self.mean_interaction_mass),
            'n_unique_fitness': np.asarray(self.n_unique_fitness, dtype=np.int64),
            'unique_fitness_ratio': np.asarray(self.unique_fitness_ratio),
            'top_tie_size': np.asarray(self.top_tie_size, dtype=np.int64),
            'top_tie_fraction': np.asarray(self.top_tie_fraction),
            'largest_tie_size': np.asarray(self.largest_tie_size, dtype=np.int64),
            'largest_tie_fraction': np.asarray(self.largest_tie_fraction),
            'fitness_entropy': np.asarray(self.fitness_entropy),
            'stall_count': np.asarray(self.stall_count, dtype=np.int64),
            'best_repeat_run': np.asarray(self.best_repeat_run, dtype=np.int64),
            'stds_history': np.asarray(self.stds_history),        # (G, d)
            'eigval_history': np.asarray(self.eigval_history),    # (G, d)
            'mean_w_history': np.asarray(self.mean_w_history),    # (G, M)
        }
        if self.mean_tau_history:
            out['mean_tau_history'] = np.asarray(self.mean_tau_history)  # (G, M)
        if self.C_snapshots:
            out['C_snapshot_gens'] = np.asarray(
                [g for g, _ in self.C_snapshots], dtype=np.int64)
            out['C_snapshots'] = np.asarray([c for _, c in self.C_snapshots])  # (S, d, d)
        for key in ('xbest', 'mean_final', 'stds_final', 'C_final', 'corr_final',
                    'C_eigenvalues', 'C_eigenvectors'):
            if key in self.final:
                out[key] = self.final[key]
        for key, val in self.final.get('best_params', {}).items():
            out[f'best_{key}'] = val
        return out

    def summary(self, extra=None):
        """JSON-serialisable run summary (the .json payload)."""
        s = {
            'n_generations': self.final.get('n_generations'),
            'n_evals': self.final.get('n_evals'),
            'total_wall_time_s': self.final.get('total_wall_time'),
            'peak_rss_mb': self.final.get('peak_rss_mb'),
            'stop': self.final.get('stop'),
            'sigma_final': self.final.get('sigma_final'),
            'fbest': self.final.get('fbest'),
            'cond_final': self.cond[-1] if self.cond else None,
            'axis_ratio_final': self.axis_ratio[-1] if self.axis_ratio else None,
            'support_final': self.mean_support[-1] if self.mean_support else None,
            'onehot_rate_first_gen': self.onehot_rate[0] if self.onehot_rate else None,
            'onehot_rate_last_gen': self.onehot_rate[-1] if self.onehot_rate else None,
            'mem_rss_mb_last_gen': self.mem_rss_mb[-1] if self.mem_rss_mb else None,
            'snapshot_every': self.snapshot_every,
            # -- flat-landscape summary --------------------------
            'flat_generations': (
                int(np.sum(np.asarray(self.n_unique_fitness) == 1))
                if self.n_unique_fitness else None),
            'flat_generation_fraction': (
                float(np.mean(np.asarray(self.n_unique_fitness) == 1))
                if self.n_unique_fitness else None),
            'mean_unique_fitness_ratio': (
                float(np.mean(self.unique_fitness_ratio))
                if self.unique_fitness_ratio else None),
            'mean_top_tie_fraction': (
                float(np.mean(self.top_tie_fraction))
                if self.top_tie_fraction else None),
            'mean_fitness_entropy': (
                float(np.mean(self.fitness_entropy))
                if self.fitness_entropy else None),
            'max_stall_streak': (
                int(max(self.stall_count)) if self.stall_count else None),
            'max_best_repeat_run': (
                int(max(self.best_repeat_run)) if self.best_repeat_run else None),
        }
        if extra:
            s.update(extra)
        return s

    def save(self, path_prefix, extra_summary=None, extra_arrays=None):
        """Write ``<prefix>.npz`` and ``<prefix>.json``. Returns both paths.

        ``extra_arrays`` merges additional named arrays into the ``.npz`` —
        e.g. raw test/train scores and labels, which aren't a per-generation
        history so don't belong in ``arrays()`` but are cheap to keep
        alongside it (enables redrawing PR/ROC curves or per-detector
        comparisons later without rerunning the optimisation)."""
        npz_path = f"{path_prefix}.npz"
        json_path = f"{path_prefix}.json"
        arrays = self.arrays()
        if extra_arrays:
            arrays.update(extra_arrays)
        np.savez_compressed(npz_path, **arrays)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.summary(extra=extra_summary), f, indent=2, default=str)
        return npz_path, json_path


def dimension_names(encoding, algorithm_list):
    """Human-readable name for every search-space dimension, aligned with the
    covariance matrix axes — required to label correlation heatmaps.

    Config A: ``w:<detector>`` (M names).
    Config B: ``w:<detector>`` then ``tau:<detector>`` (2M names).
    Config C: ``w:<detector>`` then ``wint:<det_i>*<det_j>`` (M + C(M,2) names).
    """
    names = [f"w:{a}" for a in algorithm_list]
    if hasattr(encoding, 'tau_init'):
        names += [f"tau:{a}" for a in algorithm_list]
    if getattr(encoding, 'n_pairs', 0) > 0:
        names += [
            f"wint:{algorithm_list[i]}*{algorithm_list[j]}"
            for i, j in encoding.pairs
        ]
    assert len(names) == encoding.dim
    return names
