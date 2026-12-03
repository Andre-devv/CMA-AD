"""Search telemetry for GA-Ens, for analysis after the fact -- same purpose
and file convention as cma_es.telemetry.TelemetryRecorder, sized down for a
discrete GA population instead of a continuous CMA-ES distribution. Reuses
CMA-ES's flat-landscape diagnostics formula directly so the two are
comparable on the same metric.
"""
import json
import os
import time

import numpy as np

from cma_es.telemetry import _current_rss_mb, _fitness_diversity

_EPS = 1e-9


class GATelemetryRecorder:
    """Per-generation history of one GA-Ens run.

    stream_path : optional path to atomically write live scalar histories to
    every `stream_every` generations, for an external monitor to chart progress while the run is still going.
    """

    def __init__(self, stream_path=None, stream_every=1):
        self.stream_path = stream_path
        self.stream_every = max(1, int(stream_every))
        self._t_start = time.time()
        self._t_last = self._t_start

        self.gen = []
        self.fit_best = []
        self.fit_median = []
        self.fit_worst = []
        self.fit_mean = []
        self.fit_best_so_far = []
        self.gen_wall_time = []
        self.mem_rss_mb = []

        # Ranking-degeneracy diagnostics (same formulas as cma_es.telemetry).
        self.n_unique_fitness = []
        self.unique_fitness_ratio = []
        self.top_tie_fraction = []
        self.fitness_entropy = []
        self.stall_count = []

        # -- GA-specific: is the population doing real selection, or
        # drifting toward "keep every detector"? --
        self.ensemble_size_mean = []
        self.ensemble_size_min = []
        self.ensemble_size_max = []

        self.final = {}

    def record_generation(self, generation, fitness_scores, population):
        """Record one generation.

        generation : 1-based generation index.
        fitness_scores : the fitness of every evaluated candidate this
            generation (aligned with `population`).
        population : the candidate ensembles evaluated this generation.
        """
        now = time.time()
        vals = np.asarray(fitness_scores, dtype=np.float64)
        sizes = np.asarray([len(e) for e in population], dtype=np.int64)

        self.gen.append(int(generation))
        self.fit_best.append(float(vals.max()))
        self.fit_median.append(float(np.median(vals)))
        self.fit_worst.append(float(vals.min()))
        self.fit_mean.append(float(vals.mean()))
        prev = self.fit_best_so_far[-1] if self.fit_best_so_far else -np.inf
        self.fit_best_so_far.append(float(max(prev, vals.max())))
        self.stall_count.append(
            0 if self.fit_best_so_far[-1] > prev + _EPS
            else (self.stall_count[-1] + 1 if self.stall_count else 0))

        diversity = _fitness_diversity(vals)
        self.n_unique_fitness.append(diversity['n_unique'])
        self.unique_fitness_ratio.append(diversity['n_unique'] / vals.size)
        self.top_tie_fraction.append(diversity['top_tie_size'] / vals.size)
        self.fitness_entropy.append(diversity['entropy_norm'])

        self.ensemble_size_mean.append(float(sizes.mean()))
        self.ensemble_size_min.append(int(sizes.min()))
        self.ensemble_size_max.append(int(sizes.max()))

        self.gen_wall_time.append(now - self._t_last)
        self._t_last = now
        self.mem_rss_mb.append(_current_rss_mb())

        if self.stream_path and (generation == 1 or generation % self.stream_every == 0):
            self._write_stream()

    def _write_stream(self):
        """Atomically dump the scalar histories for live monitoring."""
        try:
            payload = {
                'gen': self.gen,
                'fit_best_so_far': self.fit_best_so_far,
                'fit_best': self.fit_best, 'fit_median': self.fit_median,
                'unique_fitness_ratio': self.unique_fitness_ratio,
                'top_tie_fraction': self.top_tie_fraction,
                'fitness_entropy': self.fitness_entropy,
                'stall_count': self.stall_count,
                'ensemble_size_mean': self.ensemble_size_mean,
                'ensemble_size_min': self.ensemble_size_min,
                'ensemble_size_max': self.ensemble_size_max,
                'mem_rss_mb': self.mem_rss_mb,
            }
            tmp = f"{self.stream_path}.tmp"
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(payload, f)
            os.replace(tmp, self.stream_path)
        except Exception:
            pass    # monitoring must never break the search

    def finalize(self):
        """Store the terminal artefacts of the run."""
        self.final['total_wall_time'] = time.time() - self._t_start
        self.final['n_generations'] = len(self.gen)
        try:
            import resource
            self.final['peak_rss_mb'] = (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
        except Exception:
            self.final['peak_rss_mb'] = float('nan')
        if self.stream_path:
            self._write_stream()   # flush the complete history for monitors

    def arrays(self):
        """All histories as named numpy arrays (the .npz payload)."""
        return {
            'gen': np.asarray(self.gen, dtype=np.int64),
            'fit_best': np.asarray(self.fit_best),
            'fit_median': np.asarray(self.fit_median),
            'fit_worst': np.asarray(self.fit_worst),
            'fit_mean': np.asarray(self.fit_mean),
            'fit_best_so_far': np.asarray(self.fit_best_so_far),
            'gen_wall_time': np.asarray(self.gen_wall_time),
            'mem_rss_mb': np.asarray(self.mem_rss_mb),
            'n_unique_fitness': np.asarray(self.n_unique_fitness, dtype=np.int64),
            'unique_fitness_ratio': np.asarray(self.unique_fitness_ratio),
            'top_tie_fraction': np.asarray(self.top_tie_fraction),
            'fitness_entropy': np.asarray(self.fitness_entropy),
            'stall_count': np.asarray(self.stall_count, dtype=np.int64),
            'ensemble_size_mean': np.asarray(self.ensemble_size_mean),
            'ensemble_size_min': np.asarray(self.ensemble_size_min, dtype=np.int64),
            'ensemble_size_max': np.asarray(self.ensemble_size_max, dtype=np.int64),
        }

    def summary(self, extra=None):
        """JSON-serialisable run summary (the .json payload)."""
        s = {
            'n_generations': self.final.get('n_generations'),
            'total_wall_time_s': self.final.get('total_wall_time'),
            'peak_rss_mb': self.final.get('peak_rss_mb'),
            'mem_rss_mb_last_gen': self.mem_rss_mb[-1] if self.mem_rss_mb else None,
            'fbest': self.fit_best_so_far[-1] if self.fit_best_so_far else None,
            # -- flat-landscape summary, same convention as CMA-ES's --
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
            # -- GA-specific: selection-vs-drift summary --
            'ensemble_size_first_gen': (
                self.ensemble_size_mean[0] if self.ensemble_size_mean else None),
            'ensemble_size_last_gen': (
                self.ensemble_size_mean[-1] if self.ensemble_size_mean else None),
        }
        if extra:
            s.update(extra)
        return s

    def save(self, path_prefix, extra_summary=None, extra_arrays=None):
        """Write ``<prefix>.npz`` and ``<prefix>.json``. Returns both paths.

        ``extra_arrays`` merges additional named arrays into the ``.npz`` --
        e.g. raw test scores/labels, which aren't a per-generation history so
        don't belong in ``arrays()`` but are cheap to keep alongside it
        (enables redrawing PR/ROC curves later without rerunning the search).
        """
        npz_path = f"{path_prefix}.npz"
        json_path = f"{path_prefix}.json"
        arrays = self.arrays()
        if extra_arrays:
            arrays.update(extra_arrays)
        np.savez_compressed(npz_path, **arrays)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.summary(extra=extra_summary), f, indent=2, default=str)
        return npz_path, json_path
