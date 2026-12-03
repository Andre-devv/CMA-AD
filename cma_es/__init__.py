"""Layered CMA-ES weighted ensemble for TSAD model selection.

One module per layer, so each layer can be swapped independently:

    encodings.py    Layer 1 — Search Space / Encodings
    combinators.py  Layer 2 — Combinators
    fitness.py      Layer 3 — Fitness functions (Section 4.4)
    config.py       Coupled configurations A/B/C
    optimizer.py    Generic CMA-ES driver over a triple
    ensemble.py     Pipeline-facing ``cmaes_ensemble``

Typical use:

    from cma_es import cmaes_ensemble        # pipeline driver
    from cma_es import optimize_ensemble     # numerical core
"""

# Layer 1 — encodings
from cma_es.encodings import (
    explicit_ges,
    explicit_ges_continuous,
    LinearEncoding,
    ThresholdAugmentedEncoding,
    PolynomialEncoding,
    InteractionOnlyEncoding,
)

# Layer 2 — combinators
from cma_es.combinators import (
    LinearCombinator,
    SoftThresholdCombinator,
    PolynomialCombinator,
)

# Layer 3 — fitness functions + orthogonal L1 modifier
from cma_es.fitness import (
    f1_fitness,
    sigmoid_f1_fitness,
    profiled_sigmoid_f1_fitness,
    ap_surrogate_fitness,
    range_pr_auc_fitness,
    vus_pr_fitness,
    estimate_buffer_length,
    l1_penalty,
    make_fitness,
    _threshold_search_f1,
)

# Telemetry (analysis artefacts)
from cma_es.telemetry import TelemetryRecorder, dimension_names

# Coupled configurations + optimiser + driver
from cma_es.config import make_config
from cma_es.optimizer import (
    optimize_ensemble,
    optimize_ensemble_staged,
)
from cma_es.ensemble import cmaes_ensemble

__all__ = [
    # encodings
    "explicit_ges",
    "explicit_ges_continuous",
    "LinearEncoding",
    "ThresholdAugmentedEncoding",
    "PolynomialEncoding",
    "InteractionOnlyEncoding",
    # combinators
    "LinearCombinator",
    "SoftThresholdCombinator",
    "PolynomialCombinator",
    # fitness
    "f1_fitness",
    "sigmoid_f1_fitness",
    "profiled_sigmoid_f1_fitness",
    "ap_surrogate_fitness",
    "range_pr_auc_fitness",
    "vus_pr_fitness",
    "estimate_buffer_length",
    "l1_penalty",
    "make_fitness",
    # telemetry
    "TelemetryRecorder",
    "dimension_names",
    # config / optimiser / driver
    "make_config",
    "optimize_ensemble",
    "optimize_ensemble_staged",
    "cmaes_ensemble",
]
