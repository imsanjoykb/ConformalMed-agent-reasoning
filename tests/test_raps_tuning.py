"""The tuned RAPS parameters must not depend on the last floating-point digit."""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.evaluation.study import raps_params

def test_raps_tuning_is_stable_under_rounding_noise():
    r = np.random.default_rng(0); p = r.dirichlet(np.ones(4) * .8, 300); y = np.array([r.choice(4, p=q) for q in p]); ref = raps_params(p, y)
    for _ in range(20): assert raps_params(p * (1 + 1e-15 * r.integers(-3, 4, p.shape)), y) == ref
