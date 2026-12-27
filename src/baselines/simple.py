import numpy as np
from src.aggregation.pool import lin_pool

def majority(P):
    """Vote shares with probability-average tie breaking (ties resolved by a perturbation below one vote)."""
    v = np.eye(P.shape[2])[P.argmax(-1)].mean(1) + 1e-3 * lin_pool(P); return v / v.sum(1, keepdims=True)
def confidence_weighted(P):
    """Votes weighted by each agent's own top probability."""
    v = (np.eye(P.shape[2])[P.argmax(-1)] * P.max(-1, keepdims=True)).sum(1) + 1e-3 * lin_pool(P); return v / v.sum(1, keepdims=True)
