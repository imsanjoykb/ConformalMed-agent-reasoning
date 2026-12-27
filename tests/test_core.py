import json, sys, pathlib
import numpy as np, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.aggregation.pool import *
from src.conformal.scores import *
from src.risk_control.selective import *
from src.evaluation import metrics as M
from src.utils.io import ROOT, append_jsonl, read_jsonl, repair_jsonl, config
rng = np.random.default_rng(0)
def fake(n, K=4, J=3, s=1.5):
    y = rng.integers(0, K, n); L = rng.normal(size=(n, J, K)); L[np.arange(n), :, y] += s; return L, y

def test_partitions_disjoint_and_sized():
    for ds, n in config()["splits"].items():
        ids = {p: [r["uid"] for r in read_jsonl(ROOT / f"data/splits/{ds}_{p}.jsonl")] for p in n}
        assert all(len(set(ids[p])) == n[p] for p in n); allv = sum(ids.values(), []); assert len(allv) == len(set(allv))
def test_official_tests_preserved():
    mir = json.loads((ROOT / "data/raw/mirage_benchmark.json").read_text()) if (ROOT / "data/raw/mirage_benchmark.json").exists() else pytest.skip("raw data absent")
    assert {r["uid"] for r in read_jsonl(ROOT / "data/splits/medqa_test.jsonl")} == {f"medqa-test-{i}" for i in mir["medqa"]}
@pytest.mark.parametrize("n,a,k", [(9, .1, 9), (99, .1, 90), (19, .05, 19), (100, .2, 81)])
def test_quantile_index(n, a, k): assert conformal_quantile(rng.permutation(np.arange(1, n + 1)), a) == k
def test_quantile_k_exceeds_n(): assert conformal_quantile(np.arange(8), .1) == np.inf and predict_sets(np.ones((2, 4)), np.inf).all()
def test_marginal_coverage_simulation():
    c = []
    for _ in range(2000): s = rng.random(50); c.append(s[-1] <= conformal_quantile(s[:-1], .1))
    assert abs(np.mean(c) - 45 / 50) < .02
def test_aps_raps():
    p = np.array([[.5, .3, .2]]); assert np.allclose(aps(p), [[.5, .8, 1.]]); assert np.allclose(aps(p, [1.]), [[0, .5, .8]]); assert np.allclose(raps(p, .1, 1), [[.5, .9, 1.2]])
def test_pool_reduces_to_single_agent():
    L, y = fake(50, J=1); P = softmax(L); assert np.allclose(log_pool(P, np.ones(1)), P[:, 0]); assert np.allclose(lin_pool(P), P[:, 0])
def test_correlated_duplicates_share_weight():
    y = rng.integers(0, 4, 4000); a, b = (softmax(rng.normal(size=(4000, 4)) + 1.2 * np.eye(4)[y]) for _ in range(2)); w = reliability_weights(np.stack([a, a, b], 1), y, rho=.05); assert w[0] + w[1] < 1.25 * w[2]
def test_disagreement_zero_iff_identical():
    p = softmax(rng.normal(size=(5, 1, 4))); w = np.ones(3) / 3; assert np.allclose(disagreement(np.repeat(p, 3, 1), w), 0); D, V, U = candidate_features(np.repeat(p, 3, 1), w, p[:, 0]); assert np.allclose(D, 0) and np.allclose(U[np.arange(5), p[:, 0].argmax(1)], 0)
def test_vector_scaling_improves_nll():
    L, y = fake(600, J=1); L = L[:, 0] * 8; v = VectorScaling().fit(L, y); assert M.mean_nll(v(L), y) < M.mean_nll(softmax(L), y)
def test_cp_and_pvalue_duality():
    for n, k in ((50, 3), (80, 20)):
        u = cp_upper(k, n, .1); assert abs(pvalue(k, n, u) - .1) < 1e-6
def test_ltt_controls_risk():
    """Violation frequency of the certified selective risk must not exceed delta (true conditional risk known)."""
    bad = 0; T = 600; grid = np.linspace(.8, 0, 17)
    for _ in range(T):
        g = rng.random(300); e = rng.random(300) < .5 * (1 - g); t, _ = ltt_fixed_sequence(g, e, grid, .2, .1)
        bad += t is not None and .5 * (1 - (1 + t) / 2) > .2
    assert bad / T <= .1 + 3 * np.sqrt(.09 / T)
def test_branch_routing():
    b = branches(np.array([.9, .5, .5]), np.array([4, 2, 4]), 4, .8); assert b.tolist() == [ANSWER, SET, ABSTAIN]; assert branches(np.array([.9]), np.array([1]), 4, None)[0] == SET
def test_branch_conditional_coverage_simulation():
    c = []
    for _ in range(400):
        L, y = fake(300, J=1, s=1.); p = softmax(L[:, 0]); g = p.max(1); m = g < .6; cal = np.arange(300) < 200; q = conformal_quantile(true_scores(lac(p), y)[cal & m], .1); c.append((true_scores(lac(p), y)[~cal & m] <= q).mean())
    assert .885 < np.mean(c) < .93
def test_metrics():
    p = np.array([[.9, .1], [.2, .8], [.6, .4]]); y = np.array([0, 1, 1]); assert M.accuracy(p, y) == pytest.approx(2 / 3); assert M.auroc([.1, .9], [False, True]) == 1; assert M.brier(np.eye(2), np.array([0, 1])) == 0; assert M.aurc(np.array([3, 2, 1.]), np.array([0, 0, 1])) == pytest.approx(1 / 9)
def test_checkpoint_recovery(tmp_path):
    f = tmp_path / "x.jsonl"; append_jsonl(f, [{"uid": 1}, {"uid": 2}]); open(f, "a").write('{"uid": 3, "tr'); assert [r["uid"] for r in repair_jsonl(f)] == [1, 2]; append_jsonl(f, [{"uid": 3}]); assert [r["uid"] for r in read_jsonl(f)] == [1, 2, 3]
