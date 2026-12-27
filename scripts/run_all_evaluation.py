"""Run every evaluation once from the cached inference outputs (about minutes on two CPU cores)."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.evaluation import experiments as E
if __name__ == "__main__":
    B, fz = E.build(); print("frozen at", fz["frozen_at"], "| evaluation started", time.strftime("%F %T"))
    for f, a in ((E.main_reasoning, (B,)), (E.generative, (B,)), (E.conformal, (B, fz)), (E.within_test, (B, fz)), (E.selective, (B, fz)), (E.disagreement, (B,)), (E.ablation, (B, fz)), (E.scalability, (B, fz)), (E.cross_model, (B, fz)), (E.cross_dataset, (B, fz)), (E.robustness, (B, fz)), (E.diagnostics, (B, fz)), (E.statistics, (B, fz)), (E.exploratory, (B, fz)), (E.collaboration, (B, fz)), (E.consensus, (B, fz))):
        t = time.time(); f(*a); print(f"  {f.__name__}: {time.time() - t:.1f}s", flush=True)
