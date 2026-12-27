"""run_conformalmed: thin wrapper around src/evaluation/experiments.py (needs configs/frozen.json and cached inference)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.evaluation import experiments as E
if __name__ == "__main__":
    B, fz = E.build(); E.conformal(B, fz); E.within_test(B, fz); E.selective(B, fz); E.disagreement(B); E.scalability(B, fz); E.cross_model(B, fz); E.cross_dataset(B, fz); E.diagnostics(B, fz)
