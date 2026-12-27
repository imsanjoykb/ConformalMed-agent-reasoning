"""statistical_analysis: thin wrapper around src/evaluation/experiments.py (needs configs/frozen.json and cached inference)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.evaluation import experiments as E
if __name__ == "__main__":
    B, fz = E.build(); E.main_reasoning(B); E.statistics(B, fz)
