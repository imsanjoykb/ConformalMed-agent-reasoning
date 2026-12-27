"""Regenerate the quantitative figures (PDF + PNG) from results/processed.  Colours: Okabe-Ito based, each series also has its own marker and dash."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from src.evaluation import experiments as E
from src.utils.io import ROOT
IN, OUT = E.OUT, ROOT / "results/figures"; DS = ["medqa", "medmcqa", "pubmedqa"]; NAME = dict(medqa="MedQA", medmcqa="MedMCQA", pubmedqa="PubMedQA"); rd = lambda n: pd.read_csv(IN / f"{n}.csv")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "Nimbus Sans", "TeX Gyre Heros", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "lines.linewidth": 1.4, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlelocation": "left", "figure.constrained_layout.use": True, "axes.grid": True, "grid.color": "#E6E8EB", "grid.linewidth": .6, "axes.axisbelow": True})
BLUE, ORANGE, GREEN, GREY, RED = "#0B5CAD", "#C8630A", "#007F5F", "#6B7280", "#B3261E"
STY = {E.OURS: dict(color=BLUE, marker="o", ls="-", lw=2.0, zorder=5), "Ensemble LAC": dict(color=ORANGE, marker="s", ls="--"), "Ensemble APS": dict(color=GREEN, marker="^", ls="-."), "Single-agent LAC": dict(color=GREY, marker="D", ls=":")}; LAB = {E.OURS: "ConformalMed", "Ensemble LAC": "Ensemble LAC (12 agents)", "Ensemble APS": "Ensemble APS (12 agents)", "Single-agent LAC": "Single-agent LAC", "Ensemble": "Probability average (12 agents)", "Single-agent": "Single agent"}
def save(f, n): f.savefig(OUT / f"{n}.pdf", bbox_inches="tight", pad_inches=.02); f.savefig(OUT / f"{n}.png", dpi=600, bbox_inches="tight", pad_inches=.02); plt.close(f); print("figure", n)
def row(h=2.0, w=7.16, **k): return plt.subplots(1, 3, figsize=(w, h), **k)

def reliability_and_risk():
    d, rc = rd("reliability"), rd("risk_coverage_curves"); f, ax = plt.subplots(2, 3, figsize=(7.16, 3.75), sharey="row"); st = [dict(color=GREY, marker="D", ls=":"), dict(color=ORANGE, marker="s", ls="--"), dict(color=BLUE, marker="o", ls="-", lw=2)]; lb = ["Single agent (top row: uncalibrated)", "Probability average (12 agents)", "ConformalMed"]
    for j, x in enumerate(DS):
        a = ax[0, j]; a.plot([0, 1], [0, 1], color="#9CA3AF", lw=.9, zorder=1); g0 = d[(d.dataset == x) & (d.n >= 10)]
        for m, s, l in zip([[m for m in g0.method.unique() if "uncal" in m][0], "Prob. average (heterog.)", E.OURS], st, lb): g = g0[g0.method == m]; a.plot(g.conf, g.acc, ms=3.8, label=l, **s)
        a.set(title=NAME[x], xlabel="Confidence (top posterior)", xlim=(.2, 1.02), ylim=(0, 1.02)); a = ax[1, j]
        for m, s in zip(("Single-agent", "Ensemble", E.OURS), st): g = rc[(rc.dataset == x) & (rc.method == m)].iloc[14:]; a.plot(g.coverage, g.risk, **{k: v for k, v in s.items() if k != "marker"})
        a.set(xlabel="Share of questions answered", xlim=(0, 1.01), ylim=(0, .52))
    ax[0, 0].set_ylabel("Observed accuracy"); ax[1, 0].set_ylabel("Error among answered"); f.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3); f.align_ylabels(); save(f, "reliability_and_risk")
def coverage_and_size():
    d = rd("conformal_resplit_summary"); f, ax = plt.subplots(2, 3, figsize=(7.16, 3.2), sharex=True, sharey="row"); T = [.8, .9, .95, .99]
    for j, x in enumerate(DS):
        for k, (m, s) in enumerate(STY.items()):
            g = d[(d.dataset == x) & (d.method == m)].sort_values("alpha", ascending=False); xs = np.arange(4) + (k - 1.5) * .09; ax[0, j].errorbar(xs, 100 * (g.coverage - (1 - g.alpha)), 100 * g.coverage_sd, ms=3.6, capsize=1.5, elinewidth=.8, **{**s, "ls": "none", "lw": 1}); ax[1, j].plot(np.arange(4), g["size"], ms=4, label=LAB[m], **s)
        ax[0, j].axhline(0, color="#111827", lw=.9, zorder=1); ax[0, j].set_title(NAME[x]); ax[1, j].set(xlabel="Target coverage", xticks=range(4), xticklabels=[f"{100 * t:.0f}%" for t in T])
    ax[0, 0].set_ylabel("Coverage gap (points)"); ax[1, 0].set_ylabel("Mean set size"); f.legend(*ax[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4); f.align_ylabels(); save(f, "coverage_and_size")
def disagreement():
    d = rd("disagreement_deciles"); f, a = plt.subplots(figsize=(3.45, 2.35))
    for x, c, m, l in zip(DS, (BLUE, ORANGE, GREEN), "os^", ("-", "--", "-.")): g = d[d.dataset == x]; a.errorbar(g.jsd, 100 * g.error, [100 * (g.error - g.lo), 100 * (g.hi - g.error)], color=c, marker=m, ls=l, ms=3.8, lw=1.3, elinewidth=.7, capsize=1.5, label=NAME[x])
    a.set(xlabel="Panel disagreement (normalized JSD, decile means)", ylabel="Wrong answers (%)"); a.set_ylim(0, 100); a.legend(loc="upper left", ncols=3, columnspacing=1, handlelength=2); save(f, "disagreement_error")
def heatmap():
    d = rd("agent_pairs"); f, ax = row(2.8, sharey=True); ab = {"single": "G", "diagnostic": "D", "evidence": "E", "reasoning": "R", "critic": "C"}
    for a, x in zip(ax, DS):
        g = d[d.dataset == x]; o = list(g.a.unique()); C = g.pivot(index="a", columns="b", values="error_corr").loc[o, o].to_numpy(); im = a.imshow(C, vmin=0, vmax=1, cmap="Blues"); a.grid(False); t = [ab[k.split(":")[0]] for k in o]; a.set_xticks(range(13), t); a.set_yticks(range(13), t); a.set_title(NAME[x]); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
        for i in range(13):
            for j in range(13):
                if i != j: a.text(j, i, f"{C[i, j]:.1f}".replace("0.", "."), ha="center", va="center", fontsize=5.6, color="white" if C[i, j] > .55 else "#1F2937")
        for p in (3.5, 7.5, 11.5): a.axhline(p, color="white", lw=1.6); a.axvline(p, color="white", lw=1.6)
        for c, n in zip((1.5, 5.5, 9.5), ("Gemma", "Qwen", "Llama")): a.text(c, 13.6, n, ha="center", va="top", fontsize=7.5, color="#374151")
    b = f.colorbar(im, ax=ax, shrink=.75, pad=.01); b.set_label("Error correlation"); b.outline.set_visible(False); save(f, "error_correlation")
def corrupted():
    d = rd("corrupted_agents"); f, ax = plt.subplots(2, 3, figsize=(7.16, 2.95), sharex=True, sharey="row"); st = {E.FULL: STY[E.OURS], "Ensemble LAC": STY["Ensemble LAC"], "Majority vote": dict(color=GREY, marker="D", ls=":")}; lb = {E.FULL: "ConformalMed (all agents)", "Ensemble LAC": "Probability average", "Majority vote": "Majority vote"}
    for j, x in enumerate(DS):
        for m, s in st.items():
            g = d[(d.dataset == x) & (d.method == m)]; ax[0, j].errorbar(g.corrupted, 100 * g.accuracy, 100 * g.accuracy_sd, ms=3.6, capsize=1.5, elinewidth=.7, label=lb[m], **s)
            if m != "Majority vote": ax[1, j].plot(g.corrupted, 100 * g.coverage, ms=3.6, **s)
        ax[1, j].axhline(90, color="#111827", lw=.9, zorder=1); ax[0, j].set_title(NAME[x]); ax[1, j].set(xlabel="Corrupted agents (of 12)", xticks=range(7))
    ax[0, 0].set_ylabel("Accuracy (%)"); ax[1, 0].set_ylabel("Coverage (%)"); f.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3); f.align_ylabels(); save(f, "corrupted_agents")
def ablation():
    d = rd("ablation"); d = d[~d.variant.isin(["Full method", "w/o conformal calibration"])]; f, ax = row(2.35, sharey=True); o = list(d.variant.unique())[::-1]; lab = [v.replace("w/o", "Without").replace("Standard ensemble + conformal", "Standard ensemble") for v in o]
    for a, x in zip(ax, DS): g = d[d.dataset == x].set_index("variant").loc[o]; a.axvline(0, color="#111827", lw=.9); a.errorbar(g.delta_size, range(len(o)), xerr=g.delta_size_sd, fmt="o", color=BLUE, ms=4.2, capsize=2, elinewidth=1); a.set_yticks(range(len(o)), lab); a.set(title=NAME[x]); a.margins(x=.08)
    f.supxlabel("Change in mean set size at the 90% target (positive = larger sets than the full method)", fontsize=8); save(f, "ablation")
def cost():
    d, w = rd("scalability"), rd("kappa_sweep"); sh = {"1 agent": "1", "4 agents": "4", "8 agents": "8", "12 agents": "12", "12 agents + critic": "13"}; k0 = E.frozen()["kappa"]
    for col, lab, name, sc in (("size", "Mean set size at 90%", "cost_efficiency", 1), ("accuracy", "Accuracy (%)", "accuracy_cost", 100)):
        f, ax = row(2.4)
        for a, x in zip(ax, DS):
            q = d[d.dataset == x].set_index("config").loc[list(sh)]; g = w[w.dataset == x].sort_values("kappa"); a.plot(q.compute, sc * q[col], color=GREY, marker="s", ms=4, ls=":", label="Fixed panel (number of agents)"); a.plot(g.compute, sc * g[col], color=BLUE, marker="o", ms=3, lw=1.3, label="Cascade, other thresholds"); z = g[np.isclose(g.kappa, k0)]; a.plot(z.compute, sc * z[col], color=BLUE, marker="*", ms=12, ls="none", label=f"Cascade, frozen threshold ({k0:g})", zorder=6)
            [a.annotate(l, (q.loc[k, "compute"], sc * q.loc[k, col]), xytext=(0, -10), textcoords="offset points", ha="center", fontsize=7, color="#374151") for k, l in sh.items()]; a.set(title=NAME[x], xlabel="Compute (parameters × tokens, 10⁹)"); y = np.r_[q[col], g[col]] * sc; m = y.mean(); h = max(y.max() - y.min(), .1 if sc == 1 else 3) * .75; a.set_ylim(m - h, m + h); a.margins(x=.08)
        ax[0].set_ylabel(lab); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); save(f, name)
def cross_model():
    d = rd("cross_model"); f, ax = row(2.35, sharey=True); P = ["gemma", "qwen", "llama", "heterogeneous"]
    for a, x in zip(ax, DS):
        g = d[d.dataset == x].set_index("panel").loc[P]
        for i, (c, l, col, mk) in enumerate((("single_size", "Single agent", GREY, "D"), ("average_size", "Probability average", ORANGE, "s"), ("ours_size", "Proposed aggregation and score", BLUE, "o"))): a.plot(np.arange(4) + (i - 1) * .16, g[c], color=col, marker=mk, ls="none", ms=5, label=l)
        a.set(title=NAME[x], xticks=range(4), xticklabels=["Gemma", "Qwen", "Llama", "All"])
    ax[0].set_ylabel("Mean set size at 90%"); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); save(f, "cross_model")
def validity():
    d = rd("population_validation"); f, a = plt.subplots(figsize=(3.45, 2.3)); w = np.arange(12) + np.repeat([0, .8, 1.6], 4)
    a.axhline(10, color="#111827", lw=.9, zorder=1); a.text(w[-1] + .5, 12, "limit 10%", ha="right", fontsize=7, color="#111827"); g = d.set_index(["dataset", "target"]); idx = [(x, r) for x in DS for r in sorted(d.target.unique())]
    a.plot(w, [100 * g.loc[k, "plugin_violation"] for k in idx], color=ORANGE, marker="s", ls="none", ms=4.5, label="Plug-in threshold"); a.plot(w, [100 * g.loc[k, "ltt_violation"] for k in idx], color=BLUE, marker="o", ls="none", ms=4.5, label="Certified threshold")
    a.set_xticks(w, [f"{r:.1f}"[1:] for _, r in idx]); a.set(ylim=(-3, 72), ylabel="Draws violating r (%)", xlabel="Target risk r"); a.grid(axis="x", visible=False); [a.text(w[4 * i:4 * i + 4].mean(), 67, NAME[x], ha="center", fontsize=8) for i, x in enumerate(DS)]; f.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=2); save(f, "risk_validity")
if __name__ == "__main__": OUT.mkdir(exist_ok=True); [f() for f in (reliability_and_risk, coverage_and_size, disagreement, heatmap, corrupted, ablation, cost, cross_model, validity)]
