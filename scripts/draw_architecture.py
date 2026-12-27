"""Vector system diagram (SVG -> PDF/PNG).  Stage order and thresholds are read from configs/frozen.json."""
import json, subprocess, sys, pathlib
from xml.sax.saxutils import escape
R = pathlib.Path(__file__).resolve().parents[1]; OUT = R / "results/figures"
INK, SUB, LINE = "#111827", "#4B5563", "#9CA3AF"; F = "Inter, 'DM Sans', sans-serif"
class C:
    def __init__(s, w, h): s.w, s.h, s.e = w, h, []
    def rect(s, x, y, w, h, fill="#FFFFFF", stroke="#D1D5DB", r=14, sw=2, dash=None): s.e.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def text(s, x, y, t, size=20, w=400, fill=INK, a="start", it=False): s.e.append(f'<text x="{x}" y="{y}" font-family="{F}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}"' + (' font-style="italic"' if it else "") + f'>{t}</text>')
    def path(s, d, stroke=INK, sw=2.4, dash=None, head=True): s.e.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"' + (f' stroke-dasharray="{dash}"' if dash else "") + (f' marker-end="url(#a{stroke[1:]})"' if head else "") + "/>")
    def badge(s, x, y, t, fill): s.e.append(f'<circle cx="{x}" cy="{y}" r="12.5" fill="{fill}"/>'); s.text(x, y + 6.5, t, 18, 600, "#FFFFFF", "middle")
    def out(s, name):
        cols = {c for c in (INK, SUB, "#0B5CAD", "#007F5F", "#6B7280", "#8A4B08")}; defs = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0,0.8 L9,5 L0,9.2 Z" fill="{c}"/></marker>' for c in cols)
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {s.w} {s.h}" width="{s.w}" height="{s.h}"><defs>{defs}</defs><rect width="{s.w}" height="{s.h}" fill="#FFFFFF"/>' + "".join(s.e) + "</svg>"
        OUT.mkdir(parents=True, exist_ok=True); p = OUT / f"{name}.svg"; p.write_text(svg, encoding="utf-8"); subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(OUT / f"{name}.pdf"), str(p)], check=True); subprocess.run(["rsvg-convert", "-w", str(3 * s.w), "-o", str(OUT / f"{name}.png"), str(p)], check=True)
def architecture(fz):
    NM = dict(gemma=("Gemma-3", "1B"), qwen=("Qwen3", "1.7B"), llama=("Llama-3.2", "3B")); o = fz["order"]; c = C(1432, 690); T = 40
    # input
    c.text(16, T, "Input", 22, 600); c.rect(16, 60, 196, 372, "#F9FAFB"); c.text(34, 100, "Medical question", 20, 600)
    for i, (t, w) in enumerate((("Stem", (160, 160, 118)), ("Options A–D", (90, 130, 104, 76)), ("Abstract, if any", (160, 160, 96)))):
        y = 134 + i * 100; c.text(34, y, t, 20, 400, SUB)
        for j, ww in enumerate(w): c.rect(34, y + 12 + j * 15, ww, 7, "#D1D5DB", "none", 3.5, 0)
    c.path("M212,246 L248,246")
    # panel
    c.text(252, T, "Adaptive multi-agent panel", 22, 600); c.rect(252, 60, 520, 372, "#F5F8FC", "#B8CDE6"); B = "#0B5CAD"
    for i, m in enumerate(o):
        x = 268 + i * 166; c.rect(x, 78, 156, 212, "#FFFFFF", "#C7D2E0"); c.text(x + 14, 108, NM[m][0], 20, 600); c.text(x + 142, 108, NM[m][1], 20, 400, SUB, "end")
        for j, r in enumerate(("Generalist", "Evidence", "Diagnostic", "Reasoning")): y = 118 + j * 43; st = "1" if i == 0 and j == 0 else str(i + 2); c.rect(x + 10, y, 136, 36, "#E8F0F9", "#E8F0F9", 9); c.text(x + 20, y + 25, r, 20); c.badge(x + 141, y + 5, st, B)
    c.rect(268, 304, 488, 58, "#FFF6E9", "#E7C893", 12); c.text(284, 340, "Critic: reads the panel's opinions, re-answers", 20); c.badge(738, 312, "5", "#8A4B08")
    k = fz["kappa"]; c.text(512, 392, "Stages 1–5 run in order; stop when the", 20, 400, SUB, "middle"); c.text(512, 417, f"top posterior reaches κ = {k:g}" if k < 9 else "top posterior is high enough", 20, 400, SUB, "middle"); c.path("M772,246 L808,246")
    # aggregation
    c.text(812, T, "Uncertainty-aware pooling", 22, 600); c.rect(812, 60, 286, 372, "#F9FAFB")
    S = (("Per-agent calibration", "temperature, label bias"), ("Correlation-aware pool", "reliability, shared errors"), ("Disagreement features", "D, V, U for each option"), ("Adjusted posterior", "p(y | x) and score S(x, y)"))
    for i, (a, b) in enumerate(S):
        y = 76 + i * 88; c.rect(826, y, 258, 70, "#FFFFFF", "#D1D5DB", 12); c.text(840, y + 30, a, 20, 600); c.text(840, y + 55, b, 20, 400, SUB)
        if i < 3: c.path(f"M955,{y + 70} L955,{y + 86}", sw=2)
    # controller
    c.text(1138, T, "Conformal controller", 22, 600); OX = (("Answer", "one option", "error ≤ r, prob. 1 − δ", "#E7F4EF", "#007F5F"), ("Prediction set", "plausible options", "coverage ≥ 1 − α", "#E8F0F9", B), ("Abstain", "refer to clinician", "no claim is made", "#F3F4F6", "#6B7280"))
    for i, (a, b, d, f, s) in enumerate(OX): y = 60 + i * 128; c.rect(1138, y, 278, 116, f, s, 14, 2.2); c.text(1156, y + 34, a, 21, 600, s if i < 2 else "#374151"); c.text(1156, y + 64, b, 20); c.text(1156, y + 94, d, 20, 400, SUB)
    c.path("M1098,246 L1134,246"); c.path("M1098,246 L1116,246 L1116,118 L1134,118"); c.path("M1098,246 L1116,246 L1116,374 L1134,374")
    # data lane
    c.text(16, 520, "Data roles", 22, 600); D = ((252, 846, "Development questions", "fit and freeze prompts, calibration maps, weights, cascade, score, and routing rule", "#F5F3FF", "#7C6BB0"), (1138, 278, "Calibration, half A", "certifies single answers", "#E7F4EF", "#007F5F"), (1138, 278, "Calibration, half B", "calibrates prediction sets", "#E8F0F9", B))
    x, w, a, b, f, s = D[0]; c.rect(x, 488, w, 86, f, s, 14, 2); c.text(x + 18, 522, a, 20, 600); c.text(x + 18, 552, b, 20, 400, SUB); c.path("M512,488 L512,436", SUB, 2.2, "7 6"); c.path("M955,488 L955,436", SUB, 2.2, "7 6")
    x, w, a, b, f, s = D[1]; c.rect(x, 488, w, 86, f, s, 14, 2); c.text(x + 16, 522, a, 20, 600); c.text(x + 16, 552, b, 19.5, 400, SUB)
    x, w, a, b, f, s = D[2]; c.rect(x, 590, w, 86, f, s, 14, 2); c.text(x + 16, 624, a, 20, 600); c.text(x + 16, 654, b, 19.5, 400, SUB); c.path("M1277,488 L1277,436", SUB, 2.2, "7 6")
    c.rect(252, 590, 846, 86, "#FFFFFF", "#D1D5DB", 14, 2); c.text(270, 624, "Test questions", 20, 600); c.text(270, 654, "used only after the configuration is frozen", 20, 400, SUB)
    c.out("architecture")
if __name__ == "__main__":
    p = R / "configs/frozen.json"; architecture(json.loads(p.read_text()) if p.exists() else dict(order=["qwen", "llama", "gemma"], kappa=0.8)); print("figure architecture")
