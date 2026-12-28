"""Figure 4: overlap of the two subsidence-related cutoffs (crest height > 12 mm,
mean L1-L4 HU < 115.7). PI-LL is reported separately.
Same style as build_manuscript_figures.py. Writes manuscript/figures/revision1/Figure4.{tif,pdf,png}."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

LLIF = Path(__file__).resolve().parents[1]
OUT = LLIF / "manuscript/figures/revision1"
OUT.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
DOUBLE_COL = 174 * MM
BLACK, GREY = "#000000", "#8c8c8c"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})

ok = lambda d: d is not None and d.get("qc_flags") == ["ok"]
R = {json.loads(l)["case_id"]: json.loads(l) for l in open(LLIF / "data/llif_report_full802.jsonl")}
H = {json.loads(l)["case_id"]: json.loads(l) for l in open(LLIF / "data/vertebral_hu_full802.jsonl")}
combos, rows = Counter(), []
for cid, r in R.items():
    y = r["yang_crest_height"]
    z = (H.get(cid) or {}).get("zhou_l1_l4_bmd") or {}
    zok = z.get("value") is not None and not [f for f in z.get("qc_flags", []) if f != "ok"]
    if not (ok(y) and zok):
        continue
    k = (y["value"] > 12, z["value"] < 115.7)
    combos[k] += 1
    rows.append([cid, int(k[0]), int(k[1])])
n = sum(combos.values())

fig, ax = plt.subplots(figsize=(DOUBLE_COL * 0.55, DOUBLE_COL * 0.36))
for x in (-0.55, 0.55):
    ax.add_patch(mpatches.Circle((x, 0), 1.0, facecolor=GREY, alpha=0.18, edgecolor=BLACK, lw=0.7))
labels = ["Crest height > 12 mm", "L1-L4 HU < 115.7"]
for i, x in enumerate((-1.25, 1.25)):
    tot = sum(c for k, c in combos.items() if k[i])
    ax.text(x, 1.3, f"{labels[i]}\n(n = {tot})", ha="center", va="center", fontsize=7, fontweight="bold")
for k, x in {(True, False): -1.0, (True, True): 0.0, (False, True): 1.0}.items():
    c = combos[k]
    ax.text(x, 0, f"{c}\n({100 * c / n:.1f}%)", ha="center", va="center", fontsize=7)
none = combos[(False, False)]
ax.text(1.95, -1.25, f"Neither: {none} ({100 * none / n:.1f}%)\nTotal: {n}", ha="right", va="center", fontsize=7)
ax.set_xlim(-2.0, 2.0); ax.set_ylim(-1.45, 1.65); ax.set_aspect("equal"); ax.axis("off")
for ext, kw in (("tif", {"pil_kwargs": {"compression": "tiff_lzw"}}), ("pdf", {"metadata": {"Creator": None, "Producer": None}}),
                ("png", {"dpi": 300, "metadata": {"Software": None}})):
    fig.savefig(OUT / f"Figure4.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
with open(OUT / "Figure4_source.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["case_id", "crest_gt_12mm", "l1_l4_hu_lt_115_7"])
    w.writerows(rows)
print(n, dict(combos))
