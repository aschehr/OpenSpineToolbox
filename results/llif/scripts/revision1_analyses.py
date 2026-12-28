"""Prevalence, scan-position, sex/age and plausibility analyses of the full-802 outputs.

Inputs (no images needed): llif_report_full802.jsonl, vertebral_hu_full802.jsonl,
and the dataset's manifest.json at the pinned revision (position/age/sex/LSTV),
downloaded from Hugging Face unless a path is given as the first argument.
Outputs: data/revision1_analyses.json and printed summary tables.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
MANIFEST = sys.argv[1] if len(sys.argv) > 1 else None
OUT = os.path.join(DATA, "revision1_analyses.json")

YANG_CUT = 12.0
HU_CUT = 115.7
PILL_CUT = 10.0


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def prev(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None, "ci95": [lo, hi]}


def ok(rec):
    return rec is not None and rec.get("qc_flags") == ["ok"]


def load():
    path = MANIFEST
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id="anonymous-mlhc/CTSpinoPelvic1K", repo_type="dataset",
                               revision="9f69480a572624029a927bc6661309a068f1f2c3", filename="manifest.json")
    man = {m["volume_id"]: m for m in json.load(open(path))}
    rep = {}
    for line in open(os.path.join(DATA, "llif_report_full802.jsonl")):
        r = json.loads(line)
        rep[r["case_id"]] = r
    hu = {}
    for line in open(os.path.join(DATA, "vertebral_hu_full802.jsonl")):
        r = json.loads(line)
        hu[r["case_id"]] = r
    rows = []
    for cid, r in sorted(rep.items()):
        m = man.get(cid, {})
        y = r.get("yang_crest_height")
        ch = r.get("crest_height")
        pl = r.get("pi_ll") or {}
        z = (hu.get(cid) or {}).get("zhou_l1_l4_bmd")
        row = {
            "case_id": cid,
            "position": m.get("position"),
            "age": m.get("age"),
            "age_band": m.get("age_band"),
            "sex": m.get("sex"),
            "lstv": m.get("lstv_label"),
            "slice_mm": m.get("slice_thickness"),
            "yang": y["value"] if ok(y) else None,
            "obliq": ch.get("obliquity_mm") if ok(ch) else None,
            "PI": pl.get("PI") if pl.get("qc_flags") == ["ok"] else None,
            "LL": pl.get("LL") if pl.get("qc_flags") == ["ok"] else None,
            "PT": pl.get("PT") if pl.get("qc_flags") == ["ok"] else None,
            "pill": (pl.get("mismatch") or {}).get("pi_minus_ll") if pl.get("qc_flags") == ["ok"] else None,
            "hu": z["value"] if (z and z.get("value") is not None and not [f for f in z.get("qc_flags", []) if f != "ok"]) else None,
        }
        rows.append(row)
    return rows


def flags(row):
    return {
        "crest": None if row["yang"] is None else row["yang"] > YANG_CUT,
        "pill": None if row["pill"] is None else row["pill"] >= PILL_CUT,
        "hu": None if row["hu"] is None else row["hu"] < HU_CUT,
    }


def desc(vals):
    v = np.array([x for x in vals if x is not None], float)
    if len(v) == 0:
        return None
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"n": int(len(v)), "mean": round(float(v.mean()), 2), "sd": round(float(v.std(ddof=1)), 2),
            "median": round(float(med), 2), "iqr": [round(float(q1), 2), round(float(q3), 2)]}


def main():
    rows = load()
    out = {"n_cases": len(rows)}

    # prevalence of each cutoff
    f = [flags(r) for r in rows]
    out["prevalence"] = {
        "crest": prev(sum(1 for x in f if x["crest"]), sum(1 for x in f if x["crest"] is not None)),
        "pill": prev(sum(1 for x in f if x["pill"]), sum(1 for x in f if x["pill"] is not None)),
        "hu": prev(sum(1 for x in f if x["hu"]), sum(1 for x in f if x["hu"] is not None)),
    }
    all3 = [x for x in f if None not in x.values()]
    any3 = sum(1 for x in all3 if any(x.values()))
    out["prevalence"]["any_of_3"] = prev(any3, len(all3))

    # composite without PI-LL (crest + HU only)
    two = [x for x in f if x["crest"] is not None and x["hu"] is not None]
    counts = {0: 0, 1: 0, 2: 0}
    for x in two:
        counts[int(x["crest"]) + int(x["hu"])] += 1
    out["composite_crest_hu"] = {
        "n": len(two),
        "none": prev(counts[0], len(two)),
        "crest_only": prev(sum(1 for x in two if x["crest"] and not x["hu"]), len(two)),
        "hu_only": prev(sum(1 for x in two if x["hu"] and not x["crest"]), len(two)),
        "both": prev(counts[2], len(two)),
        "either": prev(counts[1] + counts[2], len(two)),
    }

    # position stratification
    pos = {}
    for p in ["supine", "prone"]:
        sub = [r for r in rows if r["position"] == p]
        sf = [flags(r) for r in sub]
        pos[p] = {
            "n": len(sub),
            "LL": desc([r["LL"] for r in sub]), "PT": desc([r["PT"] for r in sub]),
            "PI": desc([r["PI"] for r in sub]), "pill": desc([r["pill"] for r in sub]),
            "yang": desc([r["yang"] for r in sub]), "obliq": desc([r["obliq"] for r in sub]),
            "hu": desc([r["hu"] for r in sub]),
            "flag_crest": prev(sum(1 for x in sf if x["crest"]), sum(1 for x in sf if x["crest"] is not None)),
            "flag_pill": prev(sum(1 for x in sf if x["pill"]), sum(1 for x in sf if x["pill"] is not None)),
            "flag_hu": prev(sum(1 for x in sf if x["hu"]), sum(1 for x in sf if x["hu"] is not None)),
        }
    tests = {}
    sup = [r for r in rows if r["position"] == "supine"]
    pro = [r for r in rows if r["position"] == "prone"]
    for k in ["LL", "PT", "PI", "pill", "yang", "obliq", "hu"]:
        a = [r[k] for r in sup if r[k] is not None]
        b = [r[k] for r in pro if r[k] is not None]
        t = stats.ttest_ind(b, a, equal_var=False)
        tests[k] = {"diff_prone_minus_supine": round(float(np.mean(b) - np.mean(a)), 2), "p_welch": float(t.pvalue)}
    for k, key in [("crest", "flag_crest"), ("pill", "flag_pill"), ("hu", "flag_hu")]:
        a, b = pos["supine"][key], pos["prone"][key]
        tab = [[a["k"], a["n"] - a["k"]], [b["k"], b["n"] - b["k"]]]
        tests["flag_" + k] = {"p_chi2": float(stats.chi2_contingency(tab)[1])}
    pos["tests"] = tests
    pos["other_positions"] = {p: sum(1 for r in rows if r["position"] == p)
                              for p in sorted({str(r["position"]) for r in rows}) if p not in ("supine", "prone")}
    out["position"] = pos

    # age- and sex-specific prevalence with CIs
    sub_out = {}
    for label, key, levels in [("sex", "sex", ["female", "male"]),
                               ("age_band", "age_band", ["50-59", "60-69", "70-79", "80-89"])]:
        d = {}
        for lv in levels:
            sub = [r for r in rows if r[key] == lv]
            sf = [flags(r) for r in sub]
            d[lv] = {"n": len(sub)}
            for fl in ["crest", "pill", "hu"]:
                d[lv][fl] = prev(sum(1 for x in sf if x[fl]), sum(1 for x in sf if x[fl] is not None))
            two_s = [x for x in sf if x["crest"] is not None and x["hu"] is not None]
            d[lv]["crest_or_hu"] = prev(sum(1 for x in two_s if x["crest"] or x["hu"]), len(two_s))
        # chi-square across levels
        for fl in ["crest", "pill", "hu"]:
            tab = [[d[lv][fl]["k"], d[lv][fl]["n"] - d[lv][fl]["k"]] for lv in levels if d[lv][fl]["n"]]
            d["p_" + fl] = float(stats.chi2_contingency(tab)[1])
        sub_out[label] = d
    out["subgroups"] = sub_out

    # QC plausibility bounds (anatomical); report which cases they catch
    bounds = {"obliq": (0, 30), "yang": (-40, 50), "LL": (-10, 90), "PI": (20, 90), "PT": (-15, 50), "hu": (0, 400)}
    caught = {}
    for k, (lo, hi) in bounds.items():
        caught[k] = [(r["case_id"], r[k]) for r in rows if r[k] is not None and not (lo <= r[k] <= hi)]
    out["plausibility"] = {"bounds": bounds, "caught": caught}
    bad = {cid for v in caught.values() for cid, _ in v}
    keep = [r for r in rows if r["case_id"] not in bad]
    kf = [flags(r) for r in keep]
    k3 = [x for x in kf if None not in x.values()]
    k2 = [x for x in kf if x["crest"] is not None and x["hu"] is not None]
    out["after_plausibility"] = {
        "n_excluded_cases": len(bad),
        "crest": prev(sum(1 for x in kf if x["crest"]), sum(1 for x in kf if x["crest"] is not None)),
        "pill": prev(sum(1 for x in kf if x["pill"]), sum(1 for x in kf if x["pill"] is not None)),
        "hu": prev(sum(1 for x in kf if x["hu"]), sum(1 for x in kf if x["hu"] is not None)),
        "any_of_3": prev(sum(1 for x in k3 if any(x.values())), len(k3)),
        "crest_or_hu": prev(sum(1 for x in k2 if x["crest"] or x["hu"]), len(k2)),
    }
    # obliquity distribution tail
    ob = sorted([(r["obliq"], r["case_id"]) for r in rows if r["obliq"] is not None], reverse=True)[:10]
    out["obliq_top10"] = ob
    out["lstv_counts"] = {}
    for r in rows:
        out["lstv_counts"][str(r["lstv"])] = out["lstv_counts"].get(str(r["lstv"]), 0) + 1

    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
