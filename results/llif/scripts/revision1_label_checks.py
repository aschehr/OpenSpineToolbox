"""Combine the plausibility bounds with the label-consistency checks and report
prevalence before and after excluding the cases they identify, and after
excluding cases the dataset labels as transitional (lstv_label), plus the
roll-corrected and midline-split sensitivity comparisons for Yang crest height.

Label checks (from data/qc_screen_full802.jsonl):
  L4/L5 label error: L4 inferior-anterior corner more than 8 mm below the L5
    superior-anterior corner, or L4 centroid below the L5 centroid.
  Hip label error: one hip label more than twice the size of the other, or no
    hip labels.
Inputs are the saved per-case outputs; no images are needed. Writes
data/revision1_label_checks.json.
"""
from __future__ import annotations

import json
import os

import numpy as np

import revision1_analyses as ra

DATA = ra.DATA


def jsonl(name):
    with open(os.path.join(DATA, name)) as fh:
        return {r["case_id"]: r for r in map(json.loads, filter(str.strip, fh))}


def spine_error(q):
    c, z = q.get("corners_z") or {}, q.get("centroid_z") or {}
    a, b = c.get("L4_inferior_anterior_z"), c.get("L5_superior_anterior_z")
    corner = a is not None and b is not None and a - b < -8.0
    centroid = z.get("L4") is not None and z.get("L5") is not None and z["L4"] < z["L5"]
    return corner or centroid


def hip_missing(q):
    h = q.get("hip_voxels") or {}
    return not h.get("right") or not h.get("left")


def hip_error(q):
    return not hip_missing(q) and q["hip_ratio"] > 2.0


def prevalence(rows):
    f = [ra.flags(r) for r in rows]
    out = {k: ra.prev(sum(1 for x in f if x[k]), sum(1 for x in f if x[k] is not None)) for k in ("crest", "pill", "hu")}
    two = [x for x in f if x["crest"] is not None and x["hu"] is not None]
    out["crest_or_hu"] = ra.prev(sum(1 for x in two if x["crest"] or x["hu"]), len(two))
    return out


def yang(rec, key):
    y = rec.get(key)
    return y["value"] if ra.ok(y) else None


def compare(base, other):
    ids = [c for c in base if base[c] is not None and other.get(c) is not None]
    d = np.array([other[c] - base[c] for c in ids])
    return {"n": len(ids), "mean_diff": round(float(d.mean()), 2), "p95_abs_diff": round(float(np.percentile(abs(d), 95)), 2),
            "abs_diff_lt_1mm": int((abs(d) < 1).sum()), "abs_diff_gt_2mm": int((abs(d) > 2).sum()),
            "above_12mm_primary": sum(base[c] > ra.YANG_CUT for c in ids), "above_12mm_other": sum(other[c] > ra.YANG_CUT for c in ids)}


def main():
    rows, qc = ra.load(), jsonl("qc_screen_full802.jsonl")
    bounds = {"obliq": (0, 30), "yang": (-40, 50), "LL": (-10, 90), "PI": (20, 90), "PT": (-15, 50), "hu": (0, 400)}
    implausible = {r["case_id"] for r in rows for k, (lo, hi) in bounds.items() if r[k] is not None and not lo <= r[k] <= hi}
    spine = {c for c, q in qc.items() if spine_error(q)}
    hips = {c for c, q in qc.items() if hip_error(q)}
    nohip = {c for c, q in qc.items() if hip_missing(q)}
    label = spine | hips | nohip
    excluded = implausible | label
    out = {"n_implausible": len(implausible), "n_l4_l5_label_error": len(spine), "n_hip_label_error": len(hips),
           "n_no_hip_labels": len(nohip), "n_label_checks": len(label), "n_both_steps": len(implausible & label),
           "n_excluded": len(excluded), "excluded_cases": sorted(excluded),
           "prevalence_all": prevalence(rows),
           "prevalence_after_bounds": prevalence([r for r in rows if r["case_id"] not in implausible]),
           "prevalence_after_all_checks": prevalence([r for r in rows if r["case_id"] not in excluded])}
    normal = [r for r in rows if r["lstv"] == "normal"]
    out["n_labeled_transitional"] = len(rows) - len(normal)
    out["prevalence_without_labeled_transitional"] = prevalence(normal)
    base = {r["case_id"]: r["yang"] for r in rows}
    pel, mid = jsonl("crest_pelvis_frame_full802.jsonl"), jsonl("crest_midline_full802.jsonl")
    out["roll_corrected_vs_primary"] = compare(base, {c: yang(r, "yang_pelvis") for c, r in pel.items()})
    m = {c: yang(r, "yang") for c, r in mid.items()}
    out["midline_split_vs_primary"] = compare(base, m)
    out["midline_split_after_all_checks"] = compare({c: v for c, v in base.items() if c not in excluded}, m)
    with open(os.path.join(DATA, "revision1_label_checks.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
