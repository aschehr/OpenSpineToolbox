"""SENSITIVITY ANALYSIS (the primary method is unchanged): iliac crest apex from a midline split of the
pelvis instead of the dataset's left/right hip labels.

QC review found that the dataset's right_hip/left_hip labels are partly
swapped in many cases (wrong-side label capping the crest top), which pushes
the per-label apex below the true crest top. Here both hip labels are merged
and every hip voxel is reassigned to right/left by which side of the midline
it lies on (midline = sacrum centroid, else L5, else the merged-hip centroid;
left-right axis = bicoxofemoral axis, oriented to patient right = +x RAS).
The unchanged ostk crest-height and Yang functions are then run on that
relabelled map, in the scanner frame and in the pelvis frame (roll removed).

Checkpoints to data/crest_midline_full802.jsonl.
"""

from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

PINNED_REVISION = "9f69480a572624029a927bc6661309a068f1f2c3"
REPO_ID = "anonymous-mlhc/CTSpinoPelvic1K"
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "crest_midline_full802.jsonl")
REPORT = os.path.join(os.path.dirname(__file__), "..", "data", "llif_report_full802.jsonl")
WORKERS = int(os.environ.get("OSTK_WORKERS", "3"))


def _worker(case_id: str) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import numpy as np
    from huggingface_hub import hf_hub_download
    from ostk.io import load_label
    from ostk.geometry import WORLD_SUPERIOR, unit
    from ostk.crest_height import load_label_ids, crest_height_from_label
    from ostk.crest_height_yang import yang_crest_height_from_label
    from ostk.vertebral_rotation import _lr_axis
    from ostk.masks import mask_world
    ids_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", revision=PINNED_REVISION,
                               filename="dataset_labels.json")
    label_ids = load_label_ids(ids_path)
    path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", revision=PINNED_REVISION,
                           filename=f"labels/{case_id}_label.nii.gz")
    try:
        lab, aff = load_label(path)
        lab = np.array(lab)
        S = unit(WORLD_SUPERIOR)
        rec = {"case_id": case_id}
        lr = _lr_axis(lab, aff, label_ids, S, 0.35, 50)
        if lr is None:
            lr = np.array([1.0, 0.0, 0.0]); rec["lr_fallback"] = True
        lr = unit(lr if lr[0] >= 0 else -lr)  # +x RAS = patient right
        R, L = label_ids["right_hip"], label_ids["left_hip"]
        hip = (lab == R) | (lab == L)
        if not hip.any():
            rec["qc_flags"] = ["missing_label:hips"]
            return rec
        mid = None
        for nm in ("sacrum", "L5"):
            m = lab == label_ids[nm]
            if m.sum() >= 50:
                mid = mask_world(m, aff).mean(0); rec["midline_from"] = nm; break
        idx = np.nonzero(hip)
        pts = (aff @ np.vstack([np.array(idx, float), np.ones(len(idx[0]))]))[:3].T
        if mid is None:
            mid = pts.mean(0); rec["midline_from"] = "hips"
        right = (pts - mid) @ lr > 0
        old = lab[idx]
        rec["hip_voxels_reassigned"] = int(((old == R) != right).sum())
        rec["hip_voxels_total"] = int(len(old))
        lab[idx] = np.where(right, R, L).astype(lab.dtype)
        rec["crest_height"] = crest_height_from_label(lab, aff, label_ids, case_id=case_id)
        rec["yang"] = yang_crest_height_from_label(lab, aff, label_ids, case_id=case_id)
        sp = unit(S - float(S @ lr) * lr)
        rec["roll_deg"] = round(math.degrees(math.asin(max(-1.0, min(1.0, float(S @ lr))))), 3)
        rec["crest_height_pelvis"] = crest_height_from_label(lab, aff, label_ids, case_id=case_id, sup_axis=sp)
        rec["yang_pelvis"] = yang_crest_height_from_label(lab, aff, label_ids, case_id=case_id, sup_axis=sp)
        rec["qc_flags"] = ["ok"]
        return rec
    finally:
        if not case_id == "0184":
            real = os.path.realpath(path)
            for p in {path, real}:
                try:
                    os.remove(p)
                except FileNotFoundError:
                    pass


def main() -> None:
    all_ids = sorted(json.loads(l)["case_id"] for l in open(REPORT) if l.strip())
    done = set()
    if os.path.exists(OUT_PATH):
        done = {json.loads(l)["case_id"] for l in open(OUT_PATH) if l.strip()}
    todo = [c for c in all_ids if c not in done]
    print(f"CHECKPOINT: {len(all_ids)} total, {len(done)} done, {len(todo)} remaining", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return
    n = 0
    with open(OUT_PATH, "a", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_worker, c): c for c in todo}
        for fut in as_completed(futs):
            cid = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001 -- never drop a case silently
                rec = {"case_id": cid, "error": str(e), "qc_flags": [f"exception:{type(e).__name__}"]}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n += 1
            print(f"PROGRESS: {n}/{len(todo)} ({len(done) + n}/{len(all_ids)})", flush=True)
    print(f"DONE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
