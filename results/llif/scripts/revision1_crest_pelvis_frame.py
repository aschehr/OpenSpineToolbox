"""Recompute crest level, obliquity and Yang crest height in a roll-corrected
frame.

The primary analysis measures these along the scanner's cranio-caudal axis.
Here the superior axis is the scanner superior axis with the patient's roll
removed: S_pelvis = unit(S - (S.lr) lr), where lr is the bicoxofemoral
(femoral-head) left-right axis the rest of the toolbox already uses. Pitch
(pelvic tilt about the L-R axis) is posture and is deliberately not removed.

Streams one label map at a time from the pinned dataset revision, deletes it
after use, and checkpoints to data/crest_pelvis_frame_full802.jsonl.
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
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "crest_pelvis_frame_full802.jsonl")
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

    ids_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", revision=PINNED_REVISION,
                               filename="dataset_labels.json")
    label_ids = load_label_ids(ids_path)
    path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", revision=PINNED_REVISION,
                           filename=f"labels/{case_id}_label.nii.gz")
    try:
        lab, aff = load_label(path)
        S = unit(WORLD_SUPERIOR)
        lr = _lr_axis(lab, aff, label_ids, S, 0.35, 50)
        rec = {"case_id": case_id}
        if lr is None:
            rec["qc_flags"] = ["no_lr_axis"]
            return rec
        sp = unit(S - float(S @ lr) * lr)
        rec["roll_deg"] = round(math.degrees(math.asin(max(-1.0, min(1.0, float(S @ lr))))), 3)
        rec["crest_height_pelvis"] = crest_height_from_label(lab, aff, label_ids, case_id=case_id, sup_axis=sp)
        rec["yang_pelvis"] = yang_crest_height_from_label(lab, aff, label_ids, case_id=case_id, sup_axis=sp)
        rec["qc_flags"] = ["ok"]
        return rec
    finally:
        if os.path.basename(path) != "dataset_labels.json" and not case_id == "0184":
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
