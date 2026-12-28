"""Label-only QC screen over all 802 cases.

Two label-consistency checks, added after visual review of the validation cases:
  1. L4/L5 order: the L4 inferior anterior corner must lie cranial to the L5
     superior anterior corner (and the L4 centroid cranial to the L5 centroid).
     A violation means the dataset's L4/L5 labels are mixed.
  2. Hip label balance: ratio of the larger to the smaller hip label voxel count.
     A large ratio means a left/right hip label swap or merge.
Streams one label map at a time (pinned revision), deletes it after use,
checkpoints to data/qc_screen_full802.jsonl.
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
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "qc_screen_full802.jsonl")
REPORT = os.path.join(os.path.dirname(__file__), "..", "data", "llif_report_full802.jsonl")
WORKERS = int(os.environ.get("OSTK_WORKERS", "3"))


def _worker(case_id: str) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import numpy as np
    from huggingface_hub import hf_hub_download
    from ostk.io import load_label
    from ostk.geometry import WORLD_SUPERIOR, unit
    from ostk.crest_height import load_label_ids
    from ostk.spine import endplate_corner_landmarks
    from ostk.vertebral_rotation import _lr_axis
    from ostk.masks import mask_world
    ids_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", revision=PINNED_REVISION,
                               filename="dataset_labels.json")
    label_ids = load_label_ids(ids_path)
    path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", revision=PINNED_REVISION,
                           filename=f"labels/{case_id}_label.nii.gz")
    try:
        lab, aff = load_label(path)
        lab = np.asarray(lab)
        S = unit(WORLD_SUPERIOR)
        rec = {"case_id": case_id}
        nR = int((lab == label_ids["right_hip"]).sum())
        nL = int((lab == label_ids["left_hip"]).sum())
        rec["hip_voxels"] = {"right": nR, "left": nL}
        rec["hip_ratio"] = round(max(nR, nL) / min(nR, nL), 3) if min(nR, nL) > 0 else None
        cz = {}
        for lv in ("L4", "L5"):
            m = lab == label_ids[lv]
            cz[lv] = float(mask_world(m, aff).mean(0) @ S) if m.any() else None
        rec["centroid_z"] = cz
        lr = _lr_axis(lab, aff, label_ids, S, 0.35, 50)
        lr = lr if lr is not None else unit(np.array([1.0, 0.0, 0.0]))
        corners = {}
        for lv, w in (("L4", "inferior"), ("L5", "superior")):
            r = endplate_corner_landmarks(lab, aff, lv, w, label_ids, sup_axis=S, lr=lr)
            corners[f"{lv}_{w}_anterior_z"] = None if r is None else float(np.asarray(r["anterior_corner"]) @ S)
        rec["corners_z"] = corners
        flags = []
        a, b = corners["L4_inferior_anterior_z"], corners["L5_superior_anterior_z"]
        if a is not None and b is not None and a <= b:
            flags.append("l4_corner_not_above_l5")
        if cz["L4"] is not None and cz["L5"] is not None and cz["L4"] <= cz["L5"]:
            flags.append("l4_centroid_not_above_l5")
        if rec["hip_ratio"] is None:
            flags.append("hip_label_missing")
        elif rec["hip_ratio"] > 2:
            flags.append("hip_ratio_gt_2")
        rec["qc_flags"] = flags or ["ok"]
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
