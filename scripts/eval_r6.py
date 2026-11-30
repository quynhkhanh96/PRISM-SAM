"""
R6 — per-prompt mask outcome on remote components (OCHuman PR prompts).

Same model loading, test file, prompts and predictor call as eval_pr.py /
eval_attn.py, so rows pair with the attention files (R2) and the PR files on
(instance_id, prompt_id). Definitions: prismsam/r6.py.

    python scripts/eval_r6.py --exp_dir <results>/zs__sam1 --test_seed 0
    python scripts/eval_r6.py --exp_dir <results>/<exp> --train_seed 0 --test_seed 0

Writes <exp>/s{seed}/eval/:
  r6__och-test_s{t}.prompts.parquet   one row per (instance, prompt):
      best_mask_idx, iou, n_valid_eval, n_remote_eval, n_remote_hit,
      remote_recall, miss, clicked_hit,
      enrich_remote_recomputed   final-layer A_enrich of this run (verbatim path)
  r6__och-test_s{t}.summary.json      meta + consistency checks against the
      existing attention file (enrich_remote, n_remote) and PR file (iou,
      best_mask_idx). Differences are expected only from cross-GPU noise.

The analysis uses the attention values of the R2 files (so R6 and R2 share one
source); `enrich_remote_recomputed` is only a consistency check.
"""

import argparse
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from prismsam import attention as A  # noqa: E402
from prismsam import paths  # noqa: E402
from prismsam import r6  # noqa: E402
from prismsam.config import test_path  # noqa: E402
from prismsam.datasets import och  # noqa: E402
from prismsam.models import build_model, load_finetuned  # noqa: E402
from prismsam.utils import read_image  # noqa: E402
from segment_anything.predictor import SamPredictor  # noqa: E402

assert r6.MIN_AREA == A.min_component_area


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def consistency(df, exp_dir, seed):
    out = {}
    ap = r6.attn_prompts_path(exp_dir, seed)
    if os.path.exists(ap):
        a = pd.read_parquet(ap, columns=["instance_id", "prompt_id", "enrich_remote", "n_remote"])
        m = df.merge(a, on=["instance_id", "prompt_id"], how="outer", indicator=True)
        both = m[m["_merge"] == "both"]
        d = (both["enrich_remote_recomputed"] - both["enrich_remote"]).abs()
        out["attn"] = {"n_rows": int(len(m)), "n_unpaired": int((m["_merge"] != "both").sum()),
                       "max_abs_dE": float(d.max()) if len(d) else None,
                       "n_dE_gt_1e-4": int((d > 1e-4).sum()),
                       "n_nan_pattern_mismatch": int((both["enrich_remote"].isna()
                                                      != both["enrich_remote_recomputed"].isna()).sum()),
                       "n_remote_mismatch": int((both["n_remote"] != both["n_remote_eval"]).sum())}
    else:
        out["attn"] = None
    pp = r6.pr_prompts_path(exp_dir, seed)
    if os.path.exists(pp):
        p = pd.read_parquet(pp, columns=["instance_id", "prompt_id", "iou", "best_mask_idx"])
        m = df.merge(p, on=["instance_id", "prompt_id"], suffixes=("", "_pr"))
        out["pr"] = {"n_rows": int(len(m)),
                     "max_abs_diou": float((m["iou"] - m["iou_pr"]).abs().max()),
                     "n_best_idx_mismatch": int((m["best_mask_idx"] != m["best_mask_idx_pr"]).sum())}
    else:
        out["pr"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--train_seed", type=int, default=-1)
    ap.add_argument("--test_seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with open(os.path.join(args.exp_dir, "config.json")) as f:
        cfg = json.load(f)
    method = cfg.get("exp_name", os.path.basename(os.path.normpath(args.exp_dir)))
    if cfg.get("adapt") is None:
        args.train_seed, ckpt, seed_dir = -1, None, args.test_seed
    else:
        if args.train_seed < 0:
            sys.exit("--train_seed is required for a fine-tuned experiment")
        if args.train_seed != args.test_seed:
            sys.exit("R6 pairs train seed s with test seed s")
        ckpt = os.path.join(args.exp_dir, f"s{args.train_seed}", "ckpt", "final.pth")
        seed_dir = args.train_seed
    stem = r6.r6_stem(args.exp_dir, seed_dir)
    test_file = test_path(och.DATASET, args.test_seed)

    model = build_model(cfg, sam_checkpoint=paths.sam1_checkpoint(cfg.get("model_type", "vit_l")))
    ckpt_kind = load_finetuned(model, ckpt) if ckpt else "zero-shot"
    model.to(args.device).eval()
    predictor = SamPredictor(model)
    final_attn = model.mask_decoder.transformer.final_attn_token_to_image
    print(f"[eval_r6] {method} ckpt={ckpt} ({ckpt_kind}) test={test_file}")

    root = paths.get("ochuman_root")
    index = och.OchumanIndex.from_root(root)
    records = och.load_records(test_file)
    if args.limit:
        records = records[:args.limit]

    keys = {"method": method, "train_seed": args.train_seed, "test_seed": args.test_seed}
    rows = []
    with torch.no_grad():
        for rec in tqdm(records):
            iid = index.instance_id(rec)
            predictor.set_image(read_image(och.image_path(root, rec)))
            img_h, img_w = rec["image_size"]
            gt = och.gt_mask(rec)
            for pid, point in enumerate(rec["points"]):
                final_attn.last_attn = None
                masks, _, _ = predictor.predict(point_coords=np.array([point]),
                                                point_labels=np.array([1]))   # = eval_pr.py
                out, _ = r6.prompt_mask_outcome(gt, masks, point)
                amap = A.get_point_attn_map(final_attn)
                remote_64, n_remote, _ = A.get_remote_component_masks(gt, point, img_h, img_w)
                e = A.compute_remote_enrichment(amap, remote_64) if remote_64 is not None else None
                if n_remote != out["n_remote_eval"]:
                    raise RuntimeError(f"{iid} p{pid}: n_remote {n_remote} (attention) "
                                       f"!= {out['n_remote_eval']} (metrics decomposition)")
                rows.append(dict(keys, instance_id=iid, prompt_id=pid, **out,
                                 enrich_remote_recomputed=float(e) if e is not None else float("nan")))

    df = pd.DataFrame(rows)
    df["miss"] = df["miss"].astype("boolean")
    df["clicked_hit"] = df["clicked_hit"].astype("boolean")
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    df.to_parquet(stem + ".prompts.parquet", index=False)
    meta = {"config": cfg, "ckpt": ckpt, "ckpt_kind": ckpt_kind, "test_file": os.path.abspath(test_file),
            "git": git_hash(), "limit": args.limit, "tau": r6.TAU, "min_area": r6.MIN_AREA,
            "device_name": (torch.cuda.get_device_name() if args.device.startswith("cuda")
                            and torch.cuda.is_available() else args.device),
            "torch": torch.__version__}
    with open(stem + ".summary.json", "w") as f:
        json.dump({"keys": keys, "consistency": consistency(df, args.exp_dir, seed_dir), "meta": meta},
                  f, indent=2)
    print(f"[eval_r6] saved {stem}.*")


if __name__ == "__main__":
    main()
