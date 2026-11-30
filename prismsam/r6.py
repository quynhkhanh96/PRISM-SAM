"""
R6 (qualitative attention-to-mask gap): shared definitions.

Unit of analysis: one (instance, prompt) pair. For each prompt the attention
(A_enrich_remote, Section 5 definition, final layer, head-averaged) is read
from the R2 attention files; the mask outcome is computed here from the
best-of-4 mask *of that prompt* (best IoU vs GT, as in PR).

Per-prompt remote recall (new, R6 only):
  GT components   = decompose_components(gt, 150)        (= RPR definition)
  remote          = GT components not containing the click (click rounded and
                    clamped exactly as attention.get_remote_component_masks)
  hit             = max IoU with a predicted component (best-of-4 mask of this
                    prompt, decomposed with the same 150 px filter) >= 0.5
  remote_recall   = n_remote_hit / n_remote_eval
  miss            = n_remote_hit < n_remote_eval  (>= 1 remote component missed)
Same matching rule as metrics.remote_part_recall, restricted to remote
components and to one prompt. It is NOT the instance-level RPR of the paper
(best mask over all K x 4 candidates, all components).
"""

import os

import numpy as np

from .metrics import best_of_n_iou, decompose_components, iou

TAU = 0.5
MIN_AREA = 150
SEEDS = [0, 1, 2, 3, 4]

# Models in the R6 table (decision Nov 30): SAM1, PRISM-SAM, tok0. Labels as in prismsam/r2.py.
LABELS = {"sam1": "SAM1 zero-shot", "prism": "PRISM-SAM (twt-lora, main)", "tok0": "nontwt-full-tok0"}

# Figure candidate criteria, fixed before looking at any example (Nov 30).
FIG_SEED = 0                 # tok0 attention == SAM1 attention exactly on seed 0
FIG_MIN_REMOTE_TOKENS = 16   # remote union >= 16 of 4096 grid tokens (A not dominated by tiny areas)
FIG_MAX_N_REMOTE = 2         # readability
FIG_N_DRAW = 6               # random candidates per type; 2 (type 1, 2) / 1 (type 3) kept
FIG_RNG = 20261130
FIG_HIGH_Q = 0.75            # "high" attention in the figure: >= SAM1 per-prompt Q75
FIG_LOW_Q = 0.25             # "low" attention in the figure: <= SAM1 per-prompt Q25

# Protocol v2 (Nov 30, after figure v1): A_enrich is computed on the UNION of remote
# components, so with n_remote = 2 a high value can come from a component that IS
# recovered while the missed one is not attended (seen in v1 rows 1 and 3). For the
# types whose message is "high attention, still missed" (1, 2), v2 draws require
# exactly one remote component, so the attended region is the missed one.
# Type 3 (low attention) is unaffected and keeps its v1 draw.
FIG_V2_TYPES = ("type1", "type2")
FIG_V2_N_REMOTE = 1
FIG_V2_RNG = 20261131


def click_px(point, img_h, img_w):
    """Click rounding / clamping identical to attention.get_remote_component_masks."""
    px = max(0, min(int(round(point[0])), img_w - 1))
    py = max(0, min(int(round(point[1])), img_h - 1))
    return px, py


def prompt_mask_outcome(gt, masks4, point, tau=TAU, min_area=MIN_AREA):
    """
    -> dict for one prompt: best_mask_idx, iou, n_valid_eval, n_remote_eval,
       n_remote_hit, remote_recall (NaN if no remote), miss (None if no remote),
       clicked_hit (None if the click is on no valid component).
    Also returns the best mask (bool array) as second value.
    """
    s, j = best_of_n_iou(gt, list(masks4))
    best = np.asarray(masks4[j]).astype(bool)
    h, w = gt.shape
    px, py = click_px(point, h, w)
    gt_comps = decompose_components(gt, min_area)
    pred_comps = decompose_components(best, min_area)

    def hit(G):
        return bool(pred_comps) and max(iou(G, P) for P in pred_comps) >= tau

    remote = [G for G in gt_comps if not G[py, px]]
    clicked = [G for G in gt_comps if G[py, px]]
    n_hit = sum(hit(G) for G in remote)
    return {
        "best_mask_idx": int(j), "iou": float(s),
        "n_valid_eval": len(gt_comps), "n_remote_eval": len(remote), "n_remote_hit": int(n_hit),
        "remote_recall": float(n_hit / len(remote)) if remote else float("nan"),
        "miss": (n_hit < len(remote)) if remote else None,
        "clicked_hit": hit(clicked[0]) if clicked else None,
    }, best


def r6_stem(exp_dir, seed):
    """zero-shot and fine-tuned both use s{seed} (train seed = test seed)."""
    return os.path.join(exp_dir, f"s{seed}", "eval", f"r6__och-test_s{seed}")


def attn_prompts_path(exp_dir, seed):
    return os.path.join(exp_dir, f"s{seed}", "eval", f"attn__och-test_s{seed}.prompts.parquet")


def pr_prompts_path(exp_dir, seed):
    return os.path.join(exp_dir, f"s{seed}", "eval", f"pr__och-test_s{seed}.prompts.parquet")
