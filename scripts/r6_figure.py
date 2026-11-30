"""
R6 figure: attention-to-mask gap examples (OCHuman, seed 0).

Step 1 — contact sheets of all drawn candidates (r6_candidates.csv, written by
r6_table.py), one PNG per type, for choosing legible examples:
    python scripts/r6_figure.py --sheet

Step 2 — final figure (2 x type 1, 2 x type 2, 1 x type 3; decision Nov 30):
    python scripts/r6_figure.py --pick type1=<iid>:<pid>,<iid>:<pid> \
        type2=<iid>:<pid>,<iid>:<pid> type3=<iid>:<pid>

Row layout (4 panels, cropped to the instance):
  type 1 / 3:  image+GT+click | attention SAM1 (= tok0) | mask SAM1 | mask tok0
  type 2:      image+GT+click | attention PRISM-SAM      | mask PRISM-SAM | mask SAM1 (reference)
Attention: final token->image, head-averaged, point token (Section 5
definition), mapped back to image space by undoing SAM's resize + pad; colour
scale normalised per panel. Masks: best-of-4 of the shown prompt (as PR).
Each panel label gives A_enrich / remote hits; values are recomputed here and
checked against r6_candidates.csv (tok0's attention is checked against SAM1's).

Outputs: <results_root>/analysis/R6/fig/{sheet_type1.png, ..., r6_gap_examples.{png,pdf},
r6_figure_rows.json}
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from prismsam import r6  # noqa: E402

MODELS_BY_TYPE = {"type1": ("sam1", "sam1", "tok0"), "type2": ("prism", "prism", "sam1"),
                  "type3": ("sam1", "sam1", "tok0")}          # (attention, mask 1, mask 2)
DISPLAY = {"sam1": "SAM1", "prism": "PRISM-SAM", "tok0": "readout-only (tok0)"}
ROW_LABEL = {"type1": "same attention,\ndifferent mask", "type2": "PRISM-SAM: high\nattention, miss",
             "type3": "low attention,\nreadout recovers"}


# ------------------------------------------------------------------ geometry

def attn_to_image(amap64, img_h, img_w):
    """64x64 attention (SAM's padded 1024 frame) -> [img_h, img_w], undoing resize + pad."""
    scale = 1024.0 / max(img_h, img_w)
    new_h, new_w = int(round(img_h * scale)), int(round(img_w * scale))
    up = cv2.resize(amap64.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(up[:new_h, :new_w], (img_w, img_h), interpolation=cv2.INTER_LINEAR)


def crop_box(gt, point, margin=0.15):
    ys, xs = np.nonzero(gt)
    x0, x1 = min(xs.min(), point[0]), max(xs.max(), point[0])
    y0, y1 = min(ys.min(), point[1]), max(ys.max(), point[1])
    mx, my = (x1 - x0) * margin + 10, (y1 - y0) * margin + 10
    h, w = gt.shape
    return (int(max(0, y0 - my)), int(min(h, y1 + my)), int(max(0, x0 - mx)), int(min(w, x1 + mx)))


# ------------------------------------------------------------------ inference

def infer(rows, device="cuda"):
    """
    rows: list of dicts with instance_id, prompt_id, type. Adds image, gt, point,
    remote mask and per-model {attn (image space), A, mask, n_hit, n_remote, miss}.
    Models are loaded one at a time.
    """
    import torch
    from prismsam import attention as A
    from prismsam import paths
    from prismsam.config import test_path
    from prismsam.datasets import och
    from prismsam.models import build_model, load_finetuned
    from prismsam.r2 import experiments
    from prismsam.utils import read_image
    from segment_anything.predictor import SamPredictor

    R = paths.get("results_root")
    root = paths.get("ochuman_root")
    index = och.OchumanIndex.from_root(root)
    recs = {index.instance_id(rec): rec for rec in och.load_records(test_path(och.DATASET, r6.FIG_SEED))}
    for r in rows:
        rec = recs[r["instance_id"]]
        r["image"] = read_image(och.image_path(root, rec))
        r["gt"] = och.gt_mask(rec)
        r["point"] = rec["points"][r["prompt_id"]]
        h, w = r["gt"].shape
        px, py = r6.click_px(r["point"], h, w)
        from prismsam.metrics import decompose_components
        comps = decompose_components(r["gt"], r6.MIN_AREA)
        r["remote"] = np.any([c for c in comps if not c[py, px]], axis=0) if comps else np.zeros_like(r["gt"], bool)
        r["out"] = {}

    by_label = {e["label"]: e for e in experiments(R, include_ablation=False)}
    for key, label in r6.LABELS.items():
        exp_dir = os.path.join(R, "results", by_label[label]["exp_name"])
        with open(os.path.join(exp_dir, "config.json")) as f:
            cfg = json.load(f)
        model = build_model(cfg, sam_checkpoint=paths.sam1_checkpoint(cfg.get("model_type", "vit_l")))
        if cfg.get("adapt") is not None:
            load_finetuned(model, os.path.join(exp_dir, f"s{r6.FIG_SEED}", "ckpt", "final.pth"))
        model.to(device).eval()
        pred = SamPredictor(model)
        fa = model.mask_decoder.transformer.final_attn_token_to_image
        with torch.no_grad():
            for r in rows:
                pred.set_image(r["image"])
                fa.last_attn = None
                masks, _, _ = pred.predict(point_coords=np.array([r["point"]]), point_labels=np.array([1]))
                o, best = r6.prompt_mask_outcome(r["gt"], masks, r["point"])
                amap = A.get_point_attn_map(fa)
                h, w = r["gt"].shape
                rem64, _, _ = A.get_remote_component_masks(r["gt"], r["point"], h, w)
                e = A.compute_remote_enrichment(amap, rem64) if rem64 is not None else float("nan")
                r["out"][key] = {"amap64": amap, "attn": attn_to_image(amap, h, w), "A": e, "mask": best,
                                 "n_hit": o["n_remote_hit"], "n_remote": o["n_remote_eval"], "miss": o["miss"]}
        del model, pred
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return rows


def check(rows, cand):
    """Recomputed values must match the candidate table (cross-GPU noise aside)."""
    msgs = []
    c = cand.set_index(["instance_id", "prompt_id"])
    for r in rows:
        k = (r["instance_id"], r["prompt_id"])
        d = np.abs(r["out"]["tok0"]["amap64"] - r["out"]["sam1"]["amap64"]).max()
        if d > 0:
            msgs.append(f"{k}: tok0 attention != SAM1 attention (max |diff| {d:.2g})")
        if k not in c.index:
            continue
        for m in r6.LABELS:
            if abs(r["out"][m]["A"] - c.loc[k, f"A_{m}"]) > 1e-3 * max(1, abs(c.loc[k, f"A_{m}"])):
                msgs.append(f"{k}: A_{m} {r['out'][m]['A']:.4f} vs table {c.loc[k, f'A_{m}']:.4f}")
            if bool(r["out"][m]["miss"]) != bool(c.loc[k, f"miss_{m}"]):
                msgs.append(f"{k}: miss_{m} differs from table")
    return msgs


# ------------------------------------------------------------------ rendering

def render(rows, out_path, title=None, show_ids=False, attn_pct=99.0, attn_gamma=0.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(11.0, 2.75 * n + 0.6), squeeze=False)
    prev = None
    for i, r in enumerate(rows):
        y0, y1, x0, x1 = crop_box(r["gt"], r["point"])
        img, gt, rem = r["image"][y0:y1, x0:x1], r["gt"][y0:y1, x0:x1], r["remote"][y0:y1, x0:x1]
        pt = (r["point"][0] - x0, r["point"][1] - y0)
        gray = img.mean(-1) / 255.0
        a_key, m1, m2 = MODELS_BY_TYPE[r["type"]]

        def deco(ax):
            ax.contour(gt, [0.5], colors="lime", linewidths=0.9)
            if rem.any():
                ax.contour(rem, [0.5], colors="magenta", linewidths=1.3, linestyles="--")
            ax.plot(*pt, marker="*", ms=12, mec="k", mfc="yellow")
            ax.set_xticks([]), ax.set_yticks([])

        ax = axes[i]
        ax[0].imshow(img), deco(ax[0])
        ax[0].set_title("Image, GT, click", fontsize=8.5)
        lbl = ROW_LABEL[r["type"]] if r["type"] != prev else ""
        if show_ids:
            lbl = f"{r['type']} {r.get('protocol', '')} #{r.get('draw', '')}\n{r['instance_id']}\np{r['prompt_id']}"
        ax[0].set_ylabel(lbl, fontsize=8.5, rotation=0, ha="right", va="center", labelpad=6)
        prev = r["type"]

        o = r["out"][a_key]
        att = o["attn"][y0:y1, x0:x1]
        # display only: clip at the attn_pct percentile of the crop, then gamma (heavy-tailed maps
        # are otherwise invisible). A_enrich is computed on the raw 64x64 map, not on this.
        vis = np.clip(att / (np.percentile(att, attn_pct) + 1e-12), 0, 1) ** attn_gamma
        ax[1].imshow(gray, cmap="gray"), ax[1].imshow(vis, cmap="inferno", alpha=0.65)
        deco(ax[1])
        who = "SAM1 (= tok0)" if a_key == "sam1" else DISPLAY[a_key]
        ax[1].set_title(f"Attention: {who}", fontsize=8.5)
        ax[1].text(0.02, 0.97, f"$A_{{enrich}}$ = {o['A']:.1f}", transform=ax[1].transAxes, va="top",
                   color="w", fontsize=8.5, bbox=dict(fc="k", alpha=0.6, lw=0))

        for col, m in ((2, m1), (3, m2)):
            o = r["out"][m]
            ov = np.zeros(gray.shape + (4,))
            ov[o["mask"][y0:y1, x0:x1]] = [0.1, 0.5, 1.0, 0.55]
            ax[col].imshow(gray, cmap="gray", alpha=0.6), ax[col].imshow(ov), deco(ax[col])
            ref = " (reference)" if (r["type"] == "type2" and col == 3) else ""
            ax[col].set_title(f"Mask: {DISPLAY[m]}{ref}", fontsize=8.5)
            ok = not o["miss"]
            ax[col].text(0.02, 0.97, f"remote {o['n_hit']}/{o['n_remote']}", transform=ax[col].transAxes,
                         va="top", color="w", fontsize=8.5,
                         bbox=dict(fc="green" if ok else "firebrick", alpha=0.85, lw=0))
    leg = [Line2D([], [], color="lime", label="GT instance"),
           Line2D([], [], color="magenta", ls="--", label="remote GT component(s)"),
           Line2D([], [], marker="*", color="w", mfc="yellow", mec="k", ms=11, label="single point prompt"),
           Patch(fc=(0.1, 0.5, 1.0, 0.55), label="predicted mask (best of 4 for this prompt)")]
    fig.legend(handles=leg, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0.5 / (2.75 * n + 0.6), 1, 0.98 if title else 1])
    fig.savefig(out_path, dpi=170)
    if out_path.endswith(".png"):
        fig.savefig(out_path[:-4] + ".pdf")
    plt.close(fig)


def parse_pick(items):
    rows = []
    for it in items:
        t, spec = it.split("=", 1)
        for p in spec.split(","):
            iid, pid = p.rsplit(":", 1)
            rows.append({"type": t, "instance_id": iid, "prompt_id": int(pid)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sheet", action="store_true")
    g.add_argument("--pick", nargs="+")
    ap.add_argument("--protocol", default=None, help="--sheet only: v1 | v2 (default: all)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--attn_pct", type=float, default=99.0, help="display clip percentile (crop)")
    ap.add_argument("--attn_gamma", type=float, default=0.5, help="display gamma; 1 = linear")
    args = ap.parse_args()

    from prismsam import paths
    out_dir = os.path.join(paths.get("results_root"), "analysis", "R6", "fig")
    os.makedirs(out_dir, exist_ok=True)
    cand = pd.read_csv(os.path.join(os.path.dirname(out_dir), "r6_candidates.csv"))

    if args.sheet:
        sel = cand if args.protocol is None else cand[cand["protocol"] == args.protocol]
        rows = [{"type": r["type"], "instance_id": r["instance_id"], "prompt_id": int(r["prompt_id"]),
                 "draw": int(r["draw"]), "protocol": r["protocol"]} for _, r in sel.iterrows()]
    else:
        rows = parse_pick(args.pick)
        want = [("type1", 2), ("type2", 2), ("type3", 1)]
        got = [(t, sum(r["type"] == t for r in rows)) for t, _ in want]
        if got != want:
            print(f"warning: picked {got}, agreed layout is {want}")
        drawn = set(zip(cand["instance_id"], cand["prompt_id"]))
        off = [(r["instance_id"], r["prompt_id"]) for r in rows if (r["instance_id"], r["prompt_id"]) not in drawn]
        if off:
            sys.exit(f"picked outside the random draw (not allowed by the selection protocol): {off}")
    rows = infer(rows, args.device)
    msgs = check(rows, cand)
    for m in msgs:
        print("CHECK:", m)

    if args.sheet:
        for t in ["type1", "type2", "type3"]:
          for pv in ["v1", "v2"]:
            sub = [r for r in rows if r["type"] == t and r["protocol"] == pv]
            if sub:
                render(sub, os.path.join(out_dir, f"sheet_{t}_{pv}.png"),
                       title=f"R6 candidates — {t}, protocol {pv} (seed {r6.FIG_SEED}, random draw)", show_ids=True,
                       attn_pct=args.attn_pct, attn_gamma=args.attn_gamma)
    else:
        render(rows, os.path.join(out_dir, "r6_gap_examples.png"), attn_pct=args.attn_pct, attn_gamma=args.attn_gamma)
        with open(os.path.join(out_dir, "r6_figure_rows.json"), "w") as f:
            proto = {(a, int(b)): c for a, b, c in zip(cand["instance_id"], cand["prompt_id"], cand["protocol"])}
            json.dump([{"type": r["type"], "instance_id": r["instance_id"], "prompt_id": r["prompt_id"],
                        "protocol": proto.get((r["instance_id"], r["prompt_id"])),
                        **{f"A_{m}": r["out"][m]["A"] for m in r6.LABELS},
                        **{f"hit_{m}": f"{r['out'][m]['n_hit']}/{r['out'][m]['n_remote']}" for m in r6.LABELS}}
                       for r in rows], f, indent=2)
    print(f"[r6_figure] -> {out_dir}" + (f" ({len(msgs)} check messages)" if msgs else ""))


if __name__ == "__main__":
    main()
