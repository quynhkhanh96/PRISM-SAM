"""
OVIS tok0 pipeline smoke test on SYNTHETIC data (CPU, random-init SAM1 vit_b):
fake OVIS splits (RLE masks, jpg frames) + fake pre-revision EDA-OVIS folder (few-shot
files, eval sets, PRISM-SAM legacy checkpoints, reference results) ->
batch0_ovis (dry, missing reference -> exit 1, reference from json -> PASS, corrupted
reference -> REGRESSION_FAIL) -> run_ovis_tok0 (train -> PR -> tok0 sanity) ->
ovis_tok0_table. Checks plumbing, id namespacing, pairing, sanity verdict and exit
codes only — numbers are meaningless.

    python tests/smoke_ovis_pipeline.py              # ~25 min on 2 CPU cores
    python tests/smoke_ovis_pipeline.py --keep       # keep the temp folder
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from pycocotools import mask as maskUtils

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
SEEDS = [0, 1, 2, 3, 4]
CATS = ["Dog", "Horse", "Cat", "Turtle", "Vehical"]
H = W = 64


def run(env, *cmd, expect=0):
    p = subprocess.run([sys.executable, *cmd], cwd=REPO, env=env, capture_output=True, text=True)
    if p.returncode != expect:
        print(p.stdout[-4000:], p.stderr[-4000:])
        raise AssertionError(f"{cmd}: exit {p.returncode}, expected {expect}")
    return p.stdout


def rle(mask):
    r = maskUtils.encode(np.asfortranarray(mask.astype(np.uint8)))
    r["counts"] = r["counts"].decode("utf-8")
    return r


def two_blobs(shift):
    m = np.zeros((H, W), np.uint8)
    m[4 + shift:24 + shift, 4:24] = 1          # 400 px
    m[38:58, 38 - shift:58 - shift] = 1        # 400 px, disconnected
    return m


def write_split(root, split, n_videos, rng, id0=1):
    """One Dog track (2 frames) per video, plus one Horse track in the first video."""
    videos, anns = [], []
    aid = id0
    for v in range(n_videos):
        vid = id0 + v
        files = [f"{split}{v:02d}/img_{f:07d}.jpg" for f in range(2)]
        for fn in files:
            path = os.path.join(root, split, fn)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            cv2.imwrite(path, rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
        videos.append({"id": vid, "width": W, "height": H, "length": 2, "file_names": files})
        anns.append({"id": aid, "video_id": vid, "category_id": 1, "iscrowd": 0,
                     "segmentations": [rle(two_blobs(f)) for f in range(2)],
                     "areas": [800, 800], "bboxes": [None, None],
                     "occlusion": ["severe_occlusion", "slight_occlusion"]})
        aid += 1
        if v == 0:
            anns.append({"id": aid, "video_id": vid, "category_id": 2, "iscrowd": 0,
                         "segmentations": [rle(two_blobs(0)), None], "areas": [800, 0],
                         "bboxes": [None, None], "occlusion": ["slight_occlusion", None]})
            aid += 1
    cats = [{"id": i + 1, "name": c, "supercategory": "x"} for i, c in enumerate(CATS)]
    name = {"train": "annotations_train.json", "valid": "annotations_valid_withgt.json",
            "test": "annotations_test_withgt.json"}[split]
    with open(os.path.join(root, name), "w") as f:
        json.dump({"videos": videos, "annotations": anns, "categories": cats}, f)
    return videos, anns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--total_steps", type=int, default=50)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp(prefix="ovissmoke_")
    ovis_root, code, old, R = (os.path.join(tmp, x) for x in ("ovis", "EDA-OVIS", "PRISM-SAM", "res"))
    ckdir = os.path.join(tmp, "ckpt")
    for d in (ovis_root, code, old, R, ckdir):
        os.makedirs(d)
    lp = os.path.join(tmp, "local_paths.yaml")
    with open(lp, "w") as f:
        yaml.safe_dump({"ochuman_root": os.path.join(tmp, "och"), "sam_ckpt_dir": ckdir,
                        "results_root": R, "ovis_root": ovis_root, "legacy_ovis_code_dir": code,
                        "legacy_ovis_results_dir": old}, f)
    env = dict(os.environ, PRISMSAM_PATHS=lp, NO_ALBUMENTATIONS_UPDATE="1")
    os.environ["PRISMSAM_PATHS"] = lp
    try:
        # ---------------------------------------------------- fake OVIS
        tv, ta = write_split(ovis_root, "train", 3, rng)
        vv, va = write_split(ovis_root, "valid", 1, rng)
        sv, sa = write_split(ovis_root, "test", 2, rng)
        from prismsam.datasets import ovis
        merged = ovis.load_merged(ovis_root)
        dog_merged = [a for a in merged["annotations"] if a["category_id"] == 1]
        assert any(a["id"] >= 1_000_000 for a in dog_merged), "valid ids not namespaced"
        vids = {v["id"]: v for v in merged["videos"]}
        for s in SEEDS:
            recs = []
            for i in range(100):
                a = dog_merged[(i + s) % len(dog_merged)]
                f = i % 2
                recs.append({"video_id": a["video_id"], "ann_id": a["id"], "frame_idx": f,
                             "image_path": vids[a["video_id"]]["file_names"][f], "point_xy": [10, 10],
                             "rpr": 0.5, "category_id": 1, "occlusion_label": "severe_occlusion",
                             "n_gt_components": 2})
            with open(os.path.join(code, f"ovis_fewshot_Dog_train_seed{s}.json"), "w") as fh:
                json.dump(recs, fh)
        os.makedirs(os.path.join(code, "ovis_eval_sets_test"))
        test_dog = [a for a in sa if a["category_id"] == 1]
        tvids = {v["id"]: v for v in sv}
        for s in SEEDS:
            r2 = np.random.default_rng(10 + s)
            recs = []
            for a in test_dog:
                for f in range(2):
                    pts = [[int(r2.integers(6, 22)), int(r2.integers(6 + f, 22 + f))] for _ in range(5)]
                    recs.append({"video_id": a["video_id"], "ann_id": a["id"], "frame_idx": f,
                                 "image_path": tvids[a["video_id"]]["file_names"][f],
                                 "n_gt_components": 2, "category_id": 1, "is_multi_component": True,
                                 "points": pts})
            with open(os.path.join(code, "ovis_eval_sets_test", f"Dog_seed{s}.json"), "w") as fh:
                json.dump(recs, fh)

        # ---------------------------------------------------- fake SAM1 vit_b + legacy PRISM-SAM
        from prismsam.models import build_model, build_sam1, legacy_adapt_cfg
        torch.manual_seed(0)
        sam = build_sam1("vit_b", None)
        torch.save(sam.state_dict(), os.path.join(ckdir, "sam_vit_b_01ec64.pth"))
        del sam
        for s in SEEDS:
            torch.manual_seed(100 + s)
            m = build_model({"backbone": "sam1", "model_type": "vit_b", "adapt": legacy_adapt_cfg()},
                            sam_checkpoint=os.path.join(ckdir, "sam_vit_b_01ec64.pth"))
            for n, p in m.named_parameters():
                if n.endswith(".B.weight"):
                    torch.nn.init.normal_(p, std=0.02)        # non-trivial LoRA delta
            d = os.path.join(old, "OVIS_fss-v1.0_eval-prompt-v2.0_metric-v2.0",
                             f"OVIS-Dog-scopefull-projqkvo-r8-alpha8-hypermlpFalse-focal1.0-dice1.0-"
                             f"inst2-K3-ep100-shots100-fss{s}-fixedsched")
            os.makedirs(d)
            torch.save(m.state_dict(), os.path.join(d, "final.pth"))
            del m
        os.makedirs(os.path.join(R, "results", "zs__sam1"))
        with open(os.path.join(R, "results", "zs__sam1", "config.json"), "w") as fh:
            json.dump({"exp_name": "zs__sam1", "data": "och", "backbone": "sam1",
                       "model_type": "vit_b", "adapt": None}, fh)
        os.makedirs(os.path.join(R, "analysis", "R1"))
        with open(os.path.join(R, "analysis", "R1", "lr_sweep_s10.json"), "w") as fh:
            json.dump({"selected": {"nontwt-full-tok0": 3e-4}}, fh)

        # ---------------------------------------------------- batch0_ovis
        b0 = [os.path.join("scripts", "batch0_ovis.py"), "--categories", "Dog", "--model_type", "vit_b",
              "--device", "cpu"]
        out = run(env, *b0, "--dry_run")
        assert "NO LOG (json fallback)" in out
        out = run(env, *b0, expect=1)                       # no reference at all yet
        assert "0/10 PASS" in out and out.count("s0: NO_REFERENCE") == 2, out
        from batch0_ovis import prism_exp_name
        from prismsam.records import aggregate_pr
        res = os.path.join(R, "results")
        pexp = prism_exp_name("Dog")
        assert pexp == "ovis-dog__twt-lora-scfull-qkvo-r8a8__tok1__lr1e-4__tau050a150-N100__steps5000", pexp
        ref = {"Dog": {}}
        for key, exp in (("SAM1", "zs__sam1"), ("PRISM-SAM1 Vanilla", pexp)):
            vals = {}
            for s in SEEDS:
                inst = pd.read_parquet(os.path.join(res, exp, f"s{s}", "eval",
                                                    f"pr__ovis-dog-test_s{s}.instances.parquet"))
                assert inst["instance_id"].str.startswith("ovis:").all()
                for k, v in aggregate_pr(inst).items():
                    vals.setdefault(k, []).append(round(float(v), 5))
            ref["Dog"][key] = {k: {"values": v, "seeds_present": SEEDS} for k, v in vals.items()}
        # SAM1 and PRISM-SAM differ (LoRA delta loaded)
        a0 = pd.read_parquet(os.path.join(res, "zs__sam1", "s0", "eval", "pr__ovis-dog-test_s0.prompts.parquet"))
        b0p = pd.read_parquet(os.path.join(res, pexp, "s0", "eval", "pr__ovis-dog-test_s0.prompts.parquet"))
        assert list(a0.columns) == list(b0p.columns)
        with open(os.path.join(code, "ovis_aggregated_results.json"), "w") as fh:
            json.dump(ref, fh)
        out = run(env, *b0)
        assert out.count("PASS (json)") == 10, out
        # a legacy log takes precedence over the json; a wrong value must fail
        ldir = os.path.join(old, "OVIS_fss-v1.0_eval-prompt-v2.0_metric-v2.0",
                            "OVIS-Dog-scopefull-projqkvo-r8-alpha8-hypermlpFalse-focal1.0-dice1.0-"
                            "inst2-K3-ep100-shots100-fss0-fixedsched")
        good = ref["Dog"]["PRISM-SAM1 Vanilla"]
        with open(os.path.join(ldir, "eval_logs_seed0.txt"), "w") as fh:
            fh.write("category: Dog\n" + "".join(f"{k}: {v['values'][0] + (0.01 if k == 'mIoU' else 0):.5f}\n"
                                                 for k, v in good.items()))
        out = run(env, *b0, "--only", "prism", "--seeds", "0", expect=1)
        assert "REGRESSION_FAIL (log)" in out, out
        os.remove(os.path.join(ldir, "eval_logs_seed0.txt"))

        # ---------------------------------------------------- tok0 training path (1 real step)
        # Full training of SAM at 1024 px does not fit a small CPU box; one optimisation
        # step through train.py's exact data path (OVIS dataset -> augmentor -> collate ->
        # model -> loss) is checked in-process, then tok0 checkpoints are placed where
        # train.py writes them so that the runner exercises PR + sanity.
        from torch.utils.data import DataLoader
        from prismsam import adapt
        from prismsam.augment import SegmentationAugmentor, collate_fn
        from prismsam.config import fewshot_path, resolve_config
        from prismsam.datasets import train_dataset
        from prismsam.losses import SAMMultimaskLoss
        from prismsam.models import save_trainable
        from run_ovis_tok0 import raw_config
        tcfg = resolve_config(raw_config("Dog", 3e-4, args.total_steps, "vit_b"))
        fs = fewshot_path(tcfg, 0)
        assert fs.endswith("benchmarks/ovis-dog/train/tau050a150/s0/fewshot_N100.json"), fs
        ds = train_dataset("ovis-dog", fs, 100, 3, SegmentationAugmentor(target_size=1024), "cpu")
        smp = ds.records[0]
        ann = ds.ann_lookup[smp["ann_id"]]
        gt = ovis.decode_rle(ann["segmentations"][smp["frame_idx"]], H, W)
        assert gt.sum() == 800 and ann["video_id"] == smp["video_id"]
        torch.manual_seed(42)
        sam_ck = os.path.join(ckdir, "sam_vit_b_01ec64.pth")
        m = build_model(tcfg, sam_checkpoint=sam_ck)
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        params = adapt.trainable_parameters(m)
        opt = torch.optim.AdamW(params, lr=3e-4)
        # batch of 1 image: 2 images at 1024 px exceed a small CPU box's memory (GPU runs use 2)
        batched, targets = next(iter(DataLoader(ds, batch_size=1, collate_fn=collate_fn, shuffle=True)))
        assert len(batched) == 1 and batched[0]["point_coords"].shape[0] == 3, batched[0]["point_coords"].shape
        assert targets.shape == (3, 256, 256), targets.shape
        m.train()
        out = m(batched, multimask_output=True)
        loss = SAMMultimaskLoss()(torch.vstack([o["low_res_logits"] for o in out]), targets)["loss"]
        loss.backward()
        opt.step()
        changed = {n for n, p in m.named_parameters() if not torch.equal(p, before[n])}
        assert changed and all(n.startswith(("mask_decoder.output_upscaling.",
                                             "mask_decoder.output_hypernetworks_mlps."))
                               for n in changed), sorted(changed)[:5]
        del m, opt, out, loss, batched, targets
        texp = tcfg["exp_name"]
        os.makedirs(os.path.join(res, texp), exist_ok=True)
        with open(os.path.join(res, texp, "config.json"), "w") as fh:
            json.dump(tcfg, fh, indent=2)
        for s in SEEDS:
            torch.manual_seed(200 + s)
            m = build_model(tcfg, sam_checkpoint=sam_ck)
            for p in adapt.trainable_parameters(m):
                with torch.no_grad():
                    p.add_(0.01 * torch.randn_like(p))
            os.makedirs(os.path.join(res, texp, f"s{s}", "ckpt"), exist_ok=True)
            save_trainable(m, os.path.join(res, texp, f"s{s}", "ckpt", "final.pth"))
            del m

        # ---------------------------------------------------- tok0 runner: (train skipped) -> PR -> sanity
        tk = [os.path.join("scripts", "run_ovis_tok0.py"), "--categories", "Dog", "--model_type", "vit_b",
              "--device", "cpu", "--total_steps", str(args.total_steps)]
        out = run(env, *tk, "--dry_run")
        assert "ovis-dog__nontwt-full__tok0__lr3e-4__tau050a150-N100__steps" in out, out
        out = run(env, *tk)
        assert "done: 6/6 ok" in out, out
        with open(os.path.join(R, "analysis", "R2", "sanity_tok0_ovis-dog", "summary.json")) as fh:
            sm = json.load(fh)
        assert sm["overall"] == "PASS" and sm["seeds"]["0"]["verdict"] == "PASS_EXACT", sm
        assert sm["seeds"]["0"]["control_fraction_differs"] > 0
        assert tcfg["train"]["K"] == 3 and tcfg["benchmark"]["mine_area"] == 150, tcfg
        t0 = pd.read_parquet(os.path.join(res, texp, "s0", "eval", "pr__ovis-dog-test_s0.instances.parquet"))
        a0i = pd.read_parquet(os.path.join(res, "zs__sam1", "s0", "eval", "pr__ovis-dog-test_s0.instances.parquet"))
        assert set(t0["instance_id"]) == set(a0i["instance_id"])
        out = run(env, *tk)                                  # idempotent
        assert "done: 6/6 ok" in out

        # ---------------------------------------------------- table + bootstrap
        out = run(env, os.path.join("scripts", "ovis_tok0_table.py"), "--categories", "Dog",
                  "--total_steps", str(args.total_steps), "--n_boot", "100")
        assert "Pre-registered verdicts" in out and "| Dog | tok0 |" in out, out
        assert "Dog PASS (s0 PASS_EXACT)" in out, out
        print(out[:3000])
        print("SMOKE OVIS PIPELINE: OK")
    finally:
        if args.keep:
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
