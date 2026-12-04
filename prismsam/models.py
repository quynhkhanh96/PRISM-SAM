"""
Model construction and checkpoint I/O.

  build_model(exp_cfg, sam_checkpoint)   -> pretrained SAM + adaptation
  save_trainable(model, path)            -> only parameters with requires_grad
  load_finetuned(model, path)            -> new (trainable-only) OR legacy
                                            (full state_dict) checkpoints

Every driver (train, PR eval, CE eval, attention/causal analysis) builds its
model through `build_model` from the experiment's config.json, so analysis
code is variant-agnostic.

Legacy (pre-revision) checkpoints are full `model.state_dict()` dumps. They
load strictly into a model whose adaptation matches how they were trained
(LoRA submodule names are unchanged), which is how Batch 0 re-dumps
per-instance results for existing runs. Pair them with a config produced by
`legacy_adapt_cfg`.
"""

import os

import torch

from . import adapt as _adapt

SAM1_TYPES = ("vit_b", "vit_l", "vit_h")
BACKBONES = ("sam1", "sam2.1")


def build_sam1(model_type="vit_l", checkpoint=None):
    from segment_anything.build_sam import sam_model_registry
    if model_type not in SAM1_TYPES:
        raise ValueError(f"unknown SAM1 model_type {model_type!r}")
    return sam_model_registry[model_type](checkpoint=checkpoint)


def build_sam2(model_type="hiera_l", checkpoint=None, device="cpu"):
    """SAM2.1 from third_party/sam2 (copied verbatim from the Concern-2 code folder).
    Load pattern kept identical to the pre-revision scripts (test_sam2_zeroshot.py,
    eval_sam2_noc.py, train_sam2.py::build_sam2_model): build without checkpoint, then
    load_state_dict(ckpt["model"]). PRISM-SAM2 legacy checkpoints are full state_dicts
    and are loaded afterwards by load_finetuned (strict), as PRISMSAM2Inference did."""
    from sam2.build_sam import build_sam2 as _build
    from .paths import SAM2_MODELS
    if model_type not in SAM2_MODELS:
        raise ValueError(f"unknown SAM2 model_type {model_type!r}; expected one of {list(SAM2_MODELS)}")
    model_cfg = SAM2_MODELS[model_type][0]
    model = _build(model_cfg, None, device=device)
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["model"])
    return model


def build_model(exp_cfg, sam_checkpoint=None, device="cpu"):
    """
    exp_cfg: dict with at least
        backbone: 'sam1' | 'sam2.1'
        model_type: 'vit_l' (sam1) | 'hiera_l' (sam2.1)
        adapt: {...}  (see adapt.py; get_mask_decoder resolves SAM2's sam_mask_decoder)
    """
    backbone = exp_cfg.get("backbone", "sam1")
    if backbone == "sam1":
        model = build_sam1(exp_cfg.get("model_type", "vit_l"), sam_checkpoint)
    elif backbone == "sam2.1":
        model = build_sam2(exp_cfg.get("model_type", "hiera_l"), sam_checkpoint, device=device)
    else:
        raise NotImplementedError(f"backbone {backbone!r}; expected one of {BACKBONES}")
    if exp_cfg.get("adapt") is not None:
        _adapt.apply_adaptation(model, exp_cfg["adapt"])
    return model


def make_predictor(model, backbone="sam1"):
    """Point-prompt predictor with the shared interface used by eval_pr / eval_ce:
    .set_image(HxWx3 RGB uint8) and .predict(point_coords, point_labels, multimask_output=True)
    -> (masks, scores, logits). SAM1: SamPredictor; SAM2.1: SAM2ImagePredictor (as in the
    pre-revision SAM2 scripts)."""
    if backbone == "sam1":
        from segment_anything.predictor import SamPredictor
        return SamPredictor(model)
    if backbone == "sam2.1":
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        return SAM2ImagePredictor(model)
    raise NotImplementedError(f"backbone {backbone!r}")


# ------------------------------------------------------------------ ckpt I/O

def trainable_state_dict(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def save_trainable(model, path, extra=None):
    torch.save({"format": "prismsam-trainable-v1",
                "state_dict": trainable_state_dict(model),
                "extra": extra or {}}, path)


LINK_SUFFIX = ".link"


def resolve_ckpt(path):
    """<run>/sN/ckpt/final.pth, or the pointer file final.pth.link (one line: absolute path of
    the real checkpoint) written by the batch0 scripts where symlinks are not supported
    (exFAT / NTFS external drives)."""
    if os.path.exists(path):
        return path
    if os.path.exists(path + LINK_SUFFIX):
        with open(path + LINK_SUFFIX) as f:
            target = f.read().strip()
        if not os.path.exists(target):
            raise FileNotFoundError(f"{path + LINK_SUFFIX} points to a missing file: {target}")
        return target
    raise FileNotFoundError(path)


def link_ckpt(target, link):
    """Symlink link -> target; if the filesystem refuses symlinks, write link + '.link'."""
    if os.path.lexists(link) or os.path.exists(link + LINK_SUFFIX):
        return
    os.makedirs(os.path.dirname(link), exist_ok=True)
    try:
        os.symlink(target, link)
    except OSError:
        with open(link + LINK_SUFFIX, "w") as f:
            f.write(os.path.abspath(target) + "\n")


def load_finetuned(model, path, map_location="cpu"):
    obj = torch.load(resolve_ckpt(path), map_location=map_location)
    if isinstance(obj, dict) and obj.get("format") == "prismsam-trainable-v1":
        sd = obj["state_dict"]
        expected = {n for n, p in model.named_parameters() if p.requires_grad}
        got = set(sd)
        if got != expected:
            raise RuntimeError(
                "checkpoint/variant mismatch\n"
                f"  missing   : {sorted(expected - got)[:10]}\n"
                f"  unexpected: {sorted(got - expected)[:10]}")
        res = model.load_state_dict(sd, strict=False)
        if res.unexpected_keys:
            raise RuntimeError(f"unexpected keys: {res.unexpected_keys[:10]}")
        return "trainable"
    # legacy: full state_dict -> strict load (fails loudly on variant mismatch)
    model.load_state_dict(obj, strict=True)
    return "legacy"


def legacy_adapt_cfg(finetune_mode="lora", scope="full", proj="qkvo", rank=8, alpha=8):
    # also PRISM-SAM2 (lora_compat.inject_lora = same sites on sam_mask_decoder, tokens trainable)
    """Adapt-config equivalent of a pre-revision run (mask tokens were always trainable)."""
    if finetune_mode == "full_decoder":
        return {"site": "dec", "param": "full", "tok": True}
    return {"site": "twt", "param": "lora", "tok": True,
            "lora": {"rank": rank, "alpha": alpha, "dropout": 0.05,
                     "scope": scope, "proj": proj}}