"""
SAM2 port check (CPU is enough, ~1 min; random weights, no checkpoint needed).

    python tests/test_sam2_port.py [--old "<Concern 2 code folder>"]

1. third_party/sam2 builds SAM2.1-L; PRISM-SAM2's LoRA (legacy_adapt_cfg('lora')) opens
   exactly 95,232 parameters (train_sam2.py logged 'Trainable: 95,232 / Total: 224,540,850').
2. With --old: the pre-revision lora_compat.inject_lora gives the same state_dict keys; its
   full state_dict (= train_sam2.py final.pth format) loads strictly through load_finetuned;
   SAM2ImagePredictor on the old model and make_predictor on the new one give identical masks.
3. Zero-shot checkpoint pattern {"model": state_dict} loads.
"""
import argparse, importlib.util, sys, types, os, time
import numpy as np, torch

ap = argparse.ArgumentParser(); ap.add_argument("--old", default=None, help="Concern-2 code folder (lora.py, lora_compat.py); optional"); a = ap.parse_args()
NEW = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OLD = a.old
sys.path.insert(0, NEW)
import prismsam  # puts third_party on sys.path
from prismsam.models import build_sam2, build_model, load_finetuned, make_predictor, legacy_adapt_cfg

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m

torch.manual_seed(0)
t = time.time()
base = build_sam2("hiera_l", None, device="cpu")
print(f"built SAM2.1-L (random init) in {time.time()-t:.0f}s, params {sum(p.numel() for p in base.parameters()):,}")
sd0 = {k: v.clone() for k, v in base.state_dict().items()}

cfg = {"backbone": "sam2.1", "model_type": "hiera_l", "adapt": legacy_adapt_cfg("lora", "full", "qkvo", 8, 8)}
if OLD is None:
    new = build_model(cfg, sam_checkpoint=None)
    n_new = sum(p.numel() for p in new.parameters() if p.requires_grad)
    print("trainable params new:", f"{n_new:,}", "(expected 95,232)")
    assert n_new == 95232
    print("PASSED (without --old: LoRA key / prediction comparison skipped)")
    sys.exit(0)

# ---- OLD: lora.py + lora_compat.inject_lora (Concern 2), on a model with the same base weights
load("lora", os.path.join(OLD, "lora.py"))
lc = load("lora_compat", os.path.join(OLD, "lora_compat.py"))
old = build_sam2("hiera_l", None, device="cpu"); old.load_state_dict(sd0)
cfgs = types.SimpleNamespace(scope="full", proj="qkvo")
old = lc.inject_lora(sam=old, cfgs=cfgs, rank=8, alpha=8, lora_hyper_mlp=False)
n_old = sum(p.numel() for p in old.parameters() if p.requires_grad)
# make LoRA B non-zero so the adapters matter in the forward check
for n, p in old.named_parameters():
    if n.endswith(".B.weight"):
        p.data.normal_(0, 0.02)
import tempfile
TMP = tempfile.mkdtemp(prefix="sam2port_")
fake_ckpt = os.path.join(TMP, "fake_prism_sam2_final.pth")
torch.save(old.state_dict(), fake_ckpt)          # = train_sam2.py: torch.save(model.model.state_dict())

# ---- NEW: build_model(backbone sam2.1, legacy adapt) + load_finetuned (strict)
new = build_model(cfg, sam_checkpoint=None)
n_new = sum(p.numel() for p in new.parameters() if p.requires_grad)
print("trainable params  old:", f"{n_old:,}", " new:", f"{n_new:,}", " (expected 95,232)")
assert n_old == n_new == 95232
k_old, k_new = set(old.state_dict()), set(new.state_dict())
assert k_old == k_new, (sorted(k_old - k_new)[:5], sorted(k_new - k_old)[:5])
print("state_dict keys identical:", len(k_new))
print("load_finetuned ->", load_finetuned(new, fake_ckpt))

# ---- predictions: old PRISMSAM2Inference path vs new make_predictor, same image + point
old.eval(); new.eval()
from sam2.sam2_image_predictor import SAM2ImagePredictor
rng = np.random.default_rng(0)
img = (rng.random((256, 320, 3)) * 255).astype(np.uint8)
po = SAM2ImagePredictor(old); po.set_image(img)
pn = make_predictor(new, "sam2.1"); pn.set_image(img)
with torch.no_grad():
    mo, so, _ = po.predict(point_coords=np.array([[100, 120]]), point_labels=np.array([1]))
    mn, sn, _ = pn.predict(point_coords=np.array([[100, 120]]), point_labels=np.array([1]))
print("masks shape", mn.shape, " identical:", np.array_equal(mo, mn), " scores max|diff|", float(np.abs(so - sn).max()))
assert np.array_equal(mo, mn)
# zero-shot path: load base ckpt pattern {"model": sd}
torch.save({"model": sd0}, os.path.join(TMP, "fake_base.pt"))
zs = build_model({"backbone": "sam2.1", "model_type": "hiera_l", "adapt": None},
                 sam_checkpoint=os.path.join(TMP, "fake_base.pt"))
assert all(torch.equal(zs.state_dict()[k], sd0[k]) for k in sd0)
print("zero-shot checkpoint load OK")
print("ALL CHECKS PASSED")
