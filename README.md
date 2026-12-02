# prism-sam (TMLR revision codebase)

```
third_party/segment_anything/   modified SAM1 (4 masks, attention cache) — single copy
prismsam/
  lora.py        LoRALinear (legacy-compatible names .base/.A/.B), LoRAFusedQKV (ViT qkv)
  adapt.py       apply_adaptation(model, cfg): tok | twt | nontwt | dec | enc  x  lora | full
  variants.py    canonical R1/R5 configs, expected #params, experiment-name fragment
  models.py      build_model(cfg), save_trainable / load_finetuned (new + legacy ckpts)
  losses.py      SAMMultimaskLoss (unchanged)
tests/
  test_variants.py   pre-flight: counts, identity-at-init, gradient flow, ckpt I/O
```

Run before any training:

```
cp local_paths.example.yaml local_paths.yaml
pip install pyyaml pandas pyarrow
python tests/test_variants.py --device cuda                         # full, ViT-L
python tests/test_variants.py --model_type vit_b --skip counts      # CPU, small RAM
```

## R1/R5 variants (SAM1 ViT-L, mask tokens included)

| name | trainable | config |
|---|---|---|
| tok | 1,024 | mask tokens |
| twt-lora (PRISM-SAM) | 95,232 | TWT q/k/v/o, scope=full, r8a8 |
| twt-full | 3,292,288 | all TWT |
| nontwt-full | 634,208 | hypernet MLPs + output upscaling (IoU head, iou_token frozen) |
| nontwt-lora | 95,488 | LoRA on hypernet Linear layers, r18a18; upscaling frozen |
| enc-lora | 99,328 | ViT last 2 blocks, independent q/k/v/o adapters, r6a6 |
| dec-full (existing) | 4,058,340 | whole decoder; 132,612 (IoU head) never receive gradient |

Training code must give the optimizer `adapt.trainable_parameters(model)`
(all trainable tensors), not `mask_decoder.parameters()`.

## R2 — attention enrichment across adaptation sites

```
python scripts/run_r2.py --dry_run
python scripts/run_r2.py --gpus 0,1,2 --sanity     # tok0 identity check + attention readouts
python scripts/r2_table.py                         # -> <results_root>/analysis/R2/r2_table.md
```

- `prismsam/attention.py`: Section 1 = verbatim A_enrich_remote code from the
  pre-revision `attention_alignment_analysis.py`; Section 2 = raw per-head
  attention mass on remote / clicked regions for every token->image layer.
- `scripts/eval_attn.py`: per (instance, prompt) attention file, paired with
  the PR files on `instance_id` / `prompt_id`.
- `scripts/r2_sanity_tok0.py`: tok0 must reproduce SAM1's TWT bit for bit.
- `prismsam/r2.py`: experiment list + old S4.2 numbers (regression check).
- `prismsam/bootstrap.py`: paired hierarchical bootstrap (seeds, then instances).
## Review 2, C1 — data-composition controls (instance type)

Labels always full instance masks; only the type of training instance changes.
Same scan as R3/R9 (`scripts/mine_och.py`), same recipe, N=100, seeds 0–4.

| set | bench tag | eligibility | SAM1 (τ 0.35, area 0) |
|---|---|---|---|
| (a′) | `tau035-single` | failure mode A (one comp ≥150 px) | correct |
| (b2) | `tau035-easy` | failure mode C | correct |
| main | `tau035` | failure mode C | fails (existing) |

```
python tests/test_mining.py                  # naming + selection rules (CPU)
python tests/smoke_c1_pipeline.py            # whole pipeline on synthetic data (CPU)
python scripts/build_fewshot_c1.py --dry_run # checks + analysis/C1/c1_composition.md
python scripts/build_fewshot_c1.py
python scripts/run_c1.py --gpus 0,1,2 && python scripts/c1_table.py && python scripts/c1_stats.py
```

## tok0 on OVIS — does "readout alone suffices" hold beyond OCHuman? (Dec 2026)

OVIS data = `data: ovis-{category}` (`ovis-dog`, `ovis-horse`, `ovis-cat`, `ovis-turtle`,
`ovis-vehical`); dataset code in `prismsam/datasets/ovis.py` (Section 3) behind the dispatch in
`prismsam/datasets/__init__.py`. `local_paths.yaml` needs three more keys:

```
ovis_root: /data/khanhdtq/ovis_data                  # annotations_*.json, train/, valid/, test/
legacy_ovis_code_dir: /path/to/EDA-OVIS              # few-shot json, ovis_eval_sets_test/, ovis_aggregated_results.json
legacy_ovis_results_dir: /data/khanhdtq/PRISM-SAM    # OVIS_fss-v1.0_... (PRISM-SAM ckpts) + OVIS_{cat}_.../sam1 logs
```

```
python tests/smoke_ovis_pipeline.py                  # CPU, synthetic data, ~25 min
python scripts/batch0_ovis.py --dry_run
python scripts/batch0_ovis.py --gpus 0,1,2           # benchmarks + SAM1 / PRISM-SAM per-instance dumps, regression
python scripts/run_ovis_tok0.py --dry_run
python scripts/run_ovis_tok0.py --gpus 0,1,2         # 25 trainings + PR, then tok0 sanity (seed 0, 5 categories)
python scripts/ovis_tok0_table.py                    # -> analysis/tok0_ovis/tok0_ovis.md
```

Recipe: OCHuman tok0 recipe, not re-tuned (lr from `analysis/R1/lr_sweep_s10.json`, 5000 steps,
K=3), PRISM-SAM's OVIS training sets (τ 0.5, 150 px) and test files. Reading rule fixed before
the runs: `scripts/ovis_tok0_table.py` docstring.
