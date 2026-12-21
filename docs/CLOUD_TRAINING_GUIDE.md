# Cloud & Local Training Guide (Tier 0–3 Models)

This guide covers preparing **leakage-free patient-disjoint splits** and training from your local **RTX 3060 (6 GB VRAM)** up to cloud **A100 (40/80 GB)** GPUs for frontier vision & retinal foundation models.

---

## 1. Datasets (Proper Attribution — Not "RIDB")

1. **Kermany OCT2017** (primary 4-class: `CNV`, `DME`, `DRUSEN`, `NORMAL`, ~84,484 scans)  
   *Citation:* Kermany et al., *Cell* 172(5):1122–1131 (2018), Mendeley Data (`doi:10.17632/rscbjbr9sj`).
2. **OCTDL** (7-class clinical generalization: `AMD`, `DME`, `ERM`, `RAO`, `RVO`, `VID`, `NORMAL`, 2,064 scans / 821 patients)  
   *Citation:* Kulyabin et al., *Scientific Data* 11:365 (2024).
3. **OCTID** (5-class cross-device robustness: `NO`, `MH`, `AMD`, `CSR`, `DR`, ~572 scans)  
   *Citation:* Gholami et al., *Computers & Electrical Engineering* (2020).

---

## 2. Build Zero-Leakage Patient-Disjoint Splits

```bash
python -m ml.data.prepare_splits \
  --data-root data/kermany_oct2017 \
  --format kermany \
  --out-dir artifacts/splits/kermany \
  --seed 42
```

Verify `artifacts/splits/kermany/leakage_audit.json` shows `"leakage_free": true` and `0` across all patient/SHA overlaps.

---

## 3. Train Locally on RTX 3060 (6 GB VRAM, PyTorch CUDA)

> **Windows Note:** TensorFlow ≥ 2.11 is CPU-only on native Windows. PyTorch `2.14.0+cu126` runs natively on your RTX 3060.

```bash
# Tier 0: Fixed MobileNetV3 baseline (no 1000-class softmax bottleneck)
python -m ml.train --config ml/configs/local_mobilenetv3.yaml --manifest artifacts/splits/kermany/manifest.csv

# Tier 1: ConvNeXt-Small (AMP fp16 + gradient checkpointing + accum=4)
python -m ml.train --config ml/configs/local_convnext_small.yaml --manifest artifacts/splits/kermany/manifest.csv
```

---

## 4. Train Heavy Tier 2–3 Backbones on Cloud GPUs (Colab / Kaggle / RunPod / Modal / HF Jobs)

| Config | Model | Params | Minimum GPU |
| :--- | :--- | :--- | :--- |
| `ml/configs/cloud_convnext_large.yaml` | `convnext_large_mlp` (`384²`) | 198M | A10G (24 GB) / A100 |
| `ml/configs/cloud_eva02_large.yaml` | `eva02_large_patch14_448` (`448²`) | 304M | A100 (40/80 GB) |
| `ml/configs/cloud_retfound_oct.yaml` | **RETFound OCT** (ViT-L MAE) | 304M | L4 / A100 (supply weights path) |

```bash
python -m ml.train --config ml/configs/cloud_convnext_large.yaml --manifest artifacts/splits/kermany/manifest.csv
python -m ml.train --config ml/configs/cloud_eva02_large.yaml --manifest artifacts/splits/kermany/manifest.csv
```

---

## 5. Evaluate, Calibrate & Export to Verified ONNX Bundle

```bash
python -m ml.evaluate \
  --checkpoint artifacts/tier1_convnext_small_rtx3060/best.pt \
  --manifest artifacts/splits/kermany/manifest.csv \
  --split test \
  --out artifacts/tier1_convnext_small_rtx3060/eval_test.json

python -m ml.export \
  --checkpoint artifacts/tier1_convnext_small_rtx3060/best.pt \
  --out-dir artifacts/active
```

Once `artifacts/active/model.onnx` and `artifacts/active/manifest.json` exist, restart FastAPI — `/v1/health` automatically reports `"model_loaded": true` with SHA-256 verification and enables live `/v1/analyze` inference!
