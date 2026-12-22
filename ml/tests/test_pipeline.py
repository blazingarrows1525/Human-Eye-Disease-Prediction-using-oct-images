"""End-to-end verification tests for RetinaScope AI ML pipeline (runs on CUDA if present)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml.data.dataset import build_transforms
from ml.data.prepare_splits import assign_patient_splits, deduplicate, extract_patient_id, verify_zero_leakage
from ml.export import export_onnx
from ml.models.explainability import generate_gradcam_heatmap, render_overlay_image
from ml.models.factory import RetinaClassifier, RetinaEnsemble, WeightedFocalLoss
from ml.models.safety import TemperatureScaler, compute_ece, evaluate_ood, fit_ood_detector


def test_kermany_patient_id_extraction_and_zero_leakage() -> None:
    assert extract_patient_id(Path("CNV-12345-7.jpeg"), "kermany") == "kermany_12345"
    assert extract_patient_id(Path("DRUSEN-999-1.png"), "kermany") == "kermany_999"

    rows = []
    for cls in ("CNV", "DME", "DRUSEN", "NORMAL"):
        for pid in range(12):
            for slice_idx in range(2):
                rows.append(
                    {
                        "path": f"fixtures/{cls}-{pid}-{slice_idx}.jpg",
                        "filename": f"{cls}-{pid}-{slice_idx}.jpg",
                        "label": cls,
                        "patient_id": f"{cls}_{pid}",
                        "sha256": f"{cls}_{pid}_{slice_idx}",
                        "dhash": f"{cls}_{pid}_{slice_idx}",
                    }
                )
    df = pd.DataFrame(rows)
    df, _ = deduplicate(df)
    split_df = assign_patient_splits(df, seed=42, n_splits=6)
    audit = verify_zero_leakage(split_df)
    assert audit["leakage_free"] is True
    assert all(v == 0 for v in audit["overlaps"].values())


def test_transforms_exclude_vertical_flip() -> None:
    tf_train = build_transforms(224, is_train=True)
    names = [type(t).__name__ for t in tf_train.transforms]
    assert "RandomVerticalFlip" not in names
    assert "RandomHorizontalFlip" in names


def test_model_cuda_forward_backward_gradcam_and_ensemble() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RetinaClassifier(timm_name="mobilenetv3_large_100", num_classes=4, pretrained=False).to(device)
    x = torch.randn(2, 3, 224, 224, device=device)
    y = torch.tensor([0, 2], dtype=torch.long, device=device)

    logits, feats = model.forward_with_features(x)
    assert logits.shape == (2, 4)
    assert feats.shape[0] == 2

    loss = WeightedFocalLoss(gamma=2.0)(logits, y)
    loss.backward()
    assert torch.isfinite(loss)

    # Grad-CAM++ sanity
    heatmap, cls_idx = generate_gradcam_heatmap(model, x[:1])
    assert heatmap.shape == (224, 224)
    assert 0 <= cls_idx < 4
    assert 0.0 <= float(heatmap.min()) <= float(heatmap.max()) <= 1.0
    overlay = render_overlay_image(Image.new("RGB", (224, 224), color=(120, 120, 120)), heatmap)
    assert overlay.size == (224, 224)

    # Ensemble logit averaging (eval mode disables dropout for exact equality)
    model.eval()
    ens = RetinaEnsemble([model, model], weights=[0.6, 0.4]).to(device).eval()
    with torch.no_grad():
        assert torch.allclose(ens(x), model(x), atol=1e-5)


def test_calibration_and_ood_gating() -> None:
    rng = np.random.default_rng(7)
    val_logits = rng.normal(0.0, 2.0, size=(80, 4)).astype(np.float32)
    val_labels = val_logits.argmax(axis=1)
    scaler = TemperatureScaler()
    temp = scaler.fit(torch.from_numpy(val_logits), torch.from_numpy(val_labels))
    assert 0.1 <= temp <= 10.0

    probs = torch.softmax(torch.from_numpy(val_logits) / temp, dim=-1).numpy()
    ece = compute_ece(probs, val_labels)
    assert 0.0 <= ece <= 1.0

    embs = rng.normal(0.0, 1.0, size=(80, 16)).astype(np.float32)
    ood_state = fit_ood_detector(val_logits, probs, embs, temperature=temp)
    far = evaluate_ood(
        np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[0.25, 0.25, 0.25, 0.25]], dtype=np.float32),
        ood_state,
        embedding=np.full(16, 20.0, dtype=np.float32),
        temperature=temp,
    )
    assert far["is_ood"] is True


def test_onnx_export_and_parity(tmp_path: Path) -> None:
    model = RetinaClassifier(timm_name="mobilenetv3_large_100", num_classes=4, pretrained=False)
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"experiment_name": "smoke", "model": {"timm_name": "mobilenetv3_large_100"}},
            "classes": ["CNV", "DME", "DRUSEN", "NORMAL"],
            "image_size": 224,
            "temperature": 1.0,
            "thresholds": {"CNV": 0.35, "DME": 0.35, "DRUSEN": 0.5, "NORMAL": 0.5},
            "ood_state": {},
            "best_val_macro_f1": 0.0,
        },
        ckpt_path,
    )
    manifest = export_onnx(ckpt_path, tmp_path / "onnx")
    assert (tmp_path / "onnx" / "model.onnx").exists()
    assert float(manifest["parity_max_abs_diff"]) < 1e-3


def test_retinal_roi_preprocessing_parity_and_no_squish() -> None:
    import importlib.util

    from ml.data.preprocessing import preprocess_oct_pil as ml_prep

    api_prep_path = Path("apps/api/app/services/preprocessing.py")
    spec = importlib.util.spec_from_file_location("api_preprocessing", api_prep_path)
    assert spec and spec.loader
    api_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api_mod)

    # Wide 1536x496 synthetic scan with thick pure-black vitreous margins and white border
    arr = np.zeros((496, 1536, 3), dtype=np.uint8)
    arr[0:10, :, :] = 255  # white scanner header
    arr[190:320, 80:1450, :] = 128  # retinal slab
    arr[285:305, 620:720, :] = 220  # drusen dome
    img = Image.fromarray(arr)

    out_ml = np.asarray(ml_prep(img, (256, 512), mode="retinal_roi_letterbox"))
    out_api = np.asarray(api_mod.preprocess_oct_pil(img, (256, 512), mode="retinal_roi_letterbox"))
    assert out_ml.shape == (256, 512, 3)
    assert np.array_equal(out_ml, out_api)
    # Bright retinal band must occupy significantly more height than raw uncropped ratio
    active_rows = np.flatnonzero(out_ml.mean(axis=(1, 2)) > 40)
    assert len(active_rows) > 45
