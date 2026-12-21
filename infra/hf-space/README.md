---
title: RetinaScope AI Inference API
emoji: 👁️
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 8000
pinned: false
license: mit
---

# RetinaScope AI — Hardened FastAPI + ONNX Runtime Service

Upload `model.onnx` + `manifest.json` into `artifacts/active/` (or pass `RETINASCOPE_MODEL_URL` + `RETINASCOPE_MANIFEST_URL` secrets) to serve real-time calibrated OCT classification with energy/entropy OOD gating and ReportLab PDF exports.
