---
title: RetinaScope AI Inference API
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
license: mit
---

# RetinaScope AI API

Reads a retinal OCT scan and answers with four scores, a "not sure" flag and a heat map. For research and teaching only.

Set `RETINASCOPE_MODEL_URL` and `RETINASCOPE_MANIFEST_URL` to the two files of a
[model release](https://github.com/blazingarrows1525/Human-Eye-Disease-Prediction-using-oct-images/releases), or put
`model.onnx` and `manifest.json` in `artifacts/active`. The API's reference is at `/docs`.
