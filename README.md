# RetinaScope AI — Large-Scale Retinal OCT Platform

> Rebuilt from the ground up following a full forensic audit of the original prototype (archived under `legacy/`). Combines a **leakage-free PyTorch + `timm` + RETFound-ready ML pipeline**, a **hardened FastAPI + ONNX Runtime inference backend**, and a **flagship interactive 3D Next.js + React Three Fiber web platform**.

## Important Research & Medical Disclaimer

RetinaScope AI is an **educational and research platform**. Outputs are **not a medical diagnosis**, are not FDA-cleared or CE-marked as Software as a Medical Device (SaMD), and must never replace clinical evaluation by a qualified ophthalmologist or retina specialist.

## Repository Architecture

- `apps/web/` — Next.js App Router + TypeScript + Tailwind CSS + **React Three Fiber / Three.js** + custom **GLSL shaders** + **GSAP ScrollTrigger / Lenis**:
  - `/` — Interactive 3D anatomical eye cutaway, volumetric OCT laser sweep, scroll-driven exploded 10-layer retina, live attention scrubber, editorial photography.
  - `/studio` — Upload & security validation workbench, interactive **3D WebGL retinal topography mesh** driven by live image luminance, calibrated confidence panel, Grad-CAM++ viewer, downloadable PDF/JSON research report.
  - `/atlas` — Interactive 3D retinal disease atlas covering Kermany (`NORMAL`, `CNV`, `DME`, `DRUSEN`) + OCTID/OCTDL expansion (`MH`, `CSR`, `ERM`, `RVO`).
  - `/benchmarks` — Forensically extracted legacy baseline curves/confusion matrix (`legacy/Training_model.ipynb`) + Tier 0–3 hardware & training matrix.
  - `/research` — System architecture, dataset provenance corrections (`Kermany 2018`, `OCTDL 2024`, `OCTID 2020`), leakage prevention, and OpenAPI docs link.
- `apps/api/` — Hardened **FastAPI** backend with in-memory magic-byte decoding, decompression-bomb guard, EXIF stripping, sliding-window rate limiting, security headers, Prometheus `/metrics`, ONNX SHA-256 verification, calibrated OOD checks, and **ReportLab PDF generation**.
- `ml/` — Modular **PyTorch + `timm`** training, evaluation, temperature scaling, Mahalanobis/energy OOD gating, Grad-CAM++ saliency, ensemble averaging, and verified ONNX export (see [docs/CLOUD_TRAINING_GUIDE.md](docs/CLOUD_TRAINING_GUIDE.md)).
- `packages/clinical-content/` — Versioned, source-cited clinical guidance JSON, exact legacy audit baseline JSON, and Tier 0–3 model catalog JSON.
- `infra/` — Multi-stage Dockerfiles and Docker Compose stack.
- `legacy/` — Original Keras 2.15 / Streamlit prototype archived for transparent comparison.

## Quick Start (Local)

### 1. API Backend
```bash
uvicorn app.main:app --app-dir apps/api --reload --port 8000
```
API docs: `http://127.0.0.1:8000/docs`

### 2. 3D Web Frontend
```bash
cd apps/web
pnpm install
pnpm dev
```
App: `http://localhost:3000`

### 3. Tests & Quality Checks
```bash
ruff check ml apps/api
pytest -v
```

## License

MIT License — see [LICENSE](LICENSE).
