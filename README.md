# RetinaScope AI

RetinaScope AI reads OCT scans of the retina. It looks for wet macular degeneration, diabetic swelling and drusen, says how
sure it is, shows where it looked, and answers "not sure" when it isn't.

**[Open the website](https://retinascope-ai.vercel.app)**

![The home page: a close-up of an iris with the words "Look closer"](docs/images/home.jpg)

> [!WARNING]
> This is a research and teaching project, not a medical device. It has never been tested in a clinic, and no regulator has
> approved it. Never use it in place of an eye exam.

## How well it works

The model read 5,068 scans it had never seen, none of them from a person it had trained on.

| Scanner | Scans of sick eyes called normal | Healthy ones called sick | Healthy ones "not sure" |
| :-- | --: | --: | --: |
| Heidelberg, most of its training | 7 of 3,160 | 0 of 1,067 | 25 |
| Optovue, a small part of its training | 1 of 404 | 1 of 122 | 27 |
| Zeiss, never seen in training | 4 of 200 | 0 of 115 | 4 |

It knows four answers: wet AMD, diabetic swelling, drusen and normal. For any other disease, the best it can say is "not sure".
It said so for 72 of 87 such scans on the Optovue, but only 44 of 111 on the Zeiss. Most of the rest got a wrong name.

The website's Eye test page has every result, including the scans it missed. `GET /v1/benchmarks` returns the same numbers.

## What's in this repository

| Folder | What it is |
| :-- | :-- |
| `apps/web` | The website: Next.js 15, React 19 and Tailwind 4. The eye on the home page and the vision simulation are hand-written WebGL, with no 3D library. |
| `apps/api` | The API: FastAPI and ONNX Runtime on a plain CPU. It reads a scan, draws the heat map and writes the PDF report. |
| `ml` | Training, scoring and export in PyTorch, and the scripts that make the website's scans and numbers. |
| `packages/clinical-content` | The text about each condition, with its sources. |
| `infra`, `railway.json` | Docker setup for running the API anywhere else. |
| `legacy` | The original Keras and Streamlit prototype from 2025. |

## Run it on your computer

**The API** needs Python 3.11 or newer, and the model. Download `model.onnx` and `manifest.json` from the
[latest model release](https://github.com/blazingarrows1525/Human-Eye-Disease-Prediction-using-oct-images/releases/latest)
into `artifacts/active`. Then:

```bash
pip install -r apps/api/requirements.txt uvicorn
uvicorn app.main:app --app-dir apps/api --port 8000
```

**The website**, in a second terminal:

```bash
cd apps/web
pnpm install
pnpm dev
```

Open http://localhost:3000. The API's own reference is at http://localhost:8000/docs.

## Read a scan from your own code

```bash
curl -F "file=@scan.png" http://localhost:8000/v1/analyze
```

The reply holds the four scores, a "not sure" flag (`ood.is_ood`) and a heat map. Scans are read in memory and never stored.

## Check your changes

```bash
pip install -e ".[ml,dev]"
ruff check ml apps/api
pytest
cd apps/web && pnpm typecheck && pnpm build
```

## Train it, or something bigger

[The training guide](docs/CLOUD_TRAINING_GUIDE.md) goes from downloading the scans to updating the website's numbers. It covers
the current model, which trains on a 6 GB laptop GPU, and three models four to six times larger for a cloud GPU.

## Data and credits

- OCT scans: [Kermany et al.](https://data.mendeley.com/datasets/rscbjbr9sj/3) and
  [OCTDL](https://data.mendeley.com/datasets/sncdhf53xc/4), both CC BY 4.0. [OCTID](https://borealisdata.ca/dataverse/OCTID) is
  used for testing only, and its scans are not republished here.
- Photographs: the website's footer names each photographer and license.

The code is under the [MIT License](LICENSE).
