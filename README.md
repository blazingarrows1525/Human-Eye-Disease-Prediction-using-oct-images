# RetinaScope AI

RetinaScope AI reads OCT scans of the retina. It looks for wet macular degeneration, diabetic swelling and drusen, says how
sure it is, shows where it looked, and answers "not sure" when it isn't. Its website can also test your own eyesight.

**[Open the website](https://retinascope-ai.vercel.app)** · [How it works](#what-happens-to-a-scan) · [Results](#how-well-it-works) ·
[Eye test](#test-your-own-eyes) · [System](#how-the-system-fits-together) · [Run it](#run-it-on-your-computer) · [Train it](#how-the-model-is-made)

![The home page: a green and gold iris lit from the upper left, standing in front of the name RetinaScope in large letters](docs/images/home.jpg)

> [!WARNING]
> This is a research and teaching project, not a medical device. It has never been tested in a clinic, and no regulator has
> approved it. Never use it in place of an eye exam.

## What happens to a scan

![A screenshot of a scan goes through six steps: open it, find the retina, resize it, read it twice, score four answers, and check whether the answer can be trusted. It ends in "Drusen, 99% sure" or "Not sure".](docs/images/scan-journey.png)

These are the real pictures and scores the code produced for this scan. The website's
[How it works](https://retinascope-ai.vercel.app/research) page follows the same scan through the model in 3D, with the maps the
network really made of it:

[![Four stacks of pictures, from 96 detailed maps of the scan to 768 tiny ones that only show which areas matter](docs/images/how-it-works.jpg)](https://retinascope-ai.vercel.app/research)

The four answers are:

| Answer | What it is |
| :-- | :-- |
| **Wet AMD** (`CNV`) | Leaking blood vessels under the retina. Needs care quickly. |
| **Diabetic swelling** (`DME`) | Fluid in the retina, caused by diabetes. |
| **Drusen** (`DRUSEN`) | Small deposits under the retina, an early sign of macular degeneration. |
| **Normal** (`NORMAL`) | None of the three. It can still be another disease. |

## How well it works

The model read 5,068 scans it had never seen, none of them from a person it had trained on.

| Scanner | Scans of sick eyes called normal | Healthy ones called sick | Healthy ones "not sure" |
| :-- | --: | --: | --: |
| Heidelberg, most of its training | 7 of 3,160 | 0 of 1,067 | 25 |
| Optovue, a small part of its training | 1 of 404 | 1 of 122 | 27 |
| Zeiss, never seen in training | 4 of 200 | 0 of 115 | 4 |

It knows four answers: wet AMD, diabetic swelling, drusen and normal. For any other disease, the best it can say is "not sure".
It said so for 72 of 87 such scans on the Optovue, but only 44 of 111 on the Zeiss. Most of the rest got a wrong name.

The website's Results page has every result, including the scans it missed. `GET /v1/benchmarks` returns the same numbers.

## Test your own eyes

[![An optician's case with fifteen round lenses. Each shows one of the tests and how many minutes it takes.](docs/images/eye-test.jpg)](https://retinascope-ai.vercel.app/eye-test)

The [eye test](https://retinascope-ai.vercel.app/eye-test) has fifteen tests. Nine of them end in a power for your left and your
right eye, in diopters like −1.50. The 14-minute power check takes the four that matter most. First the site measures your screen
with a bank card, then how far away you sit with your [blind spot](https://pmc.ncbi.nlm.nih.gov/articles/PMC6976612/).

| What power do I need? | What you do | What it adds |
| :-- | :-- | :-- |
| **Sharpness** | Find the gap in shrinking rings | Each eye on the eye-chart scale, such as 20/20 or 6/6 |
| **Far sight** | The same from 3 meters away. Point with your arm, and the camera reads your answer | Short sight, even a little |
| **Glasses power** | Look from several distances, with a sheet of paper as the ruler | Minus powers |
| **Borrowed lens** | The same through anybody's reading glasses | Plus powers, which hide from every other test |
| **Red and green** | Say on which color the rings look sharper | Fine-tuning |
| **Astigmatism** | Pick the darkest line in a fan, then find thin lines that vanish when blurred | Direction and strength of astigmatism |
| **Close focus** | Find gaps from very close | The extra power you need for reading |
| **Reading** | Read sentences that get smaller | Your reading speed and the smallest print you manage |
| **Pinhole** | Look again through a tiny hole in a card | Whether glasses can fix your blur |

The report puts it all together for each eye, says how sure it is, and writes it the way an optician would: SPH, CYL, AXIS and ADD.

[![The report for both eyes: one large number for each, and below it what every test said, with the range of powers that fit](docs/images/power.jpg)](https://retinascope-ai.vercel.app/eye-test)

The other six look for things no glasses can fix, so they give no power.

| Are my eyes healthy? | What you do | What you learn |
| :-- | :-- | :-- |
| **Contrast** | Find the gap in fading rings | The faintest gray you can tell apart |
| **Color** | Find a tinted ring among gray dots | Weak red, green or blue vision |
| **Center of sight** | Say whether the lines of a grid bend or vanish | Signs of wet AMD or swelling |
| **Side vision** | Click where dots flash | Gaps such as glaucoma leaves |
| **Bent circle** | Find the circle that isn't quite round | Early trouble in the macula |
| **Dry eyes** | Hold off blinking | Whether your tears dry up too soon |

The report sums it up in one line, such as "You probably need glasses" or "Book an eye exam", and says where exams are cheap or free.

**How far to trust it.** Every test was checked on simulated people whose true sight is known. There, 95 in 100 sharpness
results land within one and a half chart lines. For the power, we made up people whose eyes don't quite follow the rules the test
believes in: with six tests combined, about 4 in 5 were within half a diopter, and after the power check alone the usual miss was
0.4 to 0.7 diopters. Real people are harder to measure. A different web test, compared with eye doctors' own results on
[120 patients](https://doi.org/10.1038/s41433-021-01760-2), agreed to within about two lines, and a phone app that estimates
glasses the same way was off by [0.65 diopters](https://doi.org/10.1167/tvst.11.2.40). These tests have not been compared
with a clinic, and we found no study that tried the borrowed lens at home, so let an optician measure you before you order glasses.
No test here can look inside the eye, and a [grid misses about one in three cases](https://pubmed.ncbi.nlm.nih.gov/36795396/)
of wet AMD, so they don't replace an eye exam. The page names the study behind each test.

**What stays private.** All of it. The camera is off until you turn it on, its picture is read in your browser and never sent
anywhere, and results are only kept if you ask, on your own device.

The website's Conditions page has the retina itself, as a 3D block you can turn, pull apart and switch from healthy to each disease:

[![The seven layers of the retina pulled apart and named, with yellow drusen pushing the pigment layer into bumps](docs/images/retina.jpg)](https://retinascope-ai.vercel.app/atlas)

## How the system fits together

![The browser opens pages from the website and sends scans through a firewall to the API, both on Vercel. GitHub holds the code, runs the checks and stores the model, which comes from training on a PC with a GPU.](docs/images/architecture.png)

- **Merging into `main` publishes** the website and the API.
- **The model is not in the repository.** The API downloads it from a release when it starts, and refuses it if its SHA-256
  fingerprint is wrong.
- **Nothing is stored.** There is no database, and a scan is gone once it is answered. The eye test never leaves the browser.

| Address | What it does |
| :-- | :-- |
| `POST /v1/analyze` | Reads a scan: scores, "not sure" flag, the part it read and heat map |
| `POST /v1/inspect` | Checks a picture without running the model |
| `POST /v1/report/pdf` | Makes the PDF report |
| `GET /v1/benchmarks` | Every test result |
| `GET /v1/clinical/conditions` | The text about each condition |
| `GET /v1/health` | Whether the API is up, and which model it uses |

## How the model is made

![Scans from three scanner brands are split by patient into 31,320 to learn from, 4,225 to tune on and 5,068 to test on. The model is trained, tuned, tested, exported to ONNX and published.](docs/images/training.png)

[The training guide](docs/CLOUD_TRAINING_GUIDE.md) goes from downloading the scans to updating the website's numbers. It covers
the current model, which trains on a 6 GB laptop GPU, and three models four to six times larger for a cloud GPU.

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

The reply holds the four scores, a "not sure" flag (`ood.is_ood`), the part of the picture it read (`crop`) and a heat map.
Scans are read in memory and never stored.

## Check your changes

```bash
pip install -e ".[ml,dev]"
ruff check ml apps/api
pytest
cd apps/web && pnpm typecheck && pnpm test && pnpm build
```

## Find your way around

```text
apps/
  web/                    the website
    src/app/              one folder per page
    src/components/       the 3D eye and retina, scan reader, eye test and charts
    src/lib/sight/        how the eye test measures, with its tests
    src/data/             results and scan lists, written by ml/
  api/                    the API
    app/core/security.py  upload checks and rate limit
    app/services/         picture preparation, model, heat map, PDF
ml/                       the model
  data/                   download, split by patient, prepare pictures
  configs/                one file per model that can be trained
  train.py                train
  report_card.py          score it on the test scans
  export.py               turn it into ONNX for the API
packages/clinical-content/  text about each condition, with sources
docs/                     training guide, and these diagrams as draw.io files
infra/                    Docker setup for running the API elsewhere
legacy/                   the first prototype, from 2025
```

## Data and credits

- OCT scans: [Kermany et al.](https://data.mendeley.com/datasets/rscbjbr9sj/3) and
  [OCTDL](https://data.mendeley.com/datasets/sncdhf53xc/4), both CC BY 4.0. [OCTID](https://borealisdata.ca/dataverse/OCTID) is
  used for testing only, and its scans are not republished here.
- The diagrams show a scan from Kermany et al., cropped, mirrored and colored. To edit a diagram, open its `.drawio` file from
  `docs/images` in [draw.io](https://app.diagrams.net) and export it as PNG again.
- The eye test's camera follows eyes and arms with Google's [MediaPipe](https://ai.google.dev/edge/mediapipe) and two of its
  models (Apache License 2.0), served from this website. The 3D scenes use [three.js](https://threejs.org) (MIT).
- Photographs: the website's footer names each photographer and license.

The code is under the [MIT License](LICENSE).
