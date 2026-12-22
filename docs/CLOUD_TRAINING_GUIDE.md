# Training guide

From downloading the scans to updating the website's numbers. Run every command from the root of the repository, after
installing [PyTorch for your GPU](https://pytorch.org/get-started/locally/) and then the rest with `pip install -e ".[ml]"`.

## More data before more parameters

The current model has 49 million parameters. The one before it was the same size, and called 47 test scans of sick eyes normal.
This one did that 12 times. The difference came from three changes to the data:

- a second brand of scanner, with only 685 scans
- scans of diseases outside the four classes, which teach "not normal, unsure which"
- scans altered the way real uploads are: squashed, cropped, compressed, screenshotted

One more round on the same data changed nothing. So if you can add only one thing, add scans from another scanner. The larger
models below come second.

## 1. Get the scans

| Collection | Scanner | Used for | License |
| :-- | :-- | :-- | :-- |
| [Kermany et al.](https://data.mendeley.com/datasets/rscbjbr9sj/3) | Heidelberg Spectralis | Training and testing | CC BY 4.0 |
| [OCTDL](https://data.mendeley.com/datasets/sncdhf53xc/4) | Optovue Avanti | Training and testing | CC BY 4.0 |
| [OCTID](https://borealisdata.ca/dataverse/OCTID) | Zeiss Cirrus | Testing only | Check with the authors |

`python -m ml.data.fetch_kermany_hf --split all` downloads the Kermany scans from a mirror on Hugging Face.

## 2. Split them by patient

No person may appear in both training and testing. The first command also removes duplicate scans and writes a
`leakage_audit.json` that has to say `"leakage_free": true`.

```bash
python -m ml.data.prepare_splits --data-root data/kermany_balanced_30k --out-dir artifacts/splits/kermany_41k

python -m ml.data.merge_octdl --base artifacts/splits/kermany_41k/manifest.csv \
  --scans data/external/octdl_full/images --labels data/external/octdl_full/OCTDL_labels.csv \
  --named data/external/octdl_names --out artifacts/splits/kermany_octdl/manifest.csv

python -m ml.data.label_octid --originals data/external/octid --processed data/external/octid_labeled/images \
  --out artifacts/splits/octid/manifest.csv
```

## 3. Train

**On a laptop GPU with 6 GB.** Train the base model, then continue from it on both scanners. The second round took about an hour
on an RTX 3060. The released model had one extra epoch in between, on the Kermany scans alone.

```bash
python -m ml.train --config ml/configs/local_convnext_small_30k.yaml --manifest artifacts/splits/kermany_41k/manifest.csv

python -m ml.train --config ml/configs/local_convnext_small_v31.yaml --manifest artifacts/splits/kermany_octdl/manifest.csv \
  --resume artifacts/tier1_convnext_small_roi_256x512_v21/best.pt
```

**On a cloud GPU.** These use the same data and recipe. The tests check that each one builds and accepts its images, but nobody
has trained them yet, so the memory figures are estimates.

| Config | Model | Parameters | Image | GPU memory |
| :-- | :-- | --: | --: | --: |
| `cloud_convnext_large.yaml` | ConvNeXt Large | 199M | 768 × 384 | 24 GB |
| `cloud_retfound_oct.yaml` | RETFound, pretrained on OCT scans | 304M | 448 × 224 | 24 GB |
| `cloud_eva02_large.yaml` | EVA-02 Large | 304M | 672 × 336 | 40 GB |

```bash
python -m ml.train --config ml/configs/cloud_convnext_large.yaml --manifest artifacts/splits/kermany_octdl/manifest.csv
```

RETFound's weights are free, but you have to request access on Hugging Face and put the file's path in the config. Start with
ConvNeXt Large: it's the only one of the three that can draw the website's heat map. A larger model also answers more slowly on
the API's CPU, and its file has to fit on the host.

## 4. Compare it with the current model

Choose between models on the validation split (`python -m ml.evaluate --split val`). Only then score the winner on the test
scans, once:

```bash
python -m ml.report_card --checkpoint artifacts/<new>/best.pt --previous artifacts/<old>/best.pt \
  --manifest artifacts/splits/kermany_octdl/manifest.csv --manifest artifacts/splits/octid/manifest.csv \
  --out apps/web/src/data/results.json --out apps/api/app/data/results.json
```

This writes every number on the Eye test page and in `GET /v1/benchmarks`.

## 5. Export it and update the website

```bash
python -m ml.export --checkpoint artifacts/<new>/best.pt --out-dir artifacts/active --tta-hflip --include-cam

python -m ml.scan_wall --checkpoint artifacts/<new>/best.pt --manifest artifacts/splits/kermany_octdl/manifest.csv
python -m ml.site_scans --bundle artifacts/active --manifest artifacts/splits/kermany_octdl/manifest.csv
```

The export compares the ONNX copy with the original and stops if their answers differ. Leave out `--include-cam` for the two
transformers.

To put the model online, attach `model.onnx` and `manifest.json` to a GitHub release and point the API's
`RETINASCOPE_MODEL_URL` and `RETINASCOPE_MANIFEST_URL` at them.
