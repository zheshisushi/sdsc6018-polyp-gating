# Spatial Gating for Polyp Segmentation
SDSC6018 — Group 1: **Yuchen JI, Xin TONG, Ruofei ZHAO, Yixuan JIANG**.

Controlled spatial-gate experiments in an **adapted UACANet**, not an official reproduction or clinical system. Main comparisons use 60 epochs and seeds 6018/6019/6020. C2 improves mean Dice over A on four primary datasets, with small and non-universal gains. See `results/five_model_results.md` and `VALIDATION.md`.

## Start here
There are three independent entry levels:
1. **Inspect/reproduce the result tables and plots:** only NumPy and Pillow are needed; no images, weights or GPU.
2. **Train the models:** obtain the training data and verified backbone; use a CUDA PyTorch environment.
3. **Reproduce saved-checkpoint testing / case figures:** obtain the reference test data and our trained weights; use BF16-capable CUDA.

The repository includes all five model variants, training/evaluation, preserved splits, content verification, result aggregation, ETIS analysis, curve/distribution plots and selected-case/stage prediction. Historical analysis sources are included for traceability. It does not include datasets or large checkpoint binaries. This is a selected research submission, not every temporary script or presentation from the working folder.

## Code map
| File/folder | Purpose |
|---|---|
| `baseline_lib/model.py` | Five variants, spatial gates, four-output loss |
| `baseline_lib/backbones/`, `baseline_lib/modules/` | Res2Net, context encoders, decoder and UACA |
| `train_abc.py` | Full training, frozen backbone/BN, validation checkpoint selection |
| `prepare_manifests.py`, `splits/` | Original 1160/290 filename split; ordered tests and content fingerprints |
| `evaluate.py` | Native Dice/IoU/MAE and 352-square BF1; verifies input content |
| `run_all_evaluations.py`, `check_predictions.py` | Evaluate all 15 fixed checkpoints and compare each image to saved scores |
| `workflow.py summarize` | Rebuild all-model tables, ETIS low-score ranking, misses and size analysis |
| `workflow.py audit` | Check exact image/mask versions and decoded RGB overlap |
| `workflow.py plot` | Budget curves and target-size distribution from recorded evidence |
| `audit_sources.py` | RGB source comparison against downloaded Kvasir and ClinicDB references |
| `predict.py` | A/B2/C2 cases and a5/a4/a3/a2 outputs, fixed seed 6018 |
| `fetch_backbone.py` | Download author-hosted backbone and verify full SHA256 |
| `verify_weights.py`, `trained_weights_manifest.json` | Check the 15 trained checkpoints by full SHA256 |
| `evidence/`, `results/` | Recorded per-image evidence, original histories and regenerated summaries |
| `historical_sources/` | Earlier analysis sources as .py.txt, local roots anonymized; not runnable entrypoints |

## Environment
Recorded installed packages: torch **2.11.0+cu128**, NumPy **2.4.6**, Pillow **13.0.0** (see `environment_recorded.json`; current environment metadata, not proof that versions never changed historically). Original GPU: NVIDIA RTX 5060 Laptop.

Use a Python version supported by PyTorch 2.11, install the matching CUDA PyTorch build from https://pytorch.org/get-started/locally/, then:
```text
pip install -r requirements.txt
```
For CPU-only saved-evidence analysis:
```text
pip install numpy "Pillow>=10.1"
python workflow.py summarize --output outputs/summary
python workflow.py plot --output outputs/plots
```
Output directories must be new; runs never silently overwrite an existing output. `summarize` operates on stored experimental predictions, not freshly inferred predictions.

## Data download and exact-version checks
The following links are explicitly listed in the PraNet upstream README (checked 2026-11-24):
- [Training archive: 900 Kvasir + 550 ClinicDB](https://drive.google.com/file/d/1YiGHLw4iTvKdvbT6MgwO9zcCv8zJ_Bnb/view?usp=sharing)
- [Five-set test archive](https://drive.google.com/file/d/1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao/view?usp=sharing)
- [Upstream download instructions](https://github.com/DengPingFan/PraNet)

The direct links are upstream references, not a claim that their current remote archive contents were fully re-downloaded and verified during packaging. Use the following mandatory content check. A teacher handoff prepared locally contains the exact inherited training pool and the exact reference test archive; do not publish medical datasets without checking their redistribution terms.

Extract archives so this layout exists (avoid accidental doubled TrainDataset/TestDataset folders):
```text
data/
  TrainDataset/
    images/
    masks/
  TestDataset/
    Kvasir/images/          Kvasir/masks/
    CVC-ClinicDB/images/    CVC-ClinicDB/masks/
    CVC-ColonDB/images/     CVC-ColonDB/masks/
    ETIS-LaribPolypDB/images/  ETIS-LaribPolypDB/masks/
    CVC-300/images/         CVC-300/masks/
```
```text
python workflow.py audit --train-root data/TrainDataset --test-root data/TestDataset --output outputs/data_check
python prepare_manifests.py --train-root data/TrainDataset
```
`audit` compares decoded RGB and binary-mask content for all 2248 pool/test records against the actual experiment. Compression differences alone do not fail. Stop on a mismatch; do not silently switch annotations. The four ClinicDB IDs 14/21/106/119 use the **reference** masks. The exact split is fixed, not newly randomized.

Data sources: [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/); [UACANet](https://github.com/plemeri/UACANet) / [PraNet](https://github.com/DengPingFan/PraNet) distribution references; [PolyDataset](https://github.com/Wangxlhaha/PolyDataset) third-party ClinicDB RGB audit reference. The original source audit matched all 900 Kvasir and 550 ClinicDB RGB images, without establishing patient independence or mask provenance.
Optional source audit, using separately downloaded original Kvasir archive and the mirror's ClinicDB image directory:
```text
python audit_sources.py --train-root data/TrainDataset --kvasir-zip references/kvasir-seg.zip --clinic-images references/ClinicDB/images --output outputs/source_audit
```
Missing source images are reported as missing, never counted as matches. Earlier near-similarity screening code/evidence is retained as historical material; exact-content verification does not replace that review.

## Verified pretrained backbone
The author's Res2Net source lists this [direct backbone download](https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/res2net50_v1b_26w_4s-3cf99910.pth). We downloaded it and confirmed **byte-for-byte SHA256 equality with the inherited experiment checkpoint**. See `backbone_source_verified.json` and [author source](https://github.com/Res2Net/Res2Net-PretrainedModels/blob/master/res2net_v1b.py).
```text
python fetch_backbone.py
```
Expected destination: `weights/res2net50_v1b_26w_4s-3cf99910.pth`.
SHA256: `3cf99910a0f1a4c9c43e707958179bf928b9cc81ed9297dc960fe07d1c46139c`.
This verifies correspondence to the author's distribution; it is not an independent recreation/audit of the original pretraining procedure.

## Train
```text
python train_abc.py --variant A --seed 6018 --epochs 60
python train_abc.py --variant B --seed 6018 --epochs 60
python train_abc.py --variant C --seed 6018 --epochs 60
python train_abc.py --variant B2 --seed 6018 --epochs 60
python train_abc.py --variant C2 --seed 6018 --epochs 60
```
Repeat for seeds 6019 and 6020. The backbone path can be overridden with `--backbone`. Each run writes a timestamped folder under runs/, preserving config, code snapshot, history and best_model.pth. The 30-epoch A/B/C runs are a separate budget analysis; never merge their test records into the main 60-epoch table. `--smoke --epochs 1` is only an engineering test.

## Trained checkpoints and evaluation
The 15 trained weights have been prepared in a separate **local teacher handoff**, named `A_seed6018.pth` through `C2_seed6020.pth`, with original validation-selected best epochs and hashes in `trained_weights_manifest.json`. **Their online download URLs have not been published yet** (`download_url: null`). The local archive is `trained_weights_15runs.zip` (~1.51 GiB). The repository by itself cannot supply these binaries. Before course submission, publish an allowed teacher-accessible download (e.g. Release assets or institutional storage), update the manifest and this paragraph, and test access while logged out or using the staff account.

After obtaining and extracting the checkpoint archive:
```text
python verify_weights.py --weights-root trained_weights
python evaluate.py --variant C2 --checkpoint trained_weights/C2_seed6018.pth --test-root data/TestDataset --output outputs/C2_seed6018
python check_predictions.py --actual outputs/C2_seed6018/per_image.json --reference evidence/test_scores/C2_seed6018.json
python run_all_evaluations.py --test-root data/TestDataset --weights-root trained_weights --output outputs/all15
python predict.py --test-root data/TestDataset --weights-root trained_weights --output outputs/cases_and_stages
```
The all15 entrypoint stops on evaluation failure or a metric difference over 1e-5. Preserve any discrepancy for investigation; do not change checkpoints or silently loosen tolerances. GPU/library differences and BF16 may affect thresholded predictions. The case selection is fixed and purposeful, not random or representative; stage improvement need not be monotonic.

## Protocol and limitations
A: no gate; B/C: magnitude/Sobel gates after contexts 2,3,4; B2/C2: context2 only. Extra trainable parameters: 0/30/30/10/10. Mean-normalized descriptor, 3x3 projection, 2*sigmoid, zero initialization gives weight 1.

60 complete epochs; batch 2; 352-square inputs; AdamW lr/weight decay 1e-4; paired horizontal/vertical flips; four-output mean BCE + soft IoU; frozen backbone weights and BN statistics. Validation Dice selects checkpoints. Native-size Dice/IoU and probability MAE; boundary F1 at 352-square with 2-pixel Chebyshev tolerance. ± is sample SD over three initialization seeds on one split, not cross-validation or a confidence interval.

All 60 CVC-300 records overlap ColonDB (58 unique RGB contents due to duplicate content); CVC-300 is diagnostic only. There is no exact development/test RGB overlap, but near-similar frames and missing patient IDs limit independence. Test inspection informed exploratory follow-ups. No claim of statistical significance, official paper parity, guaranteed generalization or clinical readiness.

## Validation and attribution
Saved-evidence summaries, data fingerprints, exact splits and checkpoint hashes have been checked; see `validation_v2.json`. **Fresh inference is still unverified during this packaging pass:** Windows application control blocks the existing PyTorch DLL (WinError 4551). We have not bypassed the policy or rerun training. On a working environment, the commands above provide explicit regression checks.

Adapted from the supplied UACANet implementation. Preserve the supplied LICENSE and source headers; original project: https://github.com/plemeri/UACANet. The original architecture is not our invention. Our work covers controlled gate modifications, evaluation and analyses. Dataset and checkpoint distribution terms remain separate from the code license.
