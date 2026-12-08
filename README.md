# Identifying and Correcting Difficult Frames in Robotic Surgery Video Segmentation

Segmentation of robotic surgery video (EndoVis 2018, 12 classes) with a per-frame reliability check that flags frames
whose segmentation is likely to be wrong, and a selector that decides, frame by frame, whether to apply a correction.

- **Team:** Ch Vaishnavi S S L (BL.EN.U4CSE23267), Athish Kulakudi Suresh (BL.EN.U4CSE23210)
- **Guide:** Dr. Tripty Singh
- **Course:** 23CSE498 Project Phase 2
- **Results website:** https://stereo-gated-results.vercel.app

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Segment | CAFormer-S18 encoder (SurgeNetXL surgical pretraining) with an FPN decoder labels every pixel with one of 12 classes. Trained at 512x640, scored at 1280x1024. | `sitr/models.py`, `tools/train_stage1.py` |
| 2. Check reliability | A small model scores each frame from confidence, temporal and shape cues. Frames below the threshold (0.64) are flagged. | `sitr/reliability.py`, `tools/train_stage2.py` |
| 3. Candidate corrections | Temporal recovery from reliable earlier frames, or a morphological clean-up of thin structures. | `sitr/actions.py`, `tools/make_action_data.py` |
| 4. Select | A learned selector picks a correction for each flagged frame, or keeps the original. | `sitr/selector.py`, `tools/train_selector.py` |
| 5. Evaluate | Official EndoVis 2018 challenge metric, plus mcIoU, boundary F1, clDice, Dice, pixel accuracy and latency. | `sitr/metrics.py`, `tools/final_eval.py` |

## Data

- **EndoVis 2018 Robotic Scene Segmentation:** 15 training sequences (2235 labelled frames) and the 4 official test
  sequences (997 labelled frames). Used for training, every decision and the final test.
- **EndoVis 2017** (CC BY 4.0 copy, Zenodo record 10527017): 900 frames from 9 sequences, used once for a zero-shot
  test (instrument against background), never for training or tuning.

The datasets are not included in this repository; download them from their official sources.

## Main results (official test set, 997 frames)

| Measure | Result |
|---|---|
| Official mIoU, base model | **0.6128** (matches the official challenge script to 1.1e-16) |
| mcIoU / mean Dice / pixel accuracy | 0.4956 / 0.7092 / 0.8346 |
| Baselines, same training recipe | SegFormer-B0 0.4921, U-Net (from scratch) 0.4119 |
| Per test sequence | 0.413 to 0.806 |
| Bad-frame detection (AUROC) | 0.844 against low instrument IoU; 0.771 against the official score |
| Frames flagged / corrected | 30.4% flagged, 25.6% corrected by the selector |
| Cost of selective correction | 153 ms per frame, against 360 ms for correcting every frame (2.4x faster) |
| All six model variants (M1 to M6) | mIoU between 0.6128 and 0.6141 |
| EndoVis 2017, zero-shot | binary instrument IoU 0.850 (0.797 on EndoVis 2018 under the same mapping) |

Every number is read from a file in `results/`; `results/paper/NUMBERS.md` lists each one with its file and key.

## Repository layout

```
sitr/          the library: dataset loading, models, metrics, reliability gate, corrections, stereo, selector
tools/         every script that trained a model or produced a result
tests/         self-contained tests (no dataset or GPU needed)
notebooks/     MyResults_Walkthrough.ipynb: loads the saved results and shows every table and plot
results/       the measured results (JSON, tables, figures) of each experiment
docs/          REFERENCES.md, the works the method builds on
DEMO_LOCAL.md  how to run the live demo on your own computer
```

## Running it

```bash
conda activate sitr                      # Python with PyTorch
pip install -r requirements.txt

# tests (no dataset, no GPU)
python -m tests.test_pipeline

# full training run: segmenter, calibration, reliability gate, release
python -m tools.run_v2 --root <path to EndoVis 2018> --out work_v2
```

Trained weights and caches are written to `work_v2/`, which is not part of the repository because of its size.
