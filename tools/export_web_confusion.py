#!/usr/bin/env python3
"""
Confusion matrices and EndoVis 2017 example pictures for the website's "My results" page.

    python -m tools.export_web_confusion --data <endovis2017 folder> --root18 <EndoVis 2018 root>

Writes web/data/confusion.json and web/public/examples/e17_*.jpg. It removes no other file.

* EndoVis 2018: pixel confusion matrix of the base segmenter (M1, the headline model; stored A0 masks in
  work_v2/actions/test_masks), 12 x 12, over the 997 labelled test frames at 1280x1024: the stored 512x640 mask is
  resized to the label by nearest neighbour, exactly as for the official score. Check: the mean official frame IoU of
  these same masks must equal M1's reported mIoU, or the script stops.
* EndoVis 2017: the released segmenter is run again, unchanged, on the same 900 frames as tools/endovis17_zeroshot.py
  (val1-val8, val10), with the same binary mapping and the same resize. Nothing is trained or tuned. Check: every frame's
  binary IoU must match results/taskP3/endovis17_per_frame.csv to 5 decimals, or the script stops. The reported
  zero-shot numbers are not rewritten.
* Pictures (2017): per sequence the frame whose IoU is closest to that sequence's median, and the best and the worst
  frame of the whole set, picked from the stored per-frame IoU by that fixed rule, not by eye.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sitr.dataset import SequenceInfo, discover_sequences  # noqa: E402
from sitr.metrics import official_frame_iou  # noqa: E402
from sitr.runtime import ReleaseBundle  # noqa: E402
from tools.check_stereo import PALETTE, read_mask  # noqa: E402
from tools.endovis17_zeroshot import PRED_INSTR, SEQS, binary_iou  # noqa: E402

NAMES = ["background-tissue", "instrument-shaft", "instrument-clasper", "instrument-wrist", "kidney-parenchyma", "covered-kidney",
         "thread", "clamps", "suturing-needle", "suction-instrument", "small-intestine", "ultrasound-probe"]
COLOUR = np.zeros((256, 3), np.uint8)
for _rgb, _i in PALETTE.items():
    COLOUR[_i] = _rgb
OUT_IMG = os.path.join(ROOT, "web", "public", "examples")
OUT_JSON = os.path.join(ROOT, "web", "data", "confusion.json")
P, HEAD = 320, 30
FONT = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 17) if os.path.exists(r"C:\Windows\Fonts\arial.ttf") else ImageFont.load_default()
GT_RGB = np.array([255, 200, 0], np.uint8)       # 2017 ground truth has no part classes: one colour for "instrument"
RED = np.array([230, 30, 30], np.uint8)


def overlay(img, fg, rgb):
    out = img.copy()
    out[fg] = (0.45 * img[fg] + 0.55 * rgb[fg] if rgb.ndim == 3 else 0.45 * img[fg] + 0.55 * rgb).astype(np.uint8)
    return out


def confusion_2018(root18, m1_miou):
    acts = os.path.join(ROOT, "work_v2", "actions", "test_masks")
    seqs = sorted(discover_sequences(root18, require_labels=True, apply_repairs=True, splits=("test",)), key=lambda s: s.index)
    cm = np.zeros((12, 12), np.int64)
    ious = []
    for s in seqs:
        for fp, lp in zip(s.frames, s.labels):
            stem = os.path.splitext(os.path.basename(fp))[0]
            m = np.load(os.path.join(acts, f"{s.split}_{s.name}", stem + ".npz"))["A0"]
            gt = read_mask(lp)
            mu = cv2.resize(m, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            v = official_frame_iou(mu, gt, 12)
            if v is not None:
                ious.append(v)
            cm += np.bincount(gt.astype(np.int64).ravel() * 12 + mu.ravel(), minlength=144).reshape(12, 12)
    got = float(np.mean(ious))
    if abs(got - m1_miou) > 1e-9:
        sys.exit(f"STOP: masks give mIoU {got}, results.json says M1 = {m1_miou}")
    print(f"2018: {len(ious)} frames, mIoU {got:.10f} matches M1")
    return cm, len(ious)


def run_2017(data, release, device):
    ref = {}
    with open(os.path.join(ROOT, "results", "taskP3", "endovis17_per_frame.csv"), newline="") as f:
        for r in csv.DictReader(f):
            ref[(r["sequence"], r["frame"])] = float(r["binary_iou"])
    bundle = ReleaseBundle.load(release, device=device)
    cm = np.zeros((2, 2), np.int64)
    rows, masks = [], {}
    for sq in SEQS:
        d = os.path.join(data, sq)
        files = sorted(os.listdir(os.path.join(d, "image")))
        k = int(sq.replace("val", ""))
        seq = SequenceInfo(name=f"seq_{k}", split="test", index=k, frame_dir=os.path.join(d, "image"), label_dir=os.path.join(d, "label"),
                           frames=[os.path.join(d, "image", f) for f in files], labels=[None] * len(files), prepared=True)
        for t, st in enumerate(bundle.stream(seq, batch_size=4, with_gt=False)):
            gt = cv2.imread(os.path.join(d, "label", files[t]), cv2.IMREAD_UNCHANGED) > 0
            full = cv2.resize(st.mask.astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            pi = np.isin(full, PRED_INSTR)
            v = binary_iou(pi, gt)
            want = ref[(sq, files[t])]
            if abs(round(v, 5) - want) > 1e-5:
                sys.exit(f"STOP: {sq}/{files[t]} IoU {v:.5f} differs from the stored {want:.5f}")
            cm += np.bincount(gt.astype(np.int64).ravel() * 2 + pi.ravel().astype(np.int64), minlength=4).reshape(2, 2)
            rows.append((sq, files[t], v))
            masks[(sq, files[t])] = full
        print(f"  {sq}: {len(files)} frames, all match the stored IoU", flush=True)
    return cm, rows, masks


def sheet_2017(data, sq, fn, mask, out):
    img = cv2.cvtColor(cv2.imread(os.path.join(data, sq, "image", fn)), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(os.path.join(data, sq, "label", fn), cv2.IMREAD_UNCHANGED) > 0
    pi = np.isin(mask, PRED_INSTR)
    panels = [("Dataset frame", img),
              ("Ground truth (instrument)", overlay(img, gt, GT_RGB)),
              ("My result (12 classes)", overlay(img, mask != 0, COLOUR[mask])),
              ("Where it differs (red)", overlay(img, pi != gt, RED))]
    sh = Image.new("RGB", (P * len(panels), P + HEAD), "white")
    dr = ImageDraw.Draw(sh)
    for i, (lab, arr) in enumerate(panels):
        sh.paste(Image.fromarray(arr).resize((P - 4, P - 4), Image.LANCZOS), (i * P + 2, HEAD + 2))
        dr.text((i * P + 8, 5), lab, fill=(20, 20, 20), font=FONT)
    sh.save(os.path.join(OUT_IMG, out), "JPEG", quality=86, optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--root18", required=True)
    ap.add_argument("--release", default=os.path.join(ROOT, "work_v2", "release"))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    R = json.load(open(os.path.join(ROOT, "web", "data", "results.json"), encoding="utf-8"))
    m1 = next(m for m in R["models"] if m["id"] == "M1")["mIoU"]
    cm18, n18 = confusion_2018(a.root18, m1)
    cm17, rows, masks = run_2017(a.data, a.release, a.device)

    picks = []
    for sq in SEQS:
        r = [x for x in rows if x[0] == sq]
        med = float(np.median([x[2] for x in r]))
        x = min(r, key=lambda x: abs(x[2] - med))
        picks.append(("median", x, med))
    picks.append(("best", max(rows, key=lambda x: x[2]), None))
    picks.append(("worst", min(rows, key=lambda x: x[2]), None))
    imgs = []
    for kind, (sq, fn, v), med in picks:
        stem = os.path.splitext(fn)[0]
        out = f"e17_{sq}_{stem}_{kind}.jpg"
        sheet_2017(a.data, sq, fn, masks[(sq, fn)], out)
        imgs.append(dict(file=f"/examples/{out}", kind=kind, seq=sq, frame=stem, iou=round(v, 4), median_iou=None if med is None else round(med, 4)))

    out = dict(
        endovis2018=dict(model="M1", n_frames=n18, grid="1280x1024", classes=NAMES, counts=cm18.tolist()),
        endovis2017=dict(model="M1", n_frames=len(rows), n_sequences=len(SEQS), grid="512x512", classes=["background", "instrument"], counts=cm17.tolist()),
        examples2017=imgs,
    )
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), indent=1)
    print(f"wrote {OUT_JSON} and {len(imgs)} pictures")


if __name__ == "__main__":
    main()
