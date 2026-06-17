"""Targeted ball re-detection.

Full-frame ball detection fails on this footage (~4%) because the ball is tiny.
But the source is a ball-tracking follow-cam, so the ball lives near the center
of the frame. Cropping the central strip and upscaling before detection makes
the ball big enough for the COCO detector (~63%). This pass updates the `ball`
field of an existing frames.json (no need to redo player tracking).

Usage:
  python analyzer/balldetect.py VIDEO [--conf 0.1] [--upscale 2.0] [--device auto]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COCO_BALL = 32


def pick_device(req):
    if req != "auto":
        return req
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--upscale", type=float, default=2.0)
    ap.add_argument("--cropw", type=float, default=0.6, help="central crop width frac")
    ap.add_argument("--croph", type=float, default=0.6, help="central crop height frac")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from ultralytics import YOLO

    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = os.path.join(BASE_DIR, "data", "analysis", stem)
    fpath = os.path.join(out_dir, "frames.json")
    frames = json.load(open(fpath))
    want = {fr["f"]: fr for fr in frames}

    cap = cv2.VideoCapture(args.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    cw, ch = int(W * args.cropw), int(H * args.croph)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    up = args.upscale

    model = YOLO(args.model)
    device = pick_device(args.device)
    print(f"re-detecting ball: center crop {cw}x{ch} @ x{up}, conf {args.conf}, {device}")

    idx = hits = done = 0
    while want:
        ret, frame = cap.read()
        if not ret:
            break
        fr = want.pop(idx, None)
        if fr is not None:
            crop = frame[y0:y0 + ch, x0:x0 + cw]
            crop = cv2.resize(crop, (int(cw * up), int(ch * up)))
            res = model.predict(crop, imgsz=1280, conf=args.conf, device=device,
                                classes=[COCO_BALL], verbose=False)[0]
            ball = None
            if res.boxes is not None and len(res.boxes):
                # highest-confidence ball
                b = max(res.boxes, key=lambda b: float(b.conf))
                bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                fx = x0 + (bx1 + bx2) / 2 / up
                fy = y0 + (by1 + by2) / 2 / up
                ball = [round(fx, 1), round(fy, 1)]
                hits += 1
            fr["ball"] = ball
            done += 1
            if done % 200 == 0:
                print(f"  {done} frames, ball {hits} ({100*hits/done:.0f}%)", flush=True)
        idx += 1
    cap.release()

    shutil.copy(fpath, fpath + ".bak")
    json.dump(frames, open(fpath, "w"))
    print(f"\nupdated {fpath} (backup .bak). ball found in {hits}/{done} "
          f"({100*hits/max(1,done):.0f}%) analyzed frames.")


if __name__ == "__main__":
    main()
