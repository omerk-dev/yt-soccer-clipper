"""Stage 1-4 analyzer: detect players + ball, track, classify teams, and dump
everything the clip stage needs.

Usage:
  python analyzer/pipeline.py VIDEO [--device auto] [--model yolo11m.pt]
      [--stride 3] [--max-seconds 0] [--conf 0.3] [--imgsz 1280]
      [--no-overlay] [--contact-team white]

Outputs (under data/analysis/<stem>/):
  overlay.mp4       annotated video (unless --no-overlay)
  analysis.json     meta + per-track summary (team, frame count)
  frames.json       per analyzed frame: ball point + every player box/id/team
  thumbs/<id>.jpg   best crop of each track
  contact_<team>.jpg  labelled grid of that team's tracks (for "that's me")
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teams import TEAM_COLORS, classify_team  # noqa: E402

COCO_PERSON = 0
COCO_BALL = 32
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def ignore_regions(w, h):
    """Scoreboard (top-left) + watermark (bottom-right) overlays."""
    return [
        (0, 0, int(w * 0.28), int(h * 0.12)),
        (int(w * 0.82), int(h * 0.88), w, h),
    ]


def in_regions(cx, cy, regions):
    return any(x1 <= cx <= x2 and y1 <= cy <= y2 for (x1, y1, x2, y2) in regions)


def build_contact_sheet(thumbs, summary, team, out_path, min_frames=8):
    """Grid of a team's track thumbnails, labelled with id + frame count."""
    import numpy as np

    ids = [tid for tid, s in summary.items()
           if s["team"] == team and s["frames"] >= min_frames and tid in thumbs]
    ids.sort(key=lambda t: -summary[t]["frames"])
    if not ids:
        return None

    cw, ch, pad, cols = 130, 210, 8, 8
    label_h = 22
    rows = (len(ids) + cols - 1) // cols
    sheet = np.full(
        (rows * (ch + label_h + pad) + pad, cols * (cw + pad) + pad, 3),
        30, np.uint8,
    )
    for i, tid in enumerate(ids):
        r, c = divmod(i, cols)
        x = pad + c * (cw + pad)
        y = pad + r * (ch + label_h + pad)
        thumb = cv2.resize(thumbs[tid], (cw, ch))
        sheet[y:y + ch, x:x + cw] = thumb
        cv2.putText(sheet, f"#{tid} ({summary[tid]['frames']})",
                    (x + 2, y + ch + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, sheet)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--contact-team", default="white")
    ap.add_argument("--tracker", default="botsort.yaml",
                    help="ultralytics tracker cfg; use analyzer/botsort_reid.yaml "
                         "for ReID-coupled tracking (fewer ID switches, needs GPU)")
    args = ap.parse_args()

    from ultralytics import YOLO

    device = pick_device(args.device)
    print(f"device={device} model={args.model} stride={args.stride} "
          f"imgsz={args.imgsz} overlay={not args.no_overlay}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"could not open {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    regions = ignore_regions(W, H)

    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = os.path.join(BASE_DIR, "data", "analysis", stem)
    thumbs_dir = os.path.join(out_dir, "thumbs")
    os.makedirs(thumbs_dir, exist_ok=True)

    writer = None
    if not args.no_overlay:
        writer = cv2.VideoWriter(
            os.path.join(out_dir, "overlay.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, src_fps / args.stride), (W, H),
        )

    model = YOLO(args.model)

    tracks = defaultdict(lambda: {"team_votes": defaultdict(int), "frames": 0})
    best_thumb = {}        # tid -> (area, crop ndarray)
    frames_out = []        # per-frame players + ball
    ball_hits = 0
    frame_idx = processed = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % args.stride != 0:
            frame_idx += 1
            continue
        secs = frame_idx / src_fps
        if args.max_seconds and secs > args.max_seconds:
            break

        res = model.track(
            frame, persist=True, classes=[COCO_PERSON, COCO_BALL],
            conf=args.conf, imgsz=args.imgsz, device=device,
            tracker=args.tracker, verbose=False,
        )[0]

        ball_pt = None
        players = []
        if res.boxes is not None:
            for box in res.boxes:
                cls = int(box.cls)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if in_regions(cx, cy, regions):
                    continue

                if cls == COCO_BALL:
                    if ball_pt is None:  # keep highest-confidence ball
                        ball_pt = [round(cx, 1), round(cy, 1)]
                    continue

                tid = int(box.id) if box.id is not None else -1
                team = classify_team(frame, (x1, y1, x2, y2))
                ib = [int(x1), int(y1), int(x2), int(y2)]
                players.append({"id": tid, "team": team, "box": ib})

                if tid >= 0:
                    tr = tracks[tid]
                    tr["team_votes"][team] += 1
                    tr["frames"] += 1
                    area = (x2 - x1) * (y2 - y1)
                    if best_thumb.get(tid, (0,))[0] < area:
                        crop = frame[max(0, ib[1]):ib[3], max(0, ib[0]):ib[2]].copy()
                        if crop.size:
                            best_thumb[tid] = (area, crop)

                if writer is not None:
                    color = TEAM_COLORS[team]
                    cv2.rectangle(frame, (ib[0], ib[1]), (ib[2], ib[3]), color, 2)
                    lbl = f"#{tid} {team}" if tid >= 0 else team
                    cv2.putText(frame, lbl, (ib[0], ib[1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

        if ball_pt:
            ball_hits += 1
            if writer is not None:
                cv2.circle(frame, (int(ball_pt[0]), int(ball_pt[1])), 8,
                           (0, 255, 0), 2)

        frames_out.append({"f": frame_idx, "t": round(secs, 3),
                           "ball": ball_pt, "players": players})

        if writer is not None:
            writer.write(frame)
        processed += 1
        frame_idx += 1
        if processed % 100 == 0:
            print(f"  {processed} frames ({processed/(time.time()-t0):.1f} fps), "
                  f"ball seen {ball_hits}", flush=True)

    cap.release()
    if writer is not None:
        writer.release()

    summary = {}
    for tid, tr in tracks.items():
        votes = tr["team_votes"]
        summary[tid] = {
            "team": max(votes, key=votes.get) if votes else "other",
            "frames": tr["frames"],
            "team_votes": dict(votes),
        }

    for tid, (_, crop) in best_thumb.items():
        cv2.imwrite(os.path.join(thumbs_dir, f"{tid}.jpg"), crop)

    sheet = build_contact_sheet(
        {t: c for t, (_, c) in best_thumb.items()}, summary,
        args.contact_team, os.path.join(out_dir, f"contact_{args.contact_team}.jpg"))

    with open(os.path.join(out_dir, "analysis.json"), "w") as f:
        json.dump({"video": args.video, "src_fps": src_fps, "size": [W, H],
                   "stride": args.stride, "processed_frames": processed,
                   "ball_hits": ball_hits,
                   "tracks": {str(k): v for k, v in summary.items()}}, f, indent=2)
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump(frames_out, f)

    dur = time.time() - t0
    white = sum(1 for s in summary.values() if s["team"] == "white")
    red = sum(1 for s in summary.values() if s["team"] == "red")
    print(f"\nDone in {dur:.0f}s — {processed} frames, {len(summary)} tracks "
          f"({white} white, {red} red).")
    print(f"Ball detected in {ball_hits}/{processed} frames "
          f"({100*ball_hits/max(1,processed):.0f}%).")
    print(f"Output dir : {out_dir}")
    if sheet:
        print(f"Contact sheet ({args.contact_team}) : {sheet}")


if __name__ == "__main__":
    main()
