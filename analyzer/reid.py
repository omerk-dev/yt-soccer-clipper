"""Stage 4b: consolidate fragmented tracks into player identities using OSNet-AIN
appearance embeddings, so the "that's me" picker shows a handful of players
instead of hundreds of fragments.

For each eligible track it samples several crops (largest boxes, spread over the
track) from the video, embeds them with OSNet, averages to a per-track vector,
then greedily clusters within a team by cosine similarity.

Usage:
  python analyzer/reid.py VIDEO [--team white] [--sim 0.5] [--min-frames 15]
      [--crops 8] [--device auto]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reid_model import build_embedder  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pick_device(req):
    if req != "auto":
        return req
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def good_box(box, W, H):
    """Filter out wide (text/overlay) boxes, tiny boxes, edge slivers."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if h < 45 or w < 12:
        return False
    if not (0.20 < w / h < 0.85):   # people are clearly taller than wide
        return False
    return True


def collect_crops(video, frames, eligible, W, H, k):
    """Pick up to k largest valid boxes per eligible track, then one pass over
    the video to crop them. Returns {track_id: [crop, ...]}."""
    # gather (area, frame_index, box) per track
    per_track = {tid: [] for tid in eligible}
    for fr in frames:
        for p in fr["players"]:
            tid = p["id"]
            if tid in eligible and good_box(p["box"], W, H):
                x1, y1, x2, y2 = p["box"]
                per_track[tid].append(((x2 - x1) * (y2 - y1), fr["f"], p["box"]))

    # choose top-k by area for each track; build frame -> [(tid, box)]
    want = {}
    for tid, lst in per_track.items():
        lst.sort(reverse=True)
        for _, f, box in lst[:k]:
            want.setdefault(f, []).append((tid, box))

    crops = {tid: [] for tid in eligible}
    cap = cv2.VideoCapture(video)
    idx = 0
    while want:
        ret, frame = cap.read()
        if not ret:
            break
        if idx in want:
            for tid, (x1, y1, x2, y2) in want.pop(idx):
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if crop.size:
                    crops[tid].append(crop)
        idx += 1
    cap.release()
    return {tid: cs for tid, cs in crops.items() if cs}


def greedy_cluster(ids, embs, weight, sim_threshold):
    order = sorted(range(len(ids)), key=lambda i: -weight[i])
    centroids, members = [], []
    for i in order:
        v = embs[i]
        best_c, best_s = -1, -1.0
        for ci, (s, n) in enumerate(centroids):
            sim = float(np.dot(v, s / n))
            if sim > best_s:
                best_s, best_c = sim, ci
        if best_c >= 0 and best_s >= sim_threshold:
            s, n = centroids[best_c]
            centroids[best_c] = (s + v, n + 1)
            members[best_c].append(i)
        else:
            centroids.append((v.copy(), 1))
            members.append([i])
    return members


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--team", default="white")
    ap.add_argument("--sim", type=float, default=0.5,
                    help="cosine sim to merge tracks (lower = fewer identities)")
    ap.add_argument("--min-frames", type=int, default=15)
    ap.add_argument("--crops", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--refresh", action="store_true", help="recompute embeddings")
    ap.add_argument("--sweep", action="store_true",
                    help="print cluster counts across thresholds and exit")
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = os.path.join(BASE_DIR, "data", "analysis", stem)
    meta = json.load(open(os.path.join(out_dir, "analysis.json")))
    frames = json.load(open(os.path.join(out_dir, "frames.json")))
    thumbs_dir = os.path.join(out_dir, "thumbs")
    W, H = meta["size"]

    fcount = {int(t): s["frames"] for t, s in meta["tracks"].items()
              if s["team"] == args.team and s["frames"] >= args.min_frames}
    eligible = set(fcount)
    if not eligible:
        sys.exit(f"no {args.team} tracks with >= {args.min_frames} frames")

    cache = os.path.join(out_dir, f"reid_emb_{args.team}.npz")
    if os.path.exists(cache) and not args.refresh:
        z = np.load(cache)
        ids, embs = [int(x) for x in z["ids"]], z["embs"]
        print(f"loaded cached embeddings for {len(ids)} tracks ({cache})")
    else:
        print(f"collecting up to {args.crops} crops for {len(eligible)} {args.team} tracks...")
        crops = collect_crops(args.video, frames, eligible, W, H, args.crops)
        ids = sorted(crops)
        print(f"embedding {sum(len(c) for c in crops.values())} crops "
              f"across {len(ids)} tracks with OSNet-AIN...")
        embed = build_embedder(pick_device(args.device))
        track_emb = []
        for tid in ids:
            f = embed(crops[tid])            # (n,512)
            v = f.mean(0)
            v /= (np.linalg.norm(v) + 1e-9)  # re-normalize the mean
            track_emb.append(v)
        embs = np.stack(track_emb)
        np.savez(cache, ids=np.array(ids), embs=embs)
    weight = [fcount[t] for t in ids]

    if args.sweep:
        for s in (0.55, 0.6, 0.65, 0.7, 0.72, 0.75, 0.78, 0.8, 0.85):
            n = len(greedy_cluster(ids, embs, weight, s))
            print(f"  sim={s:.2f} -> {n} clusters")
        return

    clusters = greedy_cluster(ids, embs, weight, args.sim)
    clusters.sort(key=lambda m: -sum(weight[i] for i in m))

    identities = {}
    for cid, m in enumerate(clusters):
        member_ids = [ids[i] for i in m]
        rep = max(member_ids, key=lambda t: fcount[t])
        identities[str(cid)] = {"team": args.team, "tracks": member_ids,
                                "frames": sum(fcount[t] for t in member_ids),
                                "rep": rep}

    # contact sheet of cluster representatives
    cw, ch, pad, cols, lh = 130, 210, 8, 8, 22
    rows = (len(identities) + cols - 1) // cols
    sheet = np.full((rows * (ch + lh + pad) + pad, cols * (cw + pad) + pad, 3), 30, np.uint8)
    for cid, info in identities.items():
        i = int(cid)
        r, c = divmod(i, cols)
        x, y = pad + c * (cw + pad), pad + r * (ch + lh + pad)
        tp = os.path.join(thumbs_dir, f"{info['rep']}.jpg")
        thumb = cv2.imread(tp)
        if thumb is not None:
            sheet[y:y + ch, x:x + cw] = cv2.resize(thumb, (cw, ch))
        cv2.putText(sheet, f"id {cid} ({info['frames']}f,{len(info['tracks'])}t)",
                    (x + 2, y + ch + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
    sheet_path = os.path.join(out_dir, f"identities_{args.team}.jpg")
    cv2.imwrite(sheet_path, sheet)
    json.dump(identities, open(os.path.join(out_dir, f"identities_{args.team}.json"), "w"), indent=2)

    print(f"\n{len(ids)} tracks -> {len(identities)} identity clusters (sim={args.sim})")
    print("top clusters (id: frames, #tracks, members):")
    for cid, info in list(identities.items())[:15]:
        print(f"  id {cid:<3} {info['frames']:>5}f  {len(info['tracks']):>2}t  "
              f"{info['tracks'][:8]}{'...' if len(info['tracks'])>8 else ''}")
    print(f"\nContact sheet: {sheet_path}")


if __name__ == "__main__":
    main()
