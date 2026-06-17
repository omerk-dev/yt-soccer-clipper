"""Stage 5-6: turn the analysis into a finished clip of one player's involvement.

Given the analyzed frames and the track id(s) that are *you*, compute when you
were on the ball (nearest player to the ball), expand each touch by lead-in /
tail buffers, merge nearby touches, and render the stitched clip with the
existing ffmpeg clipper.

Usage:
  # see candidate tracks to pick from
  python analyzer/autoclip.py VIDEO --list [--team white]

  # build the clip for your track id(s)
  python analyzer/autoclip.py VIDEO --me 5 8 --pre 2 --post 3 \
      [--merge-gap 2] [--possession-gap 1] [--max-dist 1.3] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "backend"))
from clipper import Segment, make_clip  # noqa: E402


def load(stem):
    d = os.path.join(BASE_DIR, "data", "analysis", stem)
    with open(os.path.join(d, "analysis.json")) as f:
        meta = json.load(f)
    with open(os.path.join(d, "frames.json")) as f:
        frames = json.load(f)
    return meta, frames


def possessor_per_frame(frames, max_dist_scale, size, ball_mode="hybrid"):
    """For each frame, return (time, possessor_id) for the player whose
    box-center is nearest the ball anchor, normalized by player height
    (scale-invariant), if within max_dist_scale * height.

    ball_mode:
      detected  use only frames where the ball was actually detected
      center    always use frame center (this footage is a ball-tracking
                follow-cam, so center is a strong ball proxy)
      hybrid    detected ball when available, else frame center
    """
    W, H = size
    out = []
    for fr in frames:
        ball = fr.get("ball")
        if ball and ball_mode != "center":
            bx, by = ball
        elif ball_mode in ("center", "hybrid"):
            bx, by = W / 2, H / 2
        else:
            continue
        best = None
        for p in fr["players"]:
            if p["id"] < 0:
                continue
            x1, y1, x2, y2 = p["box"]
            h = max(1, y2 - y1)
            # measure to the player's feet (where the ball is), not box center
            fx, fy = (x1 + x2) / 2, y2
            norm = math.hypot(bx - fx, by - fy) / h
            if best is None or norm < best[0]:
                best = (norm, p["id"])
        if best and best[0] <= max_dist_scale:
            out.append((fr["t"], best[1]))
    return out


def build_intervals(times, pre, post, possession_gap, merge_gap, end_cap,
                    min_touch=0.0):
    """times: sorted list of seconds where *you* had the ball.
    Group into touches (gap<=possession_gap), drop touches shorter than
    min_touch (kills spurious split-second center hits), pad by pre/post,
    merge (gap<merge_gap)."""
    if not times:
        return []
    # group raw touches
    touches = []
    s = e = times[0]
    for t in times[1:]:
        if t - e <= possession_gap:
            e = t
        else:
            touches.append([s, e])
            s = e = t
    touches.append([s, e])
    # drop too-short touches (likely you weren't really on the ball)
    touches = [(s, e) for s, e in touches if e - s >= min_touch]
    if not touches:
        return []
    # pad
    padded = [[max(0, s - pre), min(end_cap, e + post)] for s, e in touches]
    # merge
    merged = [padded[0]]
    for s, e in padded[1:]:
        if s - merged[-1][1] < merge_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def fmt(s):
    m, s = divmod(int(s), 60)
    return f"{m:01d}:{s:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--list", action="store_true", help="print candidate tracks")
    ap.add_argument("--team", default="white")
    ap.add_argument("--me", type=int, nargs="+", help="track id(s) that are you")
    ap.add_argument("--identity", type=int, nargs="+",
                    help="identity cluster id(s) from reid.py (expands to tracks)")
    ap.add_argument("--not-me", type=int, nargs="+", default=[],
                    help="track id(s) to exclude (mis-merged into your identity)")
    ap.add_argument("--pre", type=float, default=3.0)
    ap.add_argument("--post", type=float, default=4.0)
    ap.add_argument("--possession-gap", type=float, default=1.0)
    ap.add_argument("--merge-gap", type=float, default=5.0)
    ap.add_argument("--max-dist", type=float, default=0.85,
                    help="possession if ball within this * player height "
                         "(lower = stricter, less filler)")
    ap.add_argument("--min-touch", type=float, default=0.5,
                    help="drop touches shorter than this many seconds")
    ap.add_argument("--ball", default="hybrid",
                    choices=["hybrid", "center", "detected"],
                    help="ball anchor source (center = use frame center)")
    ap.add_argument("--drop", type=int, nargs="+", default=[],
                    help="1-based clip numbers to exclude from the final render")
    ap.add_argument("--dry-run", action="store_true", help="don't render")
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.video))[0]
    meta, frames = load(stem)
    end_cap = max(fr["t"] for fr in frames) + 1

    if args.list:
        rows = [(int(tid), s) for tid, s in meta["tracks"].items()
                if s["team"] == args.team]
        rows.sort(key=lambda r: -r[1]["frames"])
        print(f"{args.team} tracks (id, frames seen):")
        for tid, s in rows:
            print(f"  #{tid:<4} {s['frames']:>4} frames")
        print(f"\nball detected in {meta['ball_hits']}/{meta['processed_frames']} "
              f"analyzed frames")
        return

    me = set(args.me or [])
    if args.identity:
        idfile = os.path.join(BASE_DIR, "data", "analysis", stem,
                              f"identities_{args.team}.json")
        ids = json.load(open(idfile))
        for cid in args.identity:
            me.update(ids[str(cid)]["tracks"])
        print(f"identity cluster(s) {args.identity} -> tracks {sorted(me)}")
    me -= set(args.not_me)
    if not me:
        sys.exit("pass --me <id> ... or --identity <cluster> ... (see --list / reid.py)")
    poss = possessor_per_frame(frames, args.max_dist, meta["size"], args.ball)
    my_times = sorted(t for t, pid in poss if pid in me)
    total_ball = len({t for t, _ in poss})
    print(f"frames with possession resolved: {len(poss)} "
          f"({total_ball} timestamps); your touches: {len(my_times)}")

    intervals = build_intervals(my_times, args.pre, args.post,
                                args.possession_gap, args.merge_gap, end_cap,
                                args.min_touch)
    if not intervals:
        sys.exit("no involvement found for those track id(s) — check --list / --max-dist")

    total = sum(e - s for s, e in intervals)
    print(f"\n{len(intervals)} clip(s), total {fmt(total)}:")
    for i, (s, e) in enumerate(intervals, 1):
        flag = "  [DROPPED]" if i in args.drop else ""
        print(f"  {i}. {fmt(s)} - {fmt(e)}  ({e-s:.1f}s){flag}")

    kept = [iv for i, iv in enumerate(intervals, 1) if i not in args.drop]
    if args.drop:
        print(f"\nkeeping {len(kept)} of {len(intervals)} clips, "
              f"total {fmt(sum(e-s for s, e in kept))}")

    if args.dry_run:
        return

    segs = [Segment(s, e) for s, e in kept]
    out = os.path.join(BASE_DIR, "data", "output", f"{stem}_me.mp4")
    print("\nrendering...")
    make_clip(meta["video"], segs, out)
    print(f"clip written: {out}")


if __name__ == "__main__":
    main()
