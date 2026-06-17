# CLAUDE.md — Oakys YouTube Soccer Clipper

Project context for Claude Code. Read this first; it is self-contained (it does
not depend on any machine-local memory).

## What this is

A personal tool to clip a soccer player's own footage. Two parts:

1. **Web clipper** (DONE) — paste a YouTube URL, watch in-browser with
   YouTube-style shortcuts + speed control, mark `start–end` segments, and it
   downloads + cuts + concatenates them into one mp4 via ffmpeg.
2. **AI auto-clip-by-player** (`analyzer/`, WORKS END-TO-END; identity is the
   open problem) — analyze a game, pick which player is *you*, and it
   auto-produces a clip of all your on-the-ball involvement.

The owner (Omer) plays for **PBFC, white kit, jersey #8**. Footage is a
ball-tracking **follow-cam** (a stitched 180° panorama virtually panned/zoomed
to follow the ball), 1080p30. This footage characteristic is exploited heavily
(see findings). Test clip used during development: `New_Record.mp4` (5 min, NOT
in the repo — it's gitignored along with all videos).

## Current status (handoff: Mac → Ubuntu RTX 3090, 2026-06-17)

The whole pipeline runs end-to-end on the Mac and produces real clips. We are
moving to the **Ubuntu workstation with an RTX 3090 (24 GB)** because the Mac's
**Python 3.14** blocks the strong tracking / OCR packages (boxmot, easyocr lack
wheels), and basic tracking produces ID switches.

- ✅ **Possession is solved.**
- ❌ **Identity is the remaining wall** (which fragments/tracks are *you*) — this
  is the main thing to fix on the 3090. **The fix is jersey-number OCR (#8).**

## Architecture / file map

```
backend/
  main.py        FastAPI: serves the web UI, runs clip jobs in background
  clipper.py     yt-dlp download (lazy import) + ffmpeg trim/concat (Segment, make_clip)
frontend/        index.html, app.js (YouTube IFrame player, shortcuts, speed), style.css
run.sh           launches the web app on port 8723 (8000/8080 taken on Omer's Mac)

analyzer/        the CV pipeline (separate venv from the web app)
  pipeline.py    Stage 1-4: YOLO detect (players+ball) -> BoT-SORT track ->
                 HSV team split -> writes frames.json (per-frame boxes+ball),
                 per-track thumbnails, contact sheet. --tracker selects cfg.
  teams.py       HSV kit-colour classifier (white/red/keeper) — no model needed
  balldetect.py  Stage: re-detect the ball via center-crop+upscale (the key trick),
                 rewrites the `ball` field in frames.json (keeps .bak)
  reid.py        Stage 4b: OSNet-AIN appearance embeddings -> greedy cosine
                 clustering -> identity clusters + contact sheet. Caches embeddings.
  reid_model.py  OSNet-AIN embedder (auto-downloads weights via gdown if missing)
  osnet.py / osnet_ain.py   vendored model defs (torch-only, from KaiyangZhou/deep-person-reid)
  autoclip.py    Stage 5-6: possession (closest player to ball, at feet) ->
                 buffered/merged intervals -> renders via backend.make_clip
  botsort_reid.yaml          BoT-SORT + ReID + track_buffer 150 (fewer ID switches)
  requirements-analyzer.txt        Mac/MPS deps (no boxmot — py3.14)
  requirements-analyzer-cuda.txt   Ubuntu/CUDA deps (adds boxmot, easyocr)
  SETUP_3090.md                    runbook for the Ubuntu box  <-- START HERE on the 3090

data/  (gitignored)  downloads/, output/, analysis/<videostem>/{frames.json,
       analysis.json, thumbs/, overlay.mp4, identities_*.json/.jpg, reid_emb_*.npz}
```

## How to run

**Web app:** `./run.sh` → http://localhost:8723

**Analyzer (on the 3090 — see `analyzer/SETUP_3090.md` for full setup):**
```bash
python analyzer/pipeline.py  GAME.mp4 --device auto --model yolo11x.pt --stride 1 \
       --imgsz 1920 --tracker analyzer/botsort_reid.yaml
python analyzer/balldetect.py GAME.mp4 --device auto
python analyzer/reid.py       GAME.mp4 --team white --sim 0.80
# open data/analysis/<stem>/identities_white.jpg, find your id, then:
python analyzer/autoclip.py   GAME.mp4 --identity <id> --ball detected \
       --pre 5 --post 6 --merge-gap 4 --min-touch 0.7
```

## KEY FINDINGS — read before changing the approach

1. **Ball detection: don't use a dedicated ball model.** A broadcast-trained HF
   soccer-ball model scored ~0% on this footage; generic COCO scored 4%
   full-frame. The win (62%): run **generic COCO yolo11m on a zoomed central
   crop (middle 60%, upscaled 2×) at low confidence** — the follow-cam keeps the
   ball near center, so this enlarges the tiny ball. Implemented in
   `balldetect.py`.
2. **Follow-cam = ball near frame center** (validated: median 8% horiz / 2% vert
   offset). `autoclip --ball center` uses this as a fallback proxy; `--ball
   detected` uses the real (re-detected) ball and is better/more precise.
3. **Possession = the player closest to the ball, measured at the feet**
   (box bottom-center), not box center.
4. **THE IDENTITY WALL (main open problem).** Appearance re-ID (OSNet) **cannot
   separate same-kit teammates** — every white player sits at ~0.93 cosine to
   every other, so false-positive players are as similar to the user as the
   user's own tracks. Tighter `--sim` / query-by-example cannot fix this. Also,
   basic tracking has **ID switches** (one track id spans two different players).
   ⇒ The only reliable discriminator between teammates is the **jersey number**.
   **Build jersey-number OCR (#8) — that is the path to clean identity.**

## Immediate next steps on the 3090 (priority order)

1. Follow `analyzer/SETUP_3090.md`; verify `torch.cuda.is_available()`.
2. Re-run `pipeline.py` with `yolo11x.pt --stride 1 --imgsz 1920 --tracker
   analyzer/botsort_reid.yaml`; confirm fewer ID switches than the Mac run
   (was 184→154, -16%, even on Mac with weak ReID).
3. **Build the jersey-number OCR step** (the unlock): per track, OCR the back-
   number region across several frames, vote a number; identity = tracks whose
   number == 8. `easyocr` is installed as a starting point; a dedicated
   jersey/digit detector will do better. Consider combining with re-ID to link
   fragments and OCR to disambiguate which player.
4. Re-validate `autoclip` precision using OCR-based identity (should remove the
   teammate false positives that re-ID can't).
5. Wire the contact-sheet picker + buffer sliders into the web UI (currently
   CLI). Analyze → click yourself → sliders → clip, all in browser.
6. Scale to full 90-min games (cache source + analysis per video).

## Conventions / gotchas

- Two venvs: `.venv` (web app: fastapi, uvicorn, yt-dlp), `.venv-analyzer`
  (CV stack). Keep them separate.
- `data/`, all `*.mp4`, and model weights (`*.pt/*.pth`, `analyzer/models/`) are
  gitignored. YOLO weights auto-download via ultralytics; OSNet weights
  auto-download via `reid_model.py`.
- All analyzer scripts accept `--device auto|cuda|cpu`; nothing is Mac-specific.
- `tuning` for autoclip: `--max-dist` (stricter=less filler), `--min-touch`
  (drop split-second hits), `--pre/--post` (lead-in/tail), `--merge-gap`
  (join clips < N s apart), `--not-me <ids>` (drop mis-merged fragments),
  `--drop <n...>` (drop clip numbers — per-video manual crutch).
- The web app's `clipper.make_clip` is reused by `autoclip.py`; `import yt_dlp`
  is lazy so the analyzer venv doesn't need it.
