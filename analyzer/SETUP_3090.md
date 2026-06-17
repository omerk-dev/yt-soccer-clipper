# Running the analyzer on the Ubuntu + RTX 3090 box

The Mac proved the pipeline end-to-end but hit two ceilings: Python 3.14 blocks
the strong tracking/re-ID packages, and basic tracking produces ID switches.
The 3090 fixes both (bigger models, full frame-rate, ReID-coupled tracking,
jersey-number OCR).

## 1. Get the code onto the box

Copy the whole `clipper/` folder (or `git clone` if you push it). You only need
the `analyzer/` + `backend/` dirs and a game video. `data/` and the venvs do
**not** need to transfer.

## 2. Environment (use Python 3.11 or 3.12!)

```bash
cd clipper
python3.12 -m venv .venv-analyzer
. .venv-analyzer/bin/activate
# CUDA torch first (match your driver; cu124 shown):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r analyzer/requirements-analyzer-cuda.txt
python -c "import torch; print('cuda?', torch.cuda.is_available())"   # must be True
```

## 3. Run the pipeline (everything auto-selects CUDA via --device auto)

```bash
VID="your_game.mp4"

# Stage 1-4: detect + ReID-coupled tracking + teams. On the 3090 you can drop
# --stride to 1 (every frame) and use the bigger model.
python analyzer/pipeline.py "$VID" --device auto --model yolo11x.pt --stride 1 \
    --imgsz 1920 --tracker analyzer/botsort_reid.yaml

# Targeted ball detection (center-crop + upscale trick; ~60%+ coverage)
python analyzer/balldetect.py "$VID" --device auto

# Identity consolidation (OSNet weights auto-download via gdown)
python analyzer/reid.py "$VID" --team white --sim 0.80

# Pick yourself from data/analysis/<stem>/identities_white.jpg, then:
python analyzer/autoclip.py "$VID" --identity <id> --ball detected \
    --pre 5 --post 6 --merge-gap 4 --min-touch 0.7
```

## 4. Upgrades to build on the box (need the GPU + real footage to tune)

- **Jersey-number OCR (#8)** — the only reliable way to separate same-kit
  teammates (appearance re-ID can't; verified on the Mac). Add a step that, per
  track, OCRs the back-number region across several frames and votes a number;
  then identity = tracks whose number == 8. `easyocr` is installed as a starting
  point; a dedicated jersey/digit model will do better.
- **Stronger tracker** — try boxmot's BoT-SORT/StrongSORT with OSNet ReID
  weights for fewer ID switches than ultralytics `model: auto`.
- **Full 90-min games** — at --stride 1 on the 3090 this is offline-batch
  practical; cache the downloaded source and analysis per video.

## Notes

- All scripts take `--device auto|cuda|cpu`; nothing is Mac-specific.
- The vendored `osnet.py` / `osnet_ain.py` + `reid_model.py` work on CUDA too;
  no need for boxmot unless you want its trackers.
