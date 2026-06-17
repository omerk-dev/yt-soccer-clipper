# ⚽ YouTube Clipper

A small personal web app to clip moments out of a YouTube video (e.g. your own
soccer game footage) and stitch them into a single downloadable video.

Paste a URL, watch the video in the browser, mark `start → end` segments, and the
app downloads the source once, cuts each segment with ffmpeg, concatenates them
into one clip, and hands it back to you.

## Requirements

- **Python 3.10+**
- **ffmpeg** on your PATH
  - macOS: `brew install ffmpeg`
  - Ubuntu: `sudo apt install ffmpeg`

Everything else (FastAPI, yt-dlp) installs automatically into a local virtualenv
on first run.

## Run

```bash
./run.sh
```

Then open <http://localhost:8000>. Change the port with `PORT=9000 ./run.sh`.

## How to use

1. Paste a YouTube URL and click **Load**.
2. Play the video. When you reach a moment, click **Set start**, then **Set end**
   at the end of the moment, then **Add segment**. (You can also type timestamps
   directly as `MM:SS` or `HH:MM:SS`.)
3. Repeat for every moment you want.
4. Click **Create clip**. The first clip from a given video downloads the full
   source (cached afterwards), then produces the stitched result.
5. Download the finished `.mp4`.

## Layout

```
backend/
  main.py      FastAPI app: serves the UI, runs clip jobs in the background
  clipper.py   yt-dlp download + ffmpeg trim/concat logic
frontend/
  index.html   single-page UI
  app.js       YouTube IFrame player, segment editor, job polling
  style.css
data/           downloaded sources (cached) + generated clips  (git-ignored)
```

## Roadmap

- [ ] Vertical / "Shorts" reframing (9:16)
- [ ] Upscaling of clipped portions
- [ ] Per-segment transitions
- [ ] Packaging as a desktop app
