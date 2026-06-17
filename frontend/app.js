// --- helpers ---------------------------------------------------------------

function fmt(seconds) {
  seconds = Math.max(0, Math.round(seconds));
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  const mm = h > 0 ? String(m).padStart(2, "0") : String(m);
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

function parseTs(text) {
  text = String(text).trim();
  if (!text) return NaN;
  if (text.includes(":")) {
    return text.split(":").reduce((acc, p) => acc * 60 + parseFloat(p), 0);
  }
  return parseFloat(text);
}

function extractVideoId(url) {
  const patterns = [
    /[?&]v=([\w-]{11})/,
    /youtu\.be\/([\w-]{11})/,
    /youtube\.com\/embed\/([\w-]{11})/,
    /youtube\.com\/shorts\/([\w-]{11})/,
  ];
  for (const re of patterns) {
    const m = url.match(re);
    if (m) return m[1];
  }
  if (/^[\w-]{11}$/.test(url.trim())) return url.trim();
  return null;
}

const $ = (id) => document.getElementById(id);

// --- state -----------------------------------------------------------------

let player = null;
let playerReady = false;
let pendingVideoId = null;
let currentUrl = "";
const segments = []; // {start, end}

// --- YouTube IFrame API ----------------------------------------------------

window.onYouTubeIframeAPIReady = function () {
  player = new YT.Player("player", {
    height: "100%",
    width: "100%",
    events: {
      onReady: () => {
        playerReady = true;
        buildSpeedButtons();
        if (pendingVideoId) {
          player.loadVideoById(pendingVideoId);
          pendingVideoId = null;
        }
      },
      onPlaybackRateChange: highlightSpeed,
    },
  });
};

// --- playback speed --------------------------------------------------------

function buildSpeedButtons() {
  const box = $("speed-btns");
  box.innerHTML = "";
  // YouTube's embed reports the rates it actually allows (caps at 2x).
  const rates = player.getAvailablePlaybackRates
    ? player.getAvailablePlaybackRates()
    : [0.5, 1, 1.5, 2];
  rates.forEach((rate) => {
    const btn = document.createElement("button");
    btn.textContent = rate + "×";
    btn.dataset.rate = rate;
    btn.onclick = () => setSpeed(rate);
    box.appendChild(btn);
  });
  highlightSpeed();
}

function setSpeed(rate) {
  if (player && player.setPlaybackRate) player.setPlaybackRate(rate);
  highlightSpeed();
}

function highlightSpeed() {
  if (!player || !player.getPlaybackRate) return;
  const current = player.getPlaybackRate();
  $("speed-btns")
    .querySelectorAll("button")
    .forEach((b) =>
      b.classList.toggle("active", parseFloat(b.dataset.rate) === current)
    );
}

// step to the next/previous available rate (for < and > keys)
function stepSpeed(dir) {
  if (!player) return;
  const rates = player.getAvailablePlaybackRates();
  const i = rates.indexOf(player.getPlaybackRate());
  const next = Math.min(rates.length - 1, Math.max(0, i + dir));
  setSpeed(rates[next]);
}

function loadVideo() {
  const url = $("url").value.trim();
  const id = extractVideoId(url);
  if (!id) {
    alert("Could not find a YouTube video id in that URL.");
    return;
  }
  currentUrl = url;
  $("player-card").classList.remove("hidden");
  $("segments-card").classList.remove("hidden");
  if (playerReady && player) {
    player.loadVideoById(id);
  } else {
    pendingVideoId = id;
  }
  renderSegments();
}

// keep the "current time" readout live
setInterval(() => {
  if (playerReady && player && player.getCurrentTime) {
    $("current-time").textContent = fmt(player.getCurrentTime());
  }
}, 250);

// --- segments --------------------------------------------------------------

function renderSegments() {
  const list = $("seg-list");
  list.innerHTML = "";
  if (segments.length === 0) {
    list.innerHTML = '<li class="empty">No segments yet — mark some moments above.</li>';
  }
  let total = 0;
  segments.forEach((seg, i) => {
    total += seg.end - seg.start;
    const li = document.createElement("li");
    li.innerHTML = `
      <span class="seg-idx">${i + 1}</span>
      <span class="seg-range">${fmt(seg.start)} → ${fmt(seg.end)}</span>
      <span class="seg-dur">(${fmt(seg.end - seg.start)})</span>
      <span class="seg-list-spacer"></span>
      <button class="remove-btn" data-i="${i}">Remove</button>`;
    list.appendChild(li);
  });
  $("total-len").textContent = fmt(total);
  $("create-btn").disabled = segments.length === 0;

  list.querySelectorAll(".remove-btn").forEach((btn) => {
    btn.onclick = () => {
      segments.splice(parseInt(btn.dataset.i, 10), 1);
      renderSegments();
    };
  });
}

function addSegment() {
  const start = parseTs($("seg-start").value);
  const end = parseTs($("seg-end").value);
  if (isNaN(start) || isNaN(end)) {
    alert("Please set both a start and an end.");
    return;
  }
  if (end <= start) {
    alert("End must be after start.");
    return;
  }
  segments.push({ start, end });
  segments.sort((a, b) => a.start - b.start);
  $("seg-start").value = "";
  $("seg-end").value = "";
  renderSegments();
}

// --- clip job --------------------------------------------------------------

async function createClip() {
  $("status-card").classList.remove("hidden");
  $("download-link").classList.add("hidden");
  $("create-btn").disabled = true;
  setStatus("Submitting job…", "", 5);

  let jobId;
  try {
    const res = await fetch("/api/clip", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: currentUrl, segments }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    jobId = (await res.json()).job_id;
  } catch (e) {
    setStatus("Failed to start: " + e.message, "error");
    $("create-btn").disabled = false;
    return;
  }
  pollJob(jobId);
}

const PROGRESS = { queued: 10, downloading: 40, clipping: 75, done: 100, error: 0 };

async function pollJob(jobId) {
  try {
    const res = await fetch(`/api/jobs/${jobId}`);
    const job = await res.json();
    const pct = PROGRESS[job.status] ?? 50;

    if (job.status === "done") {
      setStatus(job.message || "Done", "done", 100);
      const link = $("download-link");
      link.href = job.download_url;
      link.classList.remove("hidden");
      $("create-btn").disabled = false;
      return;
    }
    if (job.status === "error") {
      setStatus("Error: " + job.message, "error", 0);
      $("create-btn").disabled = false;
      return;
    }
    setStatus(job.message || job.status, "", pct);
    setTimeout(() => pollJob(jobId), 1000);
  } catch (e) {
    setStatus("Lost connection to server: " + e.message, "error");
    $("create-btn").disabled = false;
  }
}

function setStatus(text, cls = "", pct = null) {
  const el = $("status-text");
  el.textContent = text;
  el.className = cls;
  if (pct !== null) $("progress-bar").style.width = pct + "%";
}

// --- wiring ----------------------------------------------------------------

$("load-btn").onclick = loadVideo;
$("url").addEventListener("keydown", (e) => { if (e.key === "Enter") loadVideo(); });
$("set-start").onclick = () => {
  if (player) $("seg-start").value = fmt(player.getCurrentTime());
};
$("set-end").onclick = () => {
  if (player) $("seg-end").value = fmt(player.getCurrentTime());
};
$("add-seg").onclick = addSegment;
$("create-btn").onclick = createClip;

// --- keyboard shortcuts ----------------------------------------------------

function seekBy(delta) {
  if (!player || !player.getCurrentTime) return;
  player.seekTo(Math.max(0, player.getCurrentTime() + delta), true);
}

function jumpToFraction(frac) {
  if (!player || !player.getDuration) return;
  player.seekTo(player.getDuration() * frac, true);
}

function changeVolume(delta) {
  if (!player || !player.getVolume) return;
  player.unMute();
  player.setVolume(Math.min(100, Math.max(0, player.getVolume() + delta)));
}

function togglePlay() {
  if (!player) return;
  const state = player.getPlayerState();
  if (state === YT.PlayerState.PLAYING) player.pauseVideo();
  else player.playVideo();
}

document.addEventListener("keydown", (e) => {
  // don't hijack typing in text fields
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea") return;
  if (!playerReady || !player) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;

  let handled = true;
  switch (e.key) {
    case " ":
    case "k": togglePlay(); break;
    case "ArrowRight": seekBy(5); break;
    case "ArrowLeft": seekBy(-5); break;
    case "l": seekBy(10); break;
    case "j": seekBy(-10); break;
    case "ArrowUp": changeVolume(10); break;
    case "ArrowDown": changeVolume(-10); break;
    case ">": case ".": stepSpeed(1); break;
    case "<": case ",": stepSpeed(-1); break;
    case "m": player.isMuted() ? player.unMute() : player.mute(); break;
    case "[": $("seg-start").value = fmt(player.getCurrentTime()); break;
    case "]": $("seg-end").value = fmt(player.getCurrentTime()); break;
    default:
      if (/^[0-9]$/.test(e.key)) jumpToFraction(parseInt(e.key, 10) / 10);
      else handled = false;
  }
  if (handled) e.preventDefault();
});
