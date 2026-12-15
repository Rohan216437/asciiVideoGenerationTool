# Project: ASCII Lyric Studio

Build a local web app that turns a song video into a 30–60 second vertical (1080x1920)
short for YouTube Shorts / Instagram Reels:

- TOP HALF: the source video re-rendered as COLORED ASCII art that reacts to the beat
- MIDDLE: an editor tab bar that shows my Instagram handle (branding / anti-piracy)
- BOTTOM HALF: an animated CODE EDITOR showing Python code that "generates" the video,
  with a highlight bar moving line by line as if the code is executing. The song's lyrics
  live inside the code as comments; when a lyric is sung, the bar sits on that line and
  the words light up word by word in sync with the vocals.
- END: a ~3 second end card asking viewers to follow me
- Audio: the original song audio for the chosen segment

Visual reference: a dark terminal/IDE look. The ASCII panel has a small HUD (timestamp
top-right, handle + title + a live stat bottom-left). The code panel has a tab bar with a
filename like `no_surprises.py` on the left and `running · 30 fps` in green on the right,
syntax-highlighted monospace code, and a translucent highlight bar with a bright left edge
marker on the "executing" line.

I upload finished videos to YouTube and Instagram MANUALLY. Afterwards I paste the two
links into the app. The app then deletes the local video file, plays the video from the
platform embed, and shows insights pulled from the YouTube and Instagram APIs.

Runs on my own computer (Windows/macOS/Linux). NVIDIA GPU optional; everything must also
work on CPU (slower is fine).

## Stack
- Backend: Python 3.11, FastAPI, SQLModel + SQLite, APScheduler.
- Worker: a separate process that takes jobs from a `jobs` table (no Redis). Default 1 job
  at a time, configurable. Stage + percent progress written to DB; frontend uses SSE.
- Frontend: React + Vite + TypeScript + Tailwind, Recharts (charts), wavesurfer.js
  (waveform + region selection).
- Media/ML: ffmpeg/ffprobe, yt-dlp, Demucs (htdemucs, 4 stems), stable-ts (forced
  alignment), faster-whisper (fallback transcription), librosa, numpy, Pillow,
  Pygments (syntax highlighting for the code panel).
- Config: config.yaml (all options documented) + .env for secrets.
- README with local install steps (incl. ffmpeg + optional CUDA) and docker-compose.

## 1. New video flow (UI: "New Video" page)
Inputs: upload a video file OR paste a URL (yt-dlp, best <=1080p); optional lyrics text or
.lrc file; optional artist + title; optional style choice (default "auto").

Stages (each cached in a per-job work dir, so retries skip finished stages):
1. ingest – download/copy, ffprobe, convert to constant fps if variable.
2. audio – extract 44.1kHz WAV.
3. separate – Demucs htdemucs 4-stem -> vocals.wav and drums.wav.
4. lyrics – priority: user text/.lrc -> LRCLIB API
   (https://lrclib.net/api/get?artist_name=&track_name=&duration=, prefer syncedLyrics)
   -> faster-whisper transcription of vocals.wav. Strip tags like [Chorus].
5. align – word timings for the FULL song: stable-ts forced alignment of the lyrics text
   against vocals.wav (use LRC line times to constrain/validate if present). Enforce
   monotonic times, min word length 80ms, flag low-confidence words. Save words.json.
   UI lets me edit word timings in a table and re-render without re-aligning.
6. analyze – beats, downbeats, tempo, onset strength, RMS (from drums.wav for beats,
   full mix for energy), section boundaries. Save analysis.json.
7. clip_pick – automatic segment selection (see section 2). Then pause at status
   "awaiting_clip" so I can confirm/adjust (config option auto_approve_clip: false).
8. codegen – build the code panel script for this video (see section 6).
9. render – render only the chosen segment (see sections 3–6).
10. finalize – encode, save cover thumbnail, delete heavy files (see section 8).

## 2. Automatic clip picker
- Target length configurable: min 30s, max 60s, default 45s (end card included).
- Score every candidate window (step 0.5s) for each allowed length:
  - chorus score: lines that repeat in the lyrics (normalized + fuzzy match), plus
    repetition from a chroma self-similarity matrix
  - energy: mean RMS + onset density relative to the whole song
  - vocal presence: vocals-stem RMS ratio (avoid long instrumental parts)
  - penalties: starting or ending mid-line, instrumental gaps > 5s, cutting mid-word
- Snap start to ~0.3s before a lyric line start, preferring a downbeat; snap end to a line
  end / bar end. Audio fades: in 0.3s, out over the end card.
- Return the top 3 candidates with a short reason ("chorus, high energy").
- UI: waveform of the whole song with lyric line markers, the 3 candidates as colored
  regions, draggable region with start/length handles limited to 30–60s, the lyrics inside
  the selection shown live, and a "preview 5s" button that renders a quick low-res preview
  of the selection with the chosen style (both panels).

## 3. Layout (1080x1920, all sizes configurable)
- Outer frame: near-black background (#0b0d10) with a subtle rounded "window" border,
  like a screenshot of a dev tool.
- ASCII panel: y 0–1000.
  HUD inside it, small monospace, dim:
  - top-right: running time "t 06.90s" (orange accent)
  - bottom-left, 4 lines: "@<handle>", song title in lowercase, one live stat that changes
    per style (e.g. "beat 0.82", "energy 64 %", "hue 212°"), "letters <count of visible
    non-space characters this frame>".
- Tab bar (the handle band): y 1000–1060, slightly lighter background.
  Left: filename "<song_title_snake_case>.py". Center: "@<handle>" (from config) in the
  palette accent color, so the handle always sits between the ASCII and the code.
  Right: "running · 30 fps" in green (fps = actual output fps).
- Code panel: y 1060–1920.
- Optional (config, default off): a faint moving watermark of the handle inside the ASCII
  panel that changes position every few seconds so it is hard to crop out.

## 4. ASCII renderer (top panel)
- Read source frames via ffmpeg rawvideo pipe for the selected segment only.
- Fit into the panel: "cover" (crop, default) or "contain".
- Grid: configurable columns (default 140), rows derived from glyph aspect ratio.
- Per cell: area-averaged RGB -> luminance -> character from the style's ramp;
  color = cell RGB adjusted by the style's color mode:
  full (original colors + saturation/gamma/contrast), mono, duotone (2-color gradient by
  luminance), palette (quantize to N palette colors). Brightness floor so dark areas show
  faint characters.
- Performance: pre-render a glyph atlas (each char as an alpha mask from a monospace TTF),
  compose frames with vectorized numpy (no per-character PIL drawing). Target >= 30 fps
  render speed at 140 columns on CPU.
- Optional temporal smoothing of luminance to reduce flicker.

## 5. Beat-reactive effects
Build per-frame envelopes from analysis.json: beat pulse (instant attack, exponential decay
~120ms), stronger downbeat pulse, onset strength, RMS energy, section-change events.
Effects (each toggled and given an intensity by the style):
- brightness/contrast pulse on beats
- color shift: rotate palette hue by N degrees per beat, or switch to the next palette
  color set on downbeats; smooth palette transition over 1 bar at section changes
  (e.g. verse -> chorus)
- character density boost (shift ramp index toward denser chars on beats)
- radial "shockwave" ring from the center on downbeats
- glitch: horizontal row offsets on the strongest onsets (rare, short)
- zoom pulse (1–3% scale on beats)
The code panel's highlight bar, the accent color of lyric words and the tab-bar handle
follow the current palette; the highlight bar's left marker flashes slightly on beats.

## 6. Code panel (bottom half) – the "how it's made" gimmick
### 6a. The script (codegen stage)
Generate one Python-looking script per video, saved as code_panel.py next to words.json
(editable in the UI before rendering). It is display-only and never executed. Build it
from templates in templates/code/*.py.j2 (Jinja2) with these parts, in order:
1. Imports: `import math`, `import numpy as np`, `from PIL import Image, ImageFilter`,
   `from asciivid import Frame, layout as L`.
2. Real constants of THIS render, each with a short plain-English comment, e.g.
   `DURATION = 45.0`, `TAU = 2 * math.pi`, `CROP = (140, 0, 1060, 803)  # the face and
   what's round it`, `BPM = 128.0  # one pulse per beat`, `COLS = 140`,
   `PALETTE = "neon-pink-blue"`, `CLIP = (62.4, 107.4)  # the part of the song we use`.
   Values come from the actual job (crop box, tempo, style, clip times).
3. The lyric function ("what the code panel reads (never run)"): a short poetic
   pseudo-code function named after the song, whose body holds the lyric lines of the
   clip as comments, e.g.

       def no_surprises():  # what the code panel reads (never run)
           while video.plays():
               helmet.fill(water, slowly)  # a lyric line here
               # another lyric line here

   Every lyric line in the clip gets its own code line (as a comment, or as a trailing
   comment after a pseudo-code statement). Pseudo-code statements come from a small
   template bank (loop/fill/sway/breathe/fade/swell style verbs, picked by seed and by the
   style), so they differ per video. Long lyric lines wrap onto continuation comment lines.
4. Real-looking helper functions taken from the actual renderer so the code feels
   genuine: `sample(img, x, y)` (bilinear sampling), `smooth(a, lo, hi)` (smoothstep),
   `setup(ctx)`, `frame(ctx, t)` with the ASCII mapping and beat pulse. Keep them short
   (8–20 lines each) and syntactically valid.
Optional (config, default off): use an LLM API key from .env to write the pseudo-code
statements of the lyric function so they match the song's imagery; fall back to the
template bank on any error.

### 6b. Rendering the editor
- Monospace font (JetBrains Mono or similar), ~26–30px, line height 1.45, left padding
  for indentation; no line numbers by default (config option to show them).
- Syntax highlighting with Pygments tokens mapped to a dark theme derived from the style
  palette: keywords pink/purple, names light gray, numbers/strings warm accent,
  comments dim gray-blue italic.
- Highlight bar: full-width translucent rectangle (palette accent at ~18% opacity) behind
  the "executing" line, plus a 4px solid left marker. It moves between lines with a fast
  ease (~120ms), never jumps instantly.
- Scrolling: the panel shows ~24 lines. Keep the bar about 35% down from the panel top;
  the code scrolls smoothly underneath it (ease, no snapping). Lines fade slightly toward
  the top and bottom edges of the panel.
- Fake cursor: a blinking block cursor at the end of the active line when idle.

### 6c. Execution timeline (what the bar does when)
Build a timeline for the clip before rendering:
- While a lyric line is being sung, the bar sits on that lyric's code line. Its words go
  from dim comment color to bright white/accent word by word using words.json timings,
  with a left-to-right fill across the active word and a slight glow.
- Between lyric lines (gaps, instrumental parts), the bar "executes" the surrounding code:
  it steps through lines one per beat (or per half-beat when tempo < 90 BPM), walking
  through the helper functions and loop, then arrives at the next lyric line ~1 beat before
  it is sung. If a gap is too short to reach it on beats, move directly with the ease.
- At the very start, the bar begins at the top (imports) and runs down quickly into the
  constants and the lyric function before the first lyric.
- Lyrics already sung stay bright; upcoming ones stay dim comment color.
- Config: lyrics_mode: "in_code" (default, as above) or "code_only" (no lyrics anywhere,
  the bar just steps through code on the beat).

### 6d. End card (last ~3s, configurable)
- ASCII panel: the image dissolves into noise, then the characters resolve into the text
  "FOLLOW @<handle>" in the current palette, pulsing on the beat.
- Code panel: the bar jumps to the end of the file, where a new line types itself out:
  `print("follow @<handle> for more songs in letters")`, then a terminal-style output line
  appears below it with that text in green. The tab bar's "running" changes to
  "done · exit 0".

## 7. Styles and variety
- A style = charset + color mode + palette(s) + beat effects + intensities + fonts +
  code theme + pseudo-code verb set + HUD stat. Stored as styles/*.yaml. Ship at least
  10 presets, e.g.: neon-pink-blue, matrix-green, sunset-duotone, ice, vhs-glitch,
  mono-paper, blocks (░▒▓█), binary (0/1), dense-classic, lyric-letters (ramp built from
  the letters of the song's own lyrics).
- "auto" style: pick a preset not used in the last N videos (config, default 5), then
  apply a random seed variation (hue offset, density, effect intensity within safe ranges)
  so the same preset never looks identical.
- Optional (config, default off): once insights exist, favor styles with higher average
  views (epsilon-greedy, epsilon 0.3).
- On the clip step, show 3 suggested styles as short previews and let me pick or re-roll.
- Store the style name + seed + all resolved parameters on the video record.

## 8. Output, lifecycle, deletion
- Encode: libx264 -preset veryfast -crf 18, yuv420p, source fps (default 30), AAC 192k
  audio, +faststart. Filename: <artist>-<title>-<style>-<date>.mp4 (letters, digits,
  dashes only).
- Statuses: queued -> downloading -> analyzing -> awaiting_clip -> rendering -> ready ->
  published.
- After a successful render, delete the source video, stems and full WAV immediately.
  Keep only small files: words.json, analysis.json, code_panel.py, style json, cover.jpg.
  If a render fails, keep the files until I retry or delete the job.
- "ready" videos: play from the local file, download button, "copy caption" button
  (template from config with {title} {artist} {handle}).
- I paste the YouTube link and/or Instagram link and click "Mark as published"
  -> confirm dialog -> delete the local mp4 -> status published.
  Config: require_both_links (default true).
- Settings page shows disk usage and warns about "ready" videos older than N days.

## 9. Insights (read-only API connections)
Connections page:
- "Connect YouTube": Google OAuth 2.0, scopes youtube.readonly + yt-analytics.readonly.
- "Connect Instagram": Instagram API with Instagram Login (professional account),
  scopes instagram_business_basic + instagram_business_manage_insights. Exchange for a
  long-lived token and auto-refresh it well before its ~60 day expiry.
- Store tokens encrypted (Fernet key in .env). Show a banner if a connection expires.

Linking a video:
- YouTube: accept any URL format (watch?v=, youtu.be, /shorts/), extract the video ID,
  verify it belongs to the connected channel.
- Instagram: accept a permalink, then find the media ID by paging
  /me/media?fields=id,permalink,shortcode,timestamp,media_product_type and matching
  the shortcode.
- "Find my recent uploads" button: list the last 20 uploads from each platform and
  suggest matches to unlinked videos (by upload time after render + song title in
  caption/title).

Metrics:
- YouTube Data API videos.list (statistics, snippet, contentDetails): views, likes,
  comments. YouTube Analytics API reports.query filtered to the video: views,
  estimatedMinutesWatched, averageViewDuration, averageViewPercentage, likes, shares,
  subscribersGained, daily breakdown, and the audience retention curve.
- Instagram /{media-id}/insights: views, reach, likes, comments, shares, saved,
  total_interactions, ig_reels_avg_watch_time, ig_reels_video_view_total_time,
  reels_skip_rate. Check current Meta docs for exact names; request metrics in groups,
  drop and log any metric the API rejects instead of failing. Do NOT use deprecated
  plays / impressions / video_views.
- Snapshots: APScheduler job every 3h for videos < 7 days old, daily after that, into a
  metrics_snapshots table (video_id, platform, metric, value, captured_at). Exponential
  backoff on rate limits; manual "refresh now" button.

Dashboard:
- Summary cards: total views per platform, videos published, avg watch %.
- Videos table: thumbnail, song, style, published date, YT views, IG views, avg view
  %, links; sortable and filterable.
- Video detail page: embedded player — YouTube iframe (youtube.com/embed/<id>),
  Instagram official embed (blockquote + embed.js; fallback "Open on Instagram" button
  if the embed fails); views-over-time chart per platform, YouTube retention chart, all
  metric cards, style + clip info used.
- Style leaderboard: average views at 24h and 7d per style, per clip type (chorus vs
  other), per beat effect, per lyrics_mode.
- CSV export of videos + latest metrics.

## 10. README setup guides
- Google Cloud project, enable YouTube Data API v3 + YouTube Analytics API, OAuth client
  (desktop/web), redirect URI. Note: apps left in "Testing" get refresh tokens that expire
  after 7 days, so set the consent screen to "In production" for personal use.
- Meta developer app with the Instagram API with Instagram Login product, redirect URI,
  adding my account as a tester, switching Instagram to a professional (Creator) account.

## 11. Quality
- Modular packages: ingest, audio, separate, lyrics, align, analyze, clip_pick, styles,
  codegen, render/ascii, render/codepanel, render/endcard, render/hud, compose,
  insights/youtube, insights/instagram, api, worker. Type hints throughout; renderer and
  effect interfaces so new styles/effects can be added as plugins.
- Code panel performance: pre-render each code line once per highlight state into
  cached RGBA strips; per frame only composite strips, the bar and the active-word fill.
- Clear errors in the UI (download failed, no lyrics found, alignment low confidence,
  token expired).
- Tests: ASCII mapping on a synthetic gradient, beat envelope generation, clip scoring on
  a synthetic repeated-lyrics song, codegen output parses with Python's `ast` module and
  contains every clip lyric line, execution timeline (bar is on the right lyric line at
  each word's start time, never moves backwards except at the end card), alignment
  post-processing, URL/permalink parsing, insights parsing with mocked API responses,
  and an end-to-end render of a 10-second generated test clip.
- Build in milestones and keep each one runnable:
  (1) CLI render pipeline (ASCII + code panel + HUD + end card),
  (2) clip picker + styles + beat effects,
  (3) web UI + job worker,
  (4) insights + dashboard.
