# ASCII Lyric Studio

Turns a song video into a 30 to 60 second vertical short (1080x1920):

- **top:** the video redrawn in coloured characters that react to the beat
- **middle:** an editor tab bar with your Instagram handle
- **bottom:** a fake code editor. The lyrics are comments in the code and light up word by word as they are sung
- **end:** a short "follow @you" card

You upload the result to YouTube and Instagram yourself, paste the two links into the app, and it deletes the local
file and collects the numbers.

Everything runs on your own computer. Only use songs and videos you have the right to use.

## Install

You need **Python 3.11 or 3.12**, **ffmpeg** and **Node.js 20+** (builds the web page, and yt-dlp uses it for YouTube).

| | |
|---|---|
| macOS | `brew install python@3.11 ffmpeg node` |
| Windows | `winget install Python.Python.3.11 Gyan.FFmpeg OpenJS.NodeJS.LTS` |
| Ubuntu / Debian | `sudo apt install python3.11 python3.11-venv ffmpeg`, and Node.js from [nodejs.org](https://nodejs.org) |

Then, in this folder:

```bash
python3.11 -m venv .venv            # Windows: py -3.11 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e ".[ml]"
cd frontend && npm install && npm run build && cd ..
cp .env.example .env                # Windows: copy .env.example .env
asciivid doctor                     # says what is missing
```

`[ml]` adds PyTorch, Demucs, stable-ts and faster-whisper (a few GB). Without it the app still runs, with simpler word
timing and no transcription, and says so. Models are downloaded on first use and kept in your user cache.

**NVIDIA GPU (optional).** Install the CUDA build of PyTorch before the `pip install -e` line. Pick the command for your
driver on [pytorch.org](https://pytorch.org/get-started/locally/), for example:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

The GPU is found automatically. Everything also works on the CPU.

## Run

```bash
asciivid up
```

Open <http://localhost:8000>. This starts the web server and the worker. To run them separately, use `asciivid api` and
`asciivid worker`.

**First, set your Instagram handle** on the Settings page (or `brand.handle` in `config.yaml`).

1. **New video:** upload a file or paste a link. Lyrics are optional: without them the app asks LRCLIB, then transcribes
   the vocals.
2. **Pick a clip:** choose one of three suggested parts or drag your own, compare styles, preview 5 seconds, fix words
   or code if needed.
3. **Render**, download, and upload it to YouTube and Instagram.
4. **Paste both links.** After you confirm, the local mp4 is deleted and the page switches to the platform players.

After a render the source video and stems are deleted. Changing a finished video downloads a link again, or asks for
your original file once more. Word timings are kept either way.

### Docker

```bash
cp .env.example .env
docker compose up --build
```

Videos live in the `data` volume; use the download button to get them out. To set options, edit `config.yaml` and
restart.

### Command line

```bash
asciivid render song.mp4 --title "Song" --artist "Artist" --handle yourhandle
asciivid render "https://…" --lyrics song.lrc --style ice --pick 2
asciivid render song.mp4 --start 62.5 --length 45 --preview
asciivid styles
asciivid demo            # renders a generated song, to check the installation
```

## Settings

[`config.yaml`](config.yaml) lists every option with an explanation. The Settings page covers the common ones; its
changes are stored in `data/settings.yaml` and win over `config.yaml`. Secrets belong in `.env`.

| Variable | For |
|---|---|
| `ASCIIVID_DATA` | another data folder |
| `ASCIIVID_CONFIG` | another config file |
| `ASCIIVID_ALLOWED_HOSTS` | extra host names the app answers to, separated by commas |

The app has no login, so it only answers on `localhost`. To reach it from your phone at home, run
`asciivid api --host 0.0.0.0` and set `ASCIIVID_ALLOWED_HOSTS=192.168.1.20` (your computer's address). Anyone in that
network can then use it. Do not put it on the internet.

**Claude pseudo-code (optional, off).** Run `pip install -e ".[ml,llm]"`, put an `ANTHROPIC_API_KEY` in `.env` and switch
on "Let Claude write the pseudo-code". The lyrics of the clip are then sent to the Claude API, which costs a little per
video. Any problem falls back to the built-in phrases.

## Connect YouTube (for the numbers)

1. Create a project at [console.cloud.google.com](https://console.cloud.google.com).
2. Under **APIs & Services → Library**, enable **YouTube Data API v3** and **YouTube Analytics API**.
3. Set up the **OAuth consent screen**: user type *External*, and add the scopes `youtube.readonly` and
   `yt-analytics.readonly`.
4. **Publish the app ("In production").** While it is in "Testing", Google ends the login after 7 days. For personal
   use you do not need Google's verification. When you log in you will see "Google hasn't verified this app": choose
   *Advanced*, then continue.
5. Under **Credentials → Create credentials → OAuth client ID**, choose *Web application* and add this redirect URI:
   `http://localhost:8000/api/connections/youtube/callback`
6. Put the client id and secret into `.env` as `YOUTUBE_CLIENT_ID` and `YOUTUBE_CLIENT_SECRET`, and restart the app.
7. On the Connections page, press **Connect YouTube** and choose the channel you upload to.

Analytics (watch time, retention) lag about two days behind the view counts.

## Connect Instagram (for the numbers)

1. In the Instagram app, switch to a **professional account** (Settings → Account type → Creator). It is free.
2. At [developers.facebook.com](https://developers.facebook.com/apps), create an app of type *Business* and add the
   product **Instagram**. Choose **API setup with Instagram login**, not the Facebook login variant.
3. Under **App roles → Roles**, add your account as an **Instagram tester**. Accept the invitation on Instagram under
   Settings → Website permissions → Apps and websites → Tester invites. The app can stay in development mode.
4. Then use one of these:

   **A. A token from the dashboard (simplest).** On the *API setup with Instagram login* page, press **Generate token**
   next to your account. In the app: Connections → Instagram → *Use a token from the Meta dashboard*.

   **B. The login button.** Under *Set up Instagram business login*, add the redirect URL
   `https://localhost:8000/api/connections/instagram/callback`. Put the **Instagram app ID** and secret from that page
   (not the ones of the Facebook app) into `.env` as `INSTAGRAM_APP_ID` and `INSTAGRAM_APP_SECRET`, and restart. Meta
   only accepts https, and nothing answers there, so after logging in the browser shows an error page. Copy its
   address into the app.

Tokens last about 60 days and are renewed automatically while the app runs now and then. Menus at Google and Meta move
around; the names above may differ slightly.

Numbers are collected every 3 hours in a video's first week, then daily, while the app is running. Tokens are stored
encrypted with the `FERNET_KEY` in `.env`. If you lose that key, just connect again.

## Add a style

Copy a file in [`styles/`](styles). The file name is the style's name, and it shows up after a restart.

```yaml
label: Deep sea
description: Slow blues
charset: " .:-=+*#%@"           # light to dense
color_mode: duotone             # full, mono, duotone or palette
palettes:                       # effects and sections switch between these
  - {colors: ["#03121f", "#0f6ea8", "#d8f6ff"], accent: "#5fd0ff"}
effects:
  pulse: {amount: 0.2}
  shockwave: {amount: 0.5}
verbs: tender                   # a file in templates/verbs
hud_stat: energy
```

All fields are described in [`asciivid/styles.py`](asciivid/styles.py).

**Effects** are small classes in [`asciivid/render/effects.py`](asciivid/render/effects.py): subclass `Effect`, decorate
it with `@register("name")`, override the hooks you need and list it in a style.

**The code panel** comes from `templates/code/*.py.j2` and the phrases in `templates/verbs/*.yaml`.

Some styles flash on the beat. Lower `pulse` and `glitch` for very fast songs, as flashing can affect people with
photosensitive epilepsy.

## If something goes wrong

| | |
|---|---|
| A download fails | Update yt-dlp first: `pip install -U "yt-dlp[default]"`. Or upload the file instead. |
| Wrong or missing lyrics | Paste them under "Replace lyrics". |
| Words light up at the wrong moment | Fix them under "Word timings", or choose a larger model for word timing in the settings. |
| "The worker is not running" | Start the app with `asciivid up`. |
| Numbers stop | See the Connections page; the login may have expired. |

Interrupted or failed videos keep their files, and "Retry" continues from the last finished step.

## Development

```bash
pip install -e ".[ml,llm,dev]"
pytest                          # includes a full render of a generated 10 second clip
ruff check .
asciivid api --reload           # and, in another terminal: asciivid worker
cd frontend && npm run dev      # http://localhost:5173, forwards /api to port 8000
```

| | |
|---|---|
| `asciivid/pipeline.py` | the stages of one video, each cached in its work folder |
| `asciivid/{ingest,audio,separate,lyrics,align,analyze,clip_pick,codegen}.py` | one file per stage |
| `asciivid/timeline.py` | what the highlight bar does when |
| `asciivid/compose.py`, `asciivid/render/` | drawing: ASCII panel, code panel, HUD, end card |
| `asciivid/jobs.py`, `asciivid/worker.py` | job queue and worker process |
| `asciivid/insights/`, `asciivid/api/` | YouTube and Instagram, web API |
| `frontend/` | React page |

The bundled JetBrains Mono font is under the SIL Open Font License (`assets/fonts/OFL.txt`).
