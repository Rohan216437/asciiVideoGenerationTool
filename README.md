# ASCII Lyric Studio

Turns a song video into a 30 to 60 second vertical short (1080x1920):

- **top:** the video redrawn in coloured characters that react to the beat
- **middle:** an editor tab bar with your Instagram handle
- **bottom:** a fake code editor. The lyrics are comments in the code and light up word by word as they are sung
- **end:** a short "follow @you" card

Or leave the code out and let the picture fill the whole screen; the lyrics then come as subtitles. The song can be the video's own or a different one.
The picture can also be a **generated object**, such as a Christmas tree that is built step by step while the song plays.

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

1. **New video:** upload a file or paste a link. For another song, choose "A different song" and give a second file or
   link. Then choose the layout: lyrics as code, or full-screen ASCII. Lyrics are optional: without them the app asks
   LRCLIB, then transcribes the vocals.
2. **Pick a clip:** choose one of three suggested parts or drag your own, compare styles, preview 5 seconds, fix words
   or code if needed. Drag the frame under "The part of the picture" to choose which part of the video is shown, for example to leave out
   lyrics that are written in it. The X and Y sliders under the preview put your username anywhere on the screen, and the same for the song
   name, beat and letters, and (full screen) the lyrics; press "Preview 5 s" to see those two. "Your text on the
   video" adds your own caption, movable like the username. "Letters fly in at the start" begins the video with
   every character large, flying into its place, until the picture stands (2.5 s). If song, lyrics
   and video do not fit together, see [Matching song, lyrics and video](#matching-song-lyrics-and-video).
3. **Render**, download, and upload it to YouTube and Instagram.
4. **Paste both links.** After you confirm, the local mp4 is deleted and the page switches to the platform players.

After a render the source video and stems are deleted. Changing a finished video downloads a link again, or asks for
your original file once more. Word timings are kept either way, and a separate song stays until you publish.

### A generated object instead of a video

On **New video**, choose "A generated object", say what to draw, and give the song: a file or the link of its video. Only
the sound and the lyrics are used from it.

- **Christmas tree, snowman, rocket:** real 3D, built part by part and turning all the way around.
- **16 flowers:** rose (also "flower"), tulips, lily, sunflower, peony, orchid, daisies, daffodils, poppies, iris,
  hibiscus, hydrangea, lavender, water lily, cherry blossom and a flower bouquet. Real 3D models from
  [vinish.dev](https://vinish.dev/free-3d-models/flowers) under CC BY 4.0: "Copy caption" adds the credit line they need
  ([`objects/models/CREDITS.md`](objects/models/CREDITS.md)). More `.glb` files dropped in that folder are found by
  their file name.
- **About a thousand other things by name** (guitar, butterfly, car, pizza), in English. They come from the Noto emoji font
  and appear as outline, shape, then colours. Everything works offline.
- **Your own image:** it is cut out from its background and built up the same way. A plain background or a transparent
  png works best.
- **Your own 3D model (.glb):** use it like an image. It keeps its colours and textures and turns all the way around.
  Each material is one build step, lowest first: a big single part (a stem) grows upwards, many similar parts (petals)
  pop up one after another. Compressed models (Draco, meshopt) are refused; export them again as a plain .glb.

- **A scene after a colon:** "spaceship : moving into the space universe". After it is built, the object flies on
  through space: the ground falls away, stars stream past and planets drift by. Claude reads the words once, when you
  save (Gemini, with `GEMINI_API_KEY` in `.env`; `objects.scene_llm` in `config.yaml` turns it off). Without a key, words
  such as space, fly or universe choose it. Flight is the only scene so far; it works in letters and in word art.
- **Several together:** "rose, tulips and lily" (also `&`, `+`, up to 4). They stand side by side like a bouquet, turn
  together, and are built one after another. Works in letters and in word art.

The text below the object is optional. The object is finished after about 70 % of the clip. In the next step you can
draw something else without analysing the song again; previews build it faster, so that you see all of it.
The style "Starlight" is made for objects, but every style works.

**Add your own 3D object:** copy a file in [`objects/`](objects). Each step has a way to `build` (grow, draw, pop or drop),
a `share` of the time, and parts made of simple shapes. It shows up after a restart.

### Word art: an object made of words

The **Word art** tab builds the object from words instead of letters, like a flower made of "I love you". Choose the
object (a flower by default, but any object above works), what it is written with, and the song:

- **I love you** in 84 languages ([`assets/words/i-love-you.tsv`](assets/words/i-love-you.tsv), add your own lines);
- **the lyrics**, in short pieces, from the part of the song you pick;
- **your own words**, one phrase per line.

The object is drawn on the same character grid as in letters, so it is just as sharp, but its characters spell the
phrases along each row ("I love you · Te amo · …"), drifting slowly. The line being sung is written below it. Word art
always fills the screen and has no code panel.

Phrases that cannot sit one letter per cell are left out: Arabic, the Indian scripts, Thai, Lao, Khmer and Burmese join
or stack their letters, and Chinese, Japanese and Korean are twice as wide as a cell.

### Matching song, lyrics and video

The song never moves; lyrics and video are placed against it. "Play together" plays the song with the video and the
current line, also at half speed. Below it is a timeline with the beats, a curve that rises where somebody sings, the
lyrics, and the shots of the video.

- **Lyrics:** drag a line or a single word. Or choose "Tap the words" and press space on every word as you hear it. If
  everything is early or late by the same amount, move all lyrics at once. Save before you render.
- **Video** (only with a different song): drag it, or set where it starts. "Match cuts to the beat" moves it by at most
  half a beat, so that as many cuts as possible land on one. A video shorter than the song plays backwards when it ends, then forwards again, until the song is over.
  "End at" sets where it turns back, to leave out a black or broken ending. A video with its own sound (upload or
  link) can show another part of its picture: tick "Show another part of the video" and set from and to.

Bluetooth headphones play late, so use a cable or speakers for tapping. Lip movements of another song cannot be
matched; only the cuts and the moment can.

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
asciivid render video.mp4 --song "https://…" --video-start 40 --lyrics-mode full_ascii --tag 0.5 0.1
asciivid render "https://…" --object "christmas tree" --caption "MERRY CHRISTMAS"
asciivid render song.mp3 --object-image cat.png --style starlight
asciivid styles
asciivid demo            # renders a generated song, to check the installation
```

### Lyric code: the song typed in a 3D editor

The **Lyric code** page needs only a song. The lyrics are typed as code on a tilted screen: each word appears in a glowing
box when it is sung, the camera follows the cursor, and lines far from it blur. "but I still love you" becomes
`but.I.still("love you");`, by fixed rules.

No AI is involved unless you ask for it. Lyrics come from your text or from LRCLIB, a free lyrics database, and the picture
is drawn by code. For the moment each word appears you choose:

- **Without AI** (default): lines start at the times of the synced lyrics, words are spread by their length, usually within
  half a second. With plain lyrics that have no times it only fits roughly, so paste a timed `.lrc` or move the lines by hand.
- **Listen to the singing**: a speech model on your computer finds each word. Slower and more exact.

Sped-up or slowed songs: synced lyrics are usually made for the original speed, so choose **Listen to the singing**. The
speed difference is then found and corrected. For a song prepared without AI, use **Speed** or **Listen to the singing
instead** under "Match song and lyrics".

In the terminal: `asciivid render song.mp3 --editor --title "Song" --artist "Name" --style editor-rose` (`--listen` for the
speech model). Colours are files in [`styles/editor/`](styles/editor).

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

**The Channel page** lists every short on the connected channel: views, likes, comments, new subscribers and how much
of it people watch, with its title, description and tags, and for the shorts made here the song, layout, style and
object, and the reel's Instagram views, likes and saves. On top it says, for YouTube and Instagram apart, what to make
more and less of: layouts, pictures, styles, artists and parts of the song whose shorts get clearly more (or fewer)
views than your average, plus your stand-outs. **Suggest new songs** asks Gemini (`GEMINI_API_KEY` in `.env`, free
tier) for 8 songs you have not made yet, from how each of yours did, with the platform and layout to use. Shorts younger than 3 days and groups
of a single short are left out of the comparisons. It costs about 3 units of the 10,000 YouTube allows a day.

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
strokes: 0.5                    # | / \ and - along the lines of the picture: 0 = never, 0.5 = edges, 1 = everywhere
color_mode: duotone             # source, full, mono, duotone or palette
palettes:                       # effects and sections switch between these
  - {colors: ["#03121f", "#0f6ea8", "#d8f6ff"], accent: "#5fd0ff"}
effects:
  pulse: {amount: 0.2}
  shockwave: {amount: 0.5}
verbs: tender                   # a file in templates/verbs
hud_stat: energy
```

`color_mode: source` leaves the colours of the video alone, as in `lyric-letters` and `binary`. `full` starts from them, but
brightens them and lets them move with the music.

All fields are described in [`asciivid/styles.py`](asciivid/styles.py).

**Effects** are small classes in [`asciivid/render/effects.py`](asciivid/render/effects.py): subclass `Effect`, decorate
it with `@register("name")`, override the hooks you need and list it in a style.

**The code panel** comes from `templates/code/*.py.j2` and the phrases in `templates/verbs/*.yaml`: a script written for
the song, which is never run. Tick **Show the app's real code** on the clip page to show instead this app's own source
of the functions that drew the video (`codegen.real_script`), with the lyrics as comments between its lines.

Some styles flash on the beat. Lower `pulse` and `glitch` for very fast songs, as flashing can affect people with
photosensitive epilepsy.

## If something goes wrong

| | |
|---|---|
| A download fails | Update yt-dlp first: `pip install -U "yt-dlp[default]"`. Or upload the file instead. |
| Wrong or missing lyrics | Paste them under "Replace lyrics". |
| Words light up at the wrong moment | Move them or tap them in under "Match song", or type times under "Word timings", or choose a larger model for word timing in the settings. |
| "The worker is not running" | Start the app with `asciivid up`. |
| Numbers stop | See the Connections page; the login may have expired. |

Interrupted or failed videos keep their files, and "Retry" continues from the last finished step.

## Development

[`CLAUDE.md`](CLAUDE.md) is a one-page map of the whole system: what happens in which order, and which file to open for
which change. Claude Code reads it by itself.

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

The bundled JetBrains Mono and Noto Color Emoji fonts are under the SIL Open Font License (`assets/fonts/OFL.txt`).
