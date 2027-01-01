# System map (read this instead of the whole project)

Song in, 30-60 s vertical ASCII video (1080x1920) out. Python 3.11 backend, React page, SQLite, ffmpeg. Local only.
README.md is for the user (install, settings, usage). Open only the files named for your task. Keep this map current
when structure changes; leave out details the code already says.

## Flow
web form / CLI -> `Video` row -> `prepare` job -> user picks clip and style -> `render` job -> mp4 -> links -> insights

1. `api/videos.py` creates the row and enqueues; `worker.py` runs `jobs.py: Runner.<kind>` (prepare, styles, preview, render)
2. `pipeline.py: Project.prepare` runs `STAGES` in order, each cached as files in `data/work/<id>/` + `stages.json`:
   ingest, song, proxy, audio, separate, lyrics, align, analyze, clip_pick
3. `Project.clip()` collects everything into `compose.Clip`; `compose.render` pipes frames into ffmpeg

## A frame (`compose.Composer`)
- `cells(src, f)`, in frame order -> `Cells(chars, color)`; `paint(cells, f)`, any thread -> RGB
- top: video -> `AsciiRenderer.to_cells`; generated object -> `Scene.draw` -> `AsciiRenderer.scene_cells`;
  word art -> the same, with the phrases as the object's characters (`AsciiRenderer(words=…)`) + lyric `Caption`;
  `full_ascii` -> the same `Caption` as subtitles (`shade`)
- then `EndCard`, `Hud`, `TabBar`, `CodePanel`, `HandleTag`, `Window`
- `Frame` (`frame.py`) holds time, beat, energy and palette of one frame, precomputed in `envelopes.py`

## Where to change what (paths in `asciivid/` unless noted)
| To change | Files |
|---|---|
| look of the letters, colours | `render/ascii.py`, `styles.py`, `styles/*.yaml` |
| beat effects | `render/effects.py` (subclass + `@register`, then list in a style) |
| fly-in intro (large characters fly into place) | `render/flyin.py`, per video `Video.fly_in` -> `Request.fly_in` -> `Clip.fly_in` |
| generated objects: what exists | `objects/*.yaml` (3D recipes), `objects/models/*.glb` (bundled models, CC BY: credit in caption), `objects.py` (lookup, aliases, image cut-out), `model3d.py` (.glb reader) |
| generated objects: shapes, build animation, sky, camera | `render/scene.py` (`clouds` = shapes, `_join` = build timing, `_object` = drawing) |
| text in the corner, handle, tab bar | `render/hud.py`; moved HUD block, subtitles, own text: `Video.places` (`hud`, `subtitles`, `note`), `Video.note` (drawn by `HandleTag`, not in previews) |
| code panel text (displayed, never run) | `codegen.py`, `templates/code/*.j2`, `templates/verbs/*.yaml`; `Video.real_code` = `codegen.real_script` (the app's own source) |
| code panel drawing, lyric highlight, scrolling | `render/codepanel.py`, `script.py`, `timeline.py` |
| lyrics: finding, word timing | `lyrics.py`, `align.py` |
| beats, sections, clip suggestions | `analyze.py`, `clip_pick.py` |
| downloads, formats, ffmpeg | `ingest.py`, `media.py`, `separate.py`, `audio.py`, `sync.py` |
| options | `config.py` + `config.yaml` (keep both in step); UI subset in `api/system.py` |
| database fields | `db.py` (new columns are added to old databases automatically; give a scalar default) |
| request bodies, JSON of a video | `api/schemas.py` + types in `frontend/src/api.ts` |
| YouTube/Instagram numbers | `insights/`, `api/insights.py`; Channel page: `service.channel` (every short, live), `stats.advice` (per platform), `service.song_ideas` (Gemini, `gemini.py`), `frontend/src/pages/Channel.tsx` |
| command line | `cli.py` |
| page: new video / pick a clip / result | `frontend/src/pages/NewVideo.tsx`, `video/ClipStep.tsx`, `video/Ready.tsx`, `video/Published.tsx` |
| page: object fields, lyric and video sync | `frontend/src/video/ObjectFields.tsx`, `SyncEditor.tsx` + `sync.ts` |
| word art (object written with words) | `render/wordart.py` (phrases, text stream, sung line), `render/ascii.py: scene_cells`, `assets/words/`, `frontend/src/pages/WordArt.tsx`; `Video.word_art` = lyrics, love or own |
| part of the video shown (crop frame) | `compose.crop_box`, `frontend/src/video/CropFrame.tsx`; `Video.crop` = x, y, zoom |

## Lyric code (3D code editor: page `/lyric-code`, `asciivid render song.mp3 --editor`)
`Video.editor` -> `Request.editor` -> `Clip.editor`: only a song, no picture; everything else (clip step, previews, publish)
is the normal pipeline, `lyrics_mode` is always `full_ascii`. `compose.render` then uses `render/editor3d.py: Editor3D`
in place of `Composer` (same `frame`/`cells`/`paint`/`cover_time`). `editor_code.py` turns sung lines into code by rules;
`matrix(i)` is the camera (plane in em -> px), `_camera` follows the cursor, `_typed` draws the line being sung,
`_focus` is light and lens blur. Colours: `styles/editor/*.yaml` (`styles.editor_looks()`, not in `presets()`).
`Video.no_ai` (default on that page) skips Demucs and Whisper: lyrics from the text or LRCLIB, words timed by length.
`PUT /videos/{id}/listen` turns it off for a prepared song. Sped-up songs: `align.to_this_version` finds the speed and shift of
the line times from the vocals (only when one speed clearly wins, seldom without Demucs); by hand: `sync.ts: stretchAll`.

## Four kinds of input
| | `Video` row | `pipeline.Request` |
|---|---|---|
| video with its own sound | `source` | `source`; picture follows the sound, or plays back and forth over `video_start`..`video_end` when an end is set |
| video + other song | `source`, `song_source` | `source`, `song`; picture plays back and forth between `video_start` and `video_end` (0 = file end; `compose.read_frames`) |
| lyric code: song only | `source`, `editor` | `song` = row's `source`, `editor=True`; no picture file (`Video.only_song`, also true for objects) |
| generated object + song | `source`, `object_text` / `object_image` / `object_caption` | `song` = row's `source`, `object=Wanted`; no picture file |

`jobs.project_for` translates between the two.

## Generated objects
Lookup order: uploaded image or .glb model (`object_image` = object.png / object.glb), recipe, bundled model, emoji name (bundled Noto
font, offline); unknown words are refused up front. A model's steps are its materials (`model3d.steps`).
"spaceship : flying through space": the words after the colon pick a scene (`objects.SCENES`, now only `flight`), by
Gemini once when the object is saved (`pick_scene`, stored in `Video.object_scene`), keywords without a key; `Scene.away`,
`_warp`, `_planets` draw it after the build.
"rose, tulips and lily" is a `group` (`Found.parts`, at most 4): `scene.group_clouds` places them in a ring (in a row when
all are flat) and builds them one after another.
Images and emoji become a solid relief (outline, shape, colours) that swings; recipes turn fully around. A recipe step
has `build: grow|draw|pop|drop`, a `share` of the time and `parts` with a `shape`: lathe, ball, gift, cut, spiral, beads.
The build takes `BUILD` (72 %) of the clip, steps start on beats. Previews squeeze the whole build into their few
seconds. Style `starlight` has `materials: true` (characters per material); other styles use their own characters.

## Rules
- Rendering must be a pure function of the frame number and seed. Previews and final video share all code.
- The lyric-to-code link is recovered from the script text, so users can edit the script.
- Anything that changes the picture must be in the preview `stamp` (`api/videos.py`) and the key in `Project.script`.
- `data/` is the user's: never touch it in tests. Tests use a temporary folder and no network.

## Check
`.venv/bin/python -m pytest -q` (2 min; one area: `tests/test_objects.py`), `.venv/bin/ruff check .`,
`cd frontend && npm run build` (the server serves `dist/`). Restart `asciivid up` after Python changes.
