# How to build and view the cheetah

The cheetah is made by scripts: geometry, skeleton, coat, fur and movements. `web/` holds a finished build, so you can view it without building anything.

## View it

The page needs a web server, because browsers do not load modules and models from `file://`:

```
cd web
python3 -m http.server 8000
```

Then open <http://localhost:8000>. It needs a browser with WebGL 2 and makes no request to any other site.

| Address | What it does |
|---|---|
| `?clip=gallop` | starts with that movement and leaves the animal under your command: `idle`, `walk`, `trot`, `gallop`, `stalk`, `sit`, `lie` |
| `?q=high`, `?q=medium`, `?q=low` | fixed quality: up to 300,000, 150,000 or 70,000 hairs. Without it the page picks the quality itself |
| `?sun=16` | height of the sun in degrees (23 without it) |
| `?fps` | shows the frame rate and the JavaScript time per frame. The F key does the same |
| `?text` | loads `cheetah-model.txt`, the same model as text, for hosts that refuse `.glb` files. The page also falls back to it on its own |

## Folders

| Folder | Contents |
|---|---|
| `web/` | the viewer: `app.js` (scene, clips, order of the drawing passes), `fur.js` (hairs on the graphics card), `savanna.js` (plain, grass, trees, mound, sky, all made by code), `steer.js` (turning: the ground path is bent and every part of the body is set down on it), `life.js` (breathing, blinks, eyes, ears, tail tip, and the soft joins between clips), `brain.js` (what the animal decides to do and where it goes), `camera.js` (goes with the animal and round trees and the mound), `light.js`, `quality.js` (quality steps and the rule that picks one), `page.js` (panel, driving and measurements), the model, and three.js 0.188.0 in `lib/` |
| `cheetah.blend` | mesh, skeleton, weights, corrective shapes and still poses for Blender, textures packed inside |
| `scripts/paths.py` | where every folder is |
| `scripts/m2/` | shape: control cage, mesh, skeleton, skin weights, corrective shapes, fitting poses to photos |
| `scripts/m2b/` | surface: texture layout, coat, fur, export, and the Cycles and web comparison pictures |
| `scripts/m3/` | movement: gaits, sitting, lying, checks, films |
| `scripts/*.py` | measurements from the reference photos and videos, and the first rough body used for them |
| `data/` | measurements and fitted poses (`.json`, needed), and results of the build (`.npz`, `clips/`, can be deleted and rebuilt) |
| `tex/` | textures made by the build |

## Rules that keep the viewer fast

- **Send the bones once per frame, into three textures in turn.** `app.js` replaces `Skeleton.update` with an empty function and calls `sendBones()` itself. Left alone, three.js sends the bone texture again for every render call. This viewer has several per frame, so the second upload hits a texture the graphics chip is still reading, and the chip has to be waited for. Measured on a phone at Medium, galloping: 47 frames per second with three uploads, 60 with one. JavaScript timers do not show this cost.
- The body is posed once per frame into textures (`fur.js`). Skin, shadow and hairs all read those. Do not add a second round of skinning.
- Only hairs that are drawn get computed, and the list sent for a frame has one entry per 64 hairs.
- Pictures with cut-out shapes use `SOFT` blending (`savanna.js`), which keeps the canvas opaque. Otherwise the page shows through at their edges.
- The distance the body covers in a frame is taken from the exact sum of the speed in `meta.json` (`gone()` in `app.js`), not from speed times frame time. The second way makes planted feet slide whenever the animal speeds up or slows down, and the more so the slower the device.
- When one clip is cut to the next, `start_()` in `app.js` calls `mixer.update(0)` straight away. Stopping a clip in three.js puts the bones back to the neutral pose, and without that call the pose is drawn for one frame in the middle of the stride.
- What `life.js` adds (breathing, eyes, ears, head) lies on top of the clip's pose. `advance()` puts the bare pose back before three.js moves the clip on, because the mixer only writes the bones that changed and would otherwise add the same turn again in every frame.
- Only one clip plays at a time. At a join the difference between the two poses is kept and fades away (`Pose` in `life.js`). A blend of two clips would hold back the first step and drag the paw over the ground.
- `quality.js` goes up one step after three good seconds and down within one bad second. A step that was too much is not tried again for three minutes, then six, then twelve.

## What you need

- Python 3.13.18 with the packages in `requirements.txt`. `bpy` is Blender 5.3.1 as a Python module and only installs on Python 3.13.
- For pictures and films of the web version: Node 22 (22.23.5 was used) and Playwright 1.63.0 with its Chromium. For films, also ffmpeg (6.1.1 was used).

```
python3.13 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
npm install -g playwright@1.63.0 && npx playwright install chromium
```

No graphics card is needed to build.

Scratch files go to `work/` in the project. To use another place, set the environment variable `CHEETAH_WORK` to a folder. It needs about 300 MB.

## Rebuild everything

```
scripts/rebuild.sh
```

Run single scripts from the `scripts/` folder, for example `python m2/build.py`.

Times on 4 processor cores without a graphics card, about 17 minutes in all, or 11 if the four slow changes of gait in step 9 run side by side:

| Order | Script | Makes | Time |
|---|---|---|---|
| 1 | `m2/build.py` | `data/mesh2a.npz`: mesh, eyes, teeth, claws | 93 s |
| 2 | `m2/rig.py` | `data/weights2a.npz`, `data/correct2a.npz`: weights and corrective shapes | 10 s |
| 3 | `m2b/uvmap.py` | `data/uv2b.npz`: texture layout | 13 s |
| 4 | `m2b/field.py` | `data/fur2b.npz`: fur direction, length and thickness | 1 s |
| 5 | `m2b/coat.py 4096` | `data/spots2b.npz`, `tex/coat_4096.png`: spots and colour | 131 s |
| 6 | `m2b/ao.py` | `data/ao2b.npz`: contact shade | 3 s |
| 7 | `m2b/export2b.py 4096` | `cheetah.blend`, `web/cheetah.glb` with still poses, `web/meta.json`, `web/furmask.png` | 4 s |
| 8 | `m3/clips.py <names>` | `data/clips/`: the movements, with their measurements printed | 210 s |
| 9 | `m3/clips.py <names>` | the changes of gait, made from the finished gaits | 550 s, or 190 s in three commands side by side |
| 10 | `m3/addclips.py` | puts the clips into `web/cheetah.glb` and writes `web/cheetah-model.txt` | 3 s |

After a change, run its step and all later ones. Two shortcuts:

- A change to a movement needs steps 8 to 10 only, for example `m3/clips.py walk`. Step 10 always writes every clip.
- Step 7 writes the model without clips, so step 10 must follow it.
- Every stride of a gallop goes through `m3/ease.py`. It solves a leg over the whole clip, so that the elbow does not snap when the paw is nearly out of reach. After a change to the gallop, also rebuild `trot_gallop`, `gallop_trot` and `stalk_gallop`.

A rebuild in an empty folder gives exactly the same model data.

## Pictures, films and checks

| Command | Result | Time | Needs reference photos |
|---|---|---|---|
| `m3/checks.py walk` | foot slide, feet below ground, folded skin and loop seam of a clip | seconds | no |
| `m3/checks.py table` | the same for all clips in one table, with sudden joint moves. Each elbow, wrist, knee and hock is compared with the other side and with its own paw; a line starting with `!` is a fault to look at | 1 to 2 minutes | no |
| `m3/pagecheck.py buttons` | the same as the page plays it: how far a planted paw travels over the ground through a row of buttons, at 20, 30 and 60 pictures a second | 15 seconds | no |
| `m3/pagecheck.py hour 3` | one simulated hour in which the animal decides for itself: a log of all it did, how near it came to trees and mound, and the travel of planted paws. Another number gives another hour | 20 seconds | no |
| `m3/pagecheck.py curves` | travel of planted paws, joint speeds, lean, head and tail, straight ahead and on curves | 15 seconds | no |
| `m3/footfalls.py` | footfall diagram of the gaits, measured on the clips | seconds | no |
| `m3/film.py walk walk.mp4 2` | film of a clip from the web version | 2 to 5 minutes | no |
| `m2b/headviews.py heads.jpg` | web close-ups of the head | 1 minute | no |
| `m2b/pawviews.py paws.jpg` | web close-ups of the paws | 1 minute | no |
| `m2b/teethcheck.py` | checks that no tooth shows with the mouth closed | seconds | no |
| `m2b/webcheck.py n151,g70` | difference between browser and rig, in mm | 1 minute | yes |
| `m3/strip.py walk strip.jpg` | video frames above model frames | 1 to 2 minutes | yes |
| `m3/sitstrip.py`, `m3/gheads.py` | the same for sitting down and for galloping heads | 1 to 2 minutes | yes |
| `m2b/sheets2b.py`, `m2b/sheets2c.py` | photo beside Cycles and web pictures | many minutes | yes |
| `m2/specs.py`, `m2/masks.py`, `m2/runfit.py` | fit poses to photos again | minutes | yes |
| `gait_sheets.py` | video frames in stride order | seconds | yes |

The films are slow because the browser draws without a graphics card.

## Reference photos

No reference photo or video frame is included. `REFERENCES.md` lists them with authors and licences. The build does not need them, because the measurements are in `data/`. A script that needs a missing photo stops and names the file.

To run those scripts, collect the pictures yourself, within their licences, and put them under `CHEETAH_WORK/refs/`. `scripts/paths.py` shows the folder and file names. The photo numbers are in `data/photo_credits.json`.
