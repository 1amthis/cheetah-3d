# cheetah-3d

A 3D cheetah with real-time fur that walks, trots, gallops, stalks and sits, in the browser. Every part of it is made by code: body, skeleton, coat, fur and movements.

![The cheetah galloping](media/gallop.jpg)

| | | |
|---|---|---|
| ![Close-up of the face and coat](media/portrait.jpg) | ![Sitting](media/sit.jpg) | ![Stalking](media/stalk.jpg) |

**Work in progress.** Movements still cross-fade, so the feet slip for a moment at each change. Lying down, proper transitions, behaviour and a savanna scene are not in yet.

## Try it

```
git clone https://github.com/1amthis/cheetah-3d
cd cheetah-3d/web
python3 -m http.server 8000
```

Open <http://localhost:8000>. You need a browser with WebGL 2. Drag to turn, scroll or pinch to zoom, and pick a movement. The page loads nothing from other sites.

## How it works

- **Fur:** up to about 290,000 hairs drawn as thin ribbons. Each frame, the graphics card moves the skin, rebuilds its surface directions and bends every hair with it. There are three quality settings.
- **Coat:** the spots are placed one by one by a script, and the two sides differ. It contains no photo pixels.
- **Movement:** the walk, gallop, stalk and sitting down follow measurements from real cheetah footage. Planted feet are held in place by a leg solver, and the tail is simulated.
- **Where there was no cheetah footage:** the trot is an estimate, and getting up from a sit follows a domestic cat.

`BUILD.md` explains the folders and how to rebuild everything (about 6.5 minutes, no graphics card needed). `REFERENCES.md` lists the photos and videos that were studied, with their authors, and the measurements taken from them. None of those photos or videos is included here.

## Licence

There are two, explained in `LICENSING.md`:

- **MIT** for the viewer and the fur engine (`web/*.js`, `web/index.html`).
- **CC BY-NC 4.0** for the cheetah itself: model, coat, textures, movements, pictures, and the scripts that build it. Free to use and change with credit, but not commercially.

Made with [Claude Code](https://claude.com/claude-code).
