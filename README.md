# cheetah-3d

A 3D cheetah with real-time fur in a savanna, in the browser. Left alone, it lives its own life: it rests, looks around, walks and sometimes hunts. You can also steer it yourself. Every part is made by code: body, skeleton, coat, fur, movements, decisions, grass, trees and sky.

[![The cheetah breaking from a stalk into a sprint](media/sprint.gif)](media/hunt.mp4)

[Watch a whole hunt](media/hunt.mp4) (93 seconds): it notices something, stalks, freezes, sprints, slows down, pants and lies down.

![The cheetah galloping through dry grass](media/gallop.jpg)

| | | |
|---|---|---|
| ![Close-up of the face and coat](media/portrait.jpg) | ![Sitting near a termite mound, with the sun behind](media/sit.jpg) | ![Stalking](media/stalk.jpg) |

## Try it

```
git clone https://github.com/1amthis/cheetah-3d
cd cheetah-3d/web
python3 -m http.server 8000
```

Open <http://localhost:8000>. You need a browser with WebGL 2. The page loads nothing from other sites.

- **Hunt** starts a hunt.
- **Drive** lets you pick a movement and steer with Left and Right, or with the arrow keys. After 30 seconds without a touch, the cheetah decides for itself again.
- **View** changes the camera: follow, stay in place, or a close view of the face. Drag to turn, scroll or pinch to zoom.
- **Settings** holds picture quality, amount of grass, slow motion and a speed test.

The buttons fade after a few seconds. Tap or move the mouse to bring them back.

## How it works

- **Fur:** up to about 300,000 hairs drawn as thin ribbons. Each frame, the graphics card moves the skin, rebuilds its surface directions and bends every hair with it.
- **Quality:** it adapts to the device by itself, or you can choose it. On the one phone tested so far (Apple graphics chip), the gallop held 60 frames per second at the highest step for a one-minute test. That was before turning, breathing and the cheetah's own decisions were added.
- **Behaviour:** tiredness, restlessness and attention to something far away weigh what it does next. It keeps clear of trees. Time is compressed: a wild cheetah rests for hours and rarely sprints, while this one sprints about every ten minutes. It never catches anything, and what it chases is not shown.
- **Small signs of life:** breathing that speeds up after a sprint and calms down again, blinks, eyes that move before the head, ears that turn one by one.
- **Coat:** the spots are placed one by one by a script, and the two sides differ. It contains no photo pixels.
- **Movement:** the walk, gallop, stalk, launch and sitting down follow measurements from real cheetah footage. Changes from one gait to another are movements of their own. Planted feet are held in place by a leg solver, and the tail is simulated.
- **Savanna:** grass that moves in the wind and bends away from the paws, acacias, bushes, a termite mound and haze. It uses no photos.
- **Where there was no cheetah footage:** the trot is an estimate, and so are the changes between gaits, except the launch. Getting up from a sit follows a domestic cat. Lying down and getting up from it follow a lion.

## Known limits

- When it lies down and turns its head, a small ridge of hair shows at the throat.
- The mouth opens only a little when it pants, and the tongue hardly shows.
- The tightest walking turn has a radius of 1 m. Real cheetahs turn more sharply.
- In a stalk, some spots behind the elbow look stretched from close up.

`BUILD.md` explains the folders and how to rebuild everything (no graphics card needed). `REFERENCES.md` lists the photos and videos that were studied, with their authors, and the measurements taken from them. None of those photos or videos is included here.

## Licence

There are two, explained in `LICENSING.md`:

- **MIT** for the viewer, the fur engine and the savanna (`web/*.js`, `web/index.html`).
- **CC BY-NC 4.0** for the cheetah itself: model, coat, textures, movements, pictures, and the scripts that build it. Free to use and change with credit, but not commercially.

Made with [Claude Code](https://claude.com/claude-code).
