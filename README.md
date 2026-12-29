# Pixel Football Engine

[![tests](https://github.com/VIKASH1426/pixel-football-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/VIKASH1426/pixel-football-engine/actions/workflows/tests.yml)

A Python and Blender engine that turns a scene file into a pixel-art football animation.

<p><img src="docs/images/shot.png" width="260" alt="A player charging a shot"> <img src="docs/images/frame-2.png" width="260" alt="Another frame from the benchmark scene"></p>

## How it works

```
scene JSON -> validate -> timeline -> Blender 3D passes -> pixel shading -> effects and HUD -> MP4
```

- **Scenes are data.** Players, ball, cameras and effects live in JSON, and `check` explains mistakes in plain words.
- **3D underneath, pixels on top.** Blender renders data passes; NumPy turns them into cel bands, outlines and a locked palette.
- **Cached frames**, so changing an effect does not re-render the 3D.
- **Tracking tools** recover camera and pitch positions from marked pitch points.
- **Generated sound:** crowd and music are timed to kicks and goals.

## Run it

Needs Windows, Python 3.11, [Blender](https://www.blender.org) 5.3 and FFmpeg.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
.venv\Scripts\python -m engine.cli check scenes/benchmark.json
.venv\Scripts\python -m engine.cli render scenes/benchmark.json --preview
```

`engine.cli assets` lists the available players, kits, moves and cameras.

## Tests

`.venv\Scripts\python -m pytest -q` (80 tests, including a comparison with approved frames). The automatic run on GitHub skips that comparison, because it needs Blender.

## Limits

- Tested only on Windows.
- All included players, kits and stadiums are fictional.
- The detection model and licensed music are not included, so `--track` and automatic detection need your own files.
- Use footage only if you have the right to.

Recorded sounds are CC0; see [credits](assets/sounds/CREDITS.md).

Built with AI coding agents. I set the requirements, made the design decisions and approved the results.

## Licence

[MIT](LICENSE). The recorded sounds are CC0.
