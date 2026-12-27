# Scenario replay (3D animation)

This explains how to turn a reconstruction scenario into an interactive 3D
animation in the companion **replayScenario** project (a [Rerun](https://rerun.io)
viewer that animates two CSVs — `primitives.csv` + `poses.csv`).

There are two exports, written by code in this repo:

| Export | How | Frame | Shows |
|--------|-----|-------|-------|
| **World frame** (recommended) | GUI **Save Replay** button | world | aircraft flying its real trajectory; fixed camera that **gimbals** to track it; GT vs 3D solution; matched prototype **mesh** |
| **Camera frame** | `scenario_to_replay.py` CLI | camera (pinhole scheme) | GT vs solution shape in the camera's virtual frame (camera at origin — nothing translates) |

Both draw everything as thin wireframes (a per-pose `polyline` primitive added to
replayScenario) plus, optionally, the prototype `mesh`.

---

## Save Replay (world frame)

Load a scenario, (optionally) **Solve Full** and load prototypes, then click
**Save Replay**. It writes `outputs/scene4replay/{primitives,poses}.csv`.

What you see per frame:

- **Camera** — a small pyramid at the fixed battery position that **rotates with
  the gimbal**. Drawn at ~half the (enlarged) plane's size.
- **Optical axis** — a line from the camera along its **true boresight**
  (`R @ +z`). Because the gimbal re-points with noisy *lock-deltas*, the axis does
  **not** sit dead-centre on the aircraft; the small miss is enlarged for
  visibility so the noisy lock is legible.
- **GT** (green) — the ground-truth aircraft skeleton, moving along the world
  trajectory, with a vertical fin (`tail → tail_top`).
- **Solution** (orange) — the 3D reconstruction (Filtered if present, else
  Computed), transformed into world coordinates.
- **Prototype** — when a prototype is matched, its **3D mesh** (e.g. `orlan.obj`)
  posed onto the solution; drawn as a skeleton only if the model has no mesh, and
  omitted entirely on `UNKNOWN` frames.

### How the geometry is recovered

The Save All document stores keypoints **in the camera frame**, so the camera is
at the origin and the aircraft is always straight ahead — nothing moves. The
world-frame export instead reads the dataset's `<prefix>_coords_wrt_world.json`
(the real trajectory) and recovers the camera pose per frame by a rigid fit
(`scenario_to_replay.rigid_fit`, Kabsch) of the GT keypoints (viewer frame) onto
their world coordinates. The fit's translation is the (fixed) battery position and
its rotation is the gimbal orientation; the same transform maps the solution and
prototype into world coordinates.

### Visibility choices (and why they matter)

The aircraft is ~2 m but flies over kilometres, so it is enlarged about its centre
by a factor (`aircraft_scale`, default 200) — true world **position** preserved,
**size** exaggerated.

- **Common centre.** GT, solution and prototype are all enlarged about the *same*
  centre (the GT centre). Enlarging each about its own centre would cancel the
  reconstruction's dominant error (a translation along the line of sight / range)
  and make the solution look like a constant offset; a common centre preserves and
  scales the true difference, so it varies per frame like **View: 3D results**.
- **Synthetic fin.** The solver reconstructs only 4 coplanar keypoints, which read
  the same upside-down. A fin is synthesised at the tail along the aircraft's own
  reconstructed "up" axis (`(right-left) × (nose-tail)`); it points *down* when the
  solve is flipped, so orientation errors are obvious.
- **Prototype mesh.** The matched model's `Aircraft_Mesh` (mesh path + nose/tail/
  wing keypoints in the mesh frame) is fit onto the solution keypoints with a
  similarity transform (`similarity_fit`) → a static scale plus a per-frame
  translation/rotation, logged as a Rerun `mesh` primitive.

### Frame count

All frames are kept up to `AircraftViewer.REPLAY_MAX_FRAMES` (4000); larger
scenarios are strided down (`_replay_stride` → `ceil(n / 4000)`).

---

## Camera-frame CLI

`scenario_to_replay.py` converts a **Save All** JSON into CSVs drawn in the
camera's *pinhole-scheme* virtual frame (mirrors the GUI's Pinhole view). The
camera sits at the origin, so this is for comparing GT-vs-solution **shape**, not
for watching motion.

```bash
python3 scenario_to_replay.py outputs/<scenario>.json \
    --outdir ../replayScenario/data/scene \
    [--metric] [--source auto|computed|filtered|both] [--stride N] [--no-prototype]
```

---

## Running the replay

From the replayScenario project (needs its `rerun-sdk` venv):

```bash
python3 main.py --primitives /path/to/primitives.csv --poses /path/to/poses.csv
# or:  --save scene.rrd   /   --web
```

See `replayScenario/docs/docReplayScenario.md` for the CSV schema (including the
`polyline` primitive and the packed per-pose `points` column).

---

## Code map

| Piece | Location |
|-------|----------|
| World builder, fits, fin, mesh posing, CLI | `scenario_to_replay.py` |
| Save Replay button + handler, stride, mesh lookup | `GUI/viewer.py` (`_on_save_scenario_to_replay`, `_replay_stride`, `_prototype_mesh_info`, `_frame_solution_points`) |
| `polyline` primitive (consumer) | `replayScenario/{primitives_loader,poses_loader,scene_builder}.py` |
| Tests | `unitests/test_scenario_to_replay.py`, `replayScenario/tests/` |
