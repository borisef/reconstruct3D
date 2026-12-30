"""
GUI/viewer.py

Matplotlib-based viewer for the aircraft 3D-2D reconstruction JSON documents.

Controls (left panel):
  * A compact visibility grid. Rows = variants (GT, Noisy_GT, Computed),
    labelled once on the left. Columns = elements, grouped:
        3D pts : P1 P2 P3 P4   (Coordinates_3D)
        2D pts : p1 p2 p3 p4   (Coordinates_2D)
        Vel Rng                (Velocity_vector_3D, Range_meters)
    Each cell is an independent checkbox. A cell whose underlying field is
    null/empty is disabled (greyed, non-clickable). 3D / velocity / range
    selections are accepted even though the current 2D view does not draw them.
  * A "Legends" checkbox toggling both legends at once.
  * A "Local axes" checkbox: the GT-anchored local aircraft frame (X left->right
    wing, Y tail->nose, Z up; origin [0,0,0] at the aircraft centre, between
    tail and nose) drawn as a triad in the pinhole views (b) and (c).
  * A "View" dropdown (2D / Pinhole / 3D interactive / 3D results /
    3D trajectory / Change GT) -- one line.
  * Load JSON / Save JSON / "Solve" buttons and a status line. Solve calls
    main.solve_document(doc, params=...) with the current algorithm
    parameters; Save always asks where to save (dialog pre-filled with the
    loaded path).
  * A "Set Algo Params" button popping up a small form with the algorithm
    parameters: "Input Type: Noisy" (checkbox, default on -- the solver reads
    Noisy_GT instead of GT) and "Head/Tail solution" (#1 / #2 / Average --
    which of the two-fold-ambiguous body solutions is reported). The
    parameters persist in the document (Algorithm_parameters block), and a
    solve also writes the Results block (2D/3D results tables) so Save JSON
    exports parameters + solution + results together.
  * Noise Up / Noise Down buttons + "Noise target" radio (2D / Velocity /
    Range): each press re-samples the selected Noisy_GT block from
    GT + N(0, sigma), scaling that target's own sigma by 1.5 per press
    (2D: 0..100 px; Velocity: 0..0.5 per-axis then re-normalized;
    Range: 0..500 m, clamped positive; all snap to 0 at the bottom).
    The status line reports the current target and sigma.

Visualization:
  * (a) 2D  -- keypoints on the image plane (pixels).
  * (b) Pinhole scheme -- virtual, ray-consistent oblique projection.
  * (c) 3D interactive -- same scene in an orthographic Axes3D.
  * (d) Change GT -- same 3D scene, camera starts at preset "4"; the keyboard
    moves the GT aircraft rigidly in its local frame (arrows X/Z, +/- Y,
    shift+arrows yaw/pitch, ctrl+arrows roll, ctrl+z undo). GT 2D projections,
    velocity and range follow the moved 3D points.
  * (e) 3D results -- GT vs Computed 3D keypoints in REAL camera coordinates
    (metres), auto-framed so every aircraft point is in view. Computed
    segments reuse the body/wing colours at lower alpha; dotted connectors
    link each GT point to its computed (blue) / filtered (cyan) counterpart.
    A results table
    (rows XYZ(m) / YPR(deg) / BodyLength / WingsSpan / CrossPoint, columns
    GT / Calc) summarises the reconstruction; CrossPoint is where the wings
    segment crosses the body, 0 = tail .. 1 = nose.

Encoding (shared by all views):
  * Point COLOUR identifies the element; point MARKER identifies the variant
    (GT = filled dot, Noisy_GT = open dot, Computed = diamond).
  * Plot LINES (Scenario panels, results connectors) are coloured by variant,
    the same in every plot: Noisy_GT orange, Computed blue, Filtered cyan
    (dashed), GT dark grey (``SCN_*``).
  * Segments are arrows: tail->nose RED, left->right wing BLUE, velocity GREEN.
    With several variants visible, the arrow uses the highest-priority visible
    one (GT > Noisy_GT > Computed).

Run:
    python GUI/viewer.py [PATH_TO_JSON]
"""

import copy
import json
import os
import re
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.widgets import CheckButtons, Button, RadioButtons
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: F401  (3d view)

# Make the project root importable when run as `python GUI/viewer.py`.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import aircraft_io as aio  # noqa: E402
import main as algo  # noqa: E402  (solver + shared results/stats helpers)
import trajectory_filter as tf  # noqa: E402  (temporal trajectory filtering)
import flip_fix as ff  # noqa: E402  (per-frame up/down flip fix)
import rigid_refit as rr  # noqa: E402  (multi-frame fixed-size pose refit)
import prototype_based_matching as pbm  # noqa: E402  (per-frame prototype match)
import online_pipeline as op  # noqa: E402  (single-pass real-time pipeline)
import temporal_outliers as to  # noqa: E402  (causal multi-frame 2D outlier detector)
import reconstruction_utils as ru  # noqa: E402  (pose math + gimbal camera->world rotation)
from aircraft_frame import AircraftFrame  # noqa: E402


# --------------------------------------------------------------------------- #
# Encoding tables
# --------------------------------------------------------------------------- #
ELEMENT_2D = {
    "P1_tail": "p1_tail",
    "P2_nose": "p2_nose",
    "P3_left_wing": "p3_left_wing",
    "P4_right_wing": "p4_right_wing",
}
KEYPOINTS = list(ELEMENT_2D)

VARIANTS = aio.VARIANTS  # ["GT", "Noisy_GT", "Computed"]
# Pseudo-variant: the temporal filter's result (doc["Filtered"]), not a stored
# Coordinates_* block. Shown alongside the three real variants in the grid and
# the views, but has no velocity/range (only reprojected keypoints + pose).
FILT = "FiltCmp"
DISPLAY_VARIANTS = VARIANTS + [FILT]      # grid rows / render order
VARIANT_SHORT = {"GT": "GT", "Noisy_GT": "N_GT", "Computed": "Cmp",
                 "FiltCmp": "Filt"}

# Control-grid columns: (key, kind, short label).
COLUMNS = (
    [(k, "3D", lbl) for k, lbl in zip(KEYPOINTS, ["P1", "P2", "P3", "P4"])] +
    [(k, "2D", lbl) for k, lbl in zip(KEYPOINTS, ["p1", "p2", "p3", "p4"])] +
    [("velocity", "3D", "Vel"), ("range", "scalar", "Rng")]
)
# Group super-headers: (label, first_col, last_col) inclusive.
GROUPS = [("3D pts", 0, 3), ("2D pts", 4, 7), ("aux", 8, 9)]

POINT_COLORS = {
    "P1_tail": "#ff7f0e",        # orange
    "P2_nose": "#2ca02c",        # green
    "P3_left_wing": "#9467bd",   # purple
    "P4_right_wing": "#8c564b",  # brown
}

VARIANT_MARKERS = {
    "GT":       {"marker": "o", "filled": True},
    "Noisy_GT": {"marker": "o", "filled": False},
    "Computed": {"marker": "D", "filled": True},
    "FiltCmp":  {"marker": "D", "filled": False},   # hollow diamond
}

BODY_ARROW = "red"      # tail -> nose
WING_ARROW = "blue"     # left wing -> right wing
VEL_ARROW = "green"     # velocity direction

# Vertical tail stabilizer (orientation cue, cf. assets/figure1.png): a
# derived segment from the tail along local +Z, this fraction of body length.
FIN_FRACTION = 0.20

VIEW_OPTIONS = ["2D", "Pinhole (scheme)", "3D interactive", "3D results",
                "2D results", "Scenario results", "Scenario: Dimensions",
                "Scenario: Report", "3D trajectory", "Prototype Matching",
                "Change GT"]
VIEW_KEY = {"2D": "2D", "Pinhole (scheme)": "pinhole", "3D interactive": "3d",
            "3D results": "results", "2D results": "results2d",
            "Scenario results": "scenario_results",
            "Scenario: Dimensions": "scenario_dims",
            "Scenario: Report": "scenario_report",
            "3D trajectory": "trajectory",
            "Prototype Matching": "prototype_match", "Change GT": "edit"}

# ----- Pinhole-scheme geometry (view b) ------------------------------------ #
# The real configuration (narrow FOV, small aircraft, huge range) cannot be
# drawn to scale: the image plane and the aircraft would be invisible specks.
# The scheme therefore uses a *virtual* configuration that keeps the picture
# ray-consistent but exaggerates angles and compresses the range:
#   * virtual focal distance f_v = 1; the aircraft centre is placed at 2 f_v
#     along its viewing ray, so camera->plane distance == plane->aircraft
#     distance;
#   * the plane half-width corresponds to an effective FOV of ~45 deg;
#   * the aircraft keeps its TRUE SHAPE (uniform scale about its centre, sized
#     relative to the plane) instead of compressing its Z extent, which would
#     flatten it (the body lies mostly along Z);
#   * each plane point is drawn at the intersection of the camera->3D-point ray
#     with the virtual plane, so rays pass through the plane exactly.
SCHEME_FV = 1.0                       # virtual focal distance
SCHEME_HALF_FOV = np.deg2rad(45.0 / 2)  # effective half-FOV of the drawn plane
SCHEME_SPAN = 0.85                    # virtual wingspan, in units of f_v
SCHEME_VEL_LEN = 0.45                 # drawn velocity arrow length (units f_v)

# Local aircraft frame triad (GT-anchored; see aircraft_frame.py). Drawn at the
# aircraft centre in the pinhole views: X left->right wing, Y tail->nose,
# Z = X x Y up. Colours avoid the body/wing/velocity arrow colours. The length
# exceeds the virtual nose (~0.32) and wing-tip (~0.43) distances so the X/Y
# axes, which are parallel to the body/wing arrows, stick out past them.
LOCAL_AXIS_LEN = 0.52                 # drawn axis length (units f_v)
LOCAL_AXIS_COLORS = {"X": "#e377c2", "Y": "#bcbd22", "Z": "#17becf"}

# Oblique orthographic basis: screen = SCHEME_M @ (x, y, z).
# Optical axis (z) runs to the upper right, image-u recedes down-right,
# image-v (down in camera convention) is drawn downward.
SCHEME_M = np.array([
    [0.45, 0.00, 0.89],    # screen x
    [-0.26, -0.90, 0.20],  # screen y
])

# ----- 3D interactive scheme (view c) -------------------------------------- #
# Same virtual scene, drawn into an Axes3D. Scene (x, y, z) is plotted as
# (z, x, -y): optical axis horizontal, true up pointing up. The default
# camera angles approximate the oblique SCHEME_M composition.
# Calibrated so the default orthographic 3D camera reproduces the oblique
# composition of the non-interactive scheme (b) (matches SCHEME_M to ~1e-5).
VIEW3D_HOME = {"elev": -21.0, "azim": -58.0, "roll": 0.0}
VIEW3D_PRESETS = {
    "1": {"elev": 0.0, "azim": 180.0, "roll": 0.0},   # plane from pinhole side
    "2": {"elev": 0.0, "azim": -90.0, "roll": 0.0},   # optical axis horizontal
}
# Preset "4" (aircraft view) is computed from the GT local frame at key press:
# local Z drawn up on screen, viewer 45 deg off the tail toward the right wing
# and slightly above the aircraft's horizontal plane, so the aircraft and the
# image plane behind it are both well seen.
VIEW3D_AIRCRAFT_AZ = -45.0    # deg off the tail (negative: left-wing side, so
                              # the nose points right and the plane sits left)
VIEW3D_AIRCRAFT_ELEV = 15.0   # deg above the aircraft's local horizontal plane
VIEW3D_ROT_STEP = 5.0     # deg per key press
VIEW3D_PAN_STEP = 0.06    # fraction of the visible range per key press
VIEW3D_ZOOM_STEP = 0.8    # range factor per zoom-in step
VIEW3D_HELP = ("mouse:  L-drag rotate   M-drag pan   R-drag/scroll zoom\n"
               "keys:  arrows pan   shift+arrows pitch/yaw   +/- zoom\n"
               "       0/Home default   1 plane view   2 axis horizontal\n"
               "       4 aircraft view (local Z up, 45°)")

# ----- "3D results" comparison view ----------------------------------------- #
# GT vs Computed keypoints drawn in REAL camera coordinates (metres), framed on
# the aircraft so every point is inside the view. The computed aircraft reuses
# the body/wing arrow colours at lower alpha so the two overlays stay easy to
# tell apart.
RESULTS_PT_ALPHA = 0.75   # computed point markers
RESULTS_SEG_ALPHA = 0.35  # computed body/wing segments (same colours as GT)

# ----- Variant line colours ------------------------------------------------- #
# One colour per variant in EVERY plot (all Scenario panels, the 2D / 3D
# results connectors): the quantity is told by the panel, the variant by the
# colour. Filtered lines are also dashed.
SCN_NOISY = "#ff7f0e"     # Noisy_GT (orange)
SCN_COMPUTED = "#1f77b4"  # Computed (blue)
SCN_FILTERED = "#17becf"  # Filtered, temporal trajectory filter (cyan)
SCN_GT = "#333333"        # GT reference (dark grey)
# Scenario-results Y-scale: values above SCN_YCLIP_RATIO x the SCN_YCLIP_PCT-th
# percentile of the shown curves (e.g. the Kalman filter's start-up transient)
# are drawn as off-scale markers instead of setting the Y-range.
SCN_YCLIP_PCT = 99.0
SCN_YCLIP_RATIO = 3.0

# ----- "Change GT" editing view -------------------------------------------- #
# Same 3D scene; the camera starts at preset "4" and is driven by the mouse,
# while the keys move the GT aircraft as a rigid body in its LOCAL frame
# (X wings, Y tail->nose, Z up). GT 2D projections, velocity and range follow.
GT_MOVE_STEP = 2.0        # metres per key press, along a local axis
GT_ROT_STEP = 5.0         # degrees per key press (yaw/pitch/roll)
GT_CROSS_STEP = 0.05      # CrossPoint units per key press (wings slide, w/s)
GT_SCALE_STEP = 1.05      # size factor per key press (span a/d, body q/e)
GT_SIZE_MIN = 1.0         # m, lower clamp for wingspan / body length
GT_UNDO_MAX = 200         # undo-stack depth

# 2D GT must be the pinhole projection of 3D GT; stored pixels further off
# than this (in px) are considered stale and get re-derived on load.
GT2D_TOL_PX = 1e-6

# ----- Noisy_GT re-sampling (Noise Up / Noise Down + target radio) ---------- #
# Each press re-samples the selected Noisy_GT block from GT + N(0, sigma):
#   2D       : per-axis pixels;
#   Velocity : an ANGULAR direction error, sigma in DEGREES -- the GT direction
#              is rotated by N(0, sigma deg) about a random perpendicular axis,
#              keeping the magnitude. Only the direction feeds the solver, so
#              the noise must be magnitude-independent (a per-axis absolute
#              sigma would be ~0.7 deg on a 40 m/s vector but ~26 deg on a unit
#              one -- the same cap behaving wildly differently per dataset);
#   Range    : metres, clamped positive -- the cap 500 m is ~25% of the ~2 km
#              range.
# Sigma is multiplied/divided by NOISE_FACTOR per press; below "min" the Down
# press snaps to exactly 0 (Noisy_GT == GT) and Up restarts at "min".
NOISE_FACTOR = 1.5
NOISE_PARAMS = {
    "2D":       {"default": 1.5,  "min": 0.5,   "max": 100.0, "unit": " px"},
    "Velocity": {"default": 2.0,  "min": 0.5,   "max": 45.0,  "unit": "°"},
    "Range":    {"default": 0.0,  "min": 1.0,   "max": 500.0, "unit": " m"},
}
# Gross-outlier injection in the 2D Noisy_GT. With OUTLIER_PROB per keypoint, that
# keypoint is displaced U(OUTLIER_SIGMA_RANGE) * sigma_2D from GT in a random
# direction -- a true outlier, not Gaussian noise -- to exercise the solver's
# outlier handling (see joint_solver OUTLIER_MODES). "0" (default) injects none.
# Drawn from a dedicated RNG stream, so the Gaussian keypoint noise is byte-for-byte
# unchanged when the probability is 0.
OUTLIER_PROB_OPTIONS = [0.25, 0.1, 0.05, 0.025, 0.01, 0.001, 0.0]
OUTLIER_PROB_LABELS = ["0.25", "0.1", "0.05", "0.025", "0.01", "0.001", "0"]
OUTLIER_SIGMA_RANGE = (10.0, 20.0)
EDIT_HELP = ("mouse:  L-drag rotate   M-drag pan   scroll zoom   (camera)\n"
             "move GT:  ←→ X (wings)   ↑↓ Z (up/down)   "
             "+/- Y (fwd/back)\n"
             "          shift+←→ yaw   shift+↑↓ pitch   "
             "ctrl+←→ roll\n"
             "wings:  w/s slide along body (CrossPoint)   a/d span -/+\n"
             "body:   q/e length -/+\n"
             "ctrl+z undo   0/Home reset camera")
# Boxed controls legend, lower-left corner of the Change-GT view.
EDIT_CONTROLS_BOX = (
    "Change-GT controls\n"
    "Move GT    ←→  X (wings)      ↑↓  Z (up/down)\n"
    "           +/-  Y (fwd/back)      [2 m/step]\n"
    "Rotate GT  shift+←→  yaw     shift+↑↓  pitch\n"
    "           ctrl+←→   roll\n"
    "           (about centre, 5°/step; X,Y,Z kept)\n"
    "Wings      w  toward nose    s  toward tail\n"
    "           (CrossPoint ±0.05, clamped to [0,1])\n"
    "Size       a/d  wingspan -/+    q/e  body -/+\n"
    "           (x1.05 per step, about the centre)\n"
    "Undo       ctrl+z\n"
    "Camera     mouse: L-drag rotate, M-drag pan,\n"
    "           scroll zoom      0/Home reset")

AXES_RECT = [0.365, 0.07, 0.605, 0.88]


def _rotation_about(axis, angle):
    """Rodrigues rotation matrix about ``axis`` (normalized) by ``angle`` rad."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]],
                  [a[2], 0.0, -a[0]],
                  [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


# --------------------------------------------------------------------------- #
# Multi-frame scenarios (TEST4-style split files -> one document per frame)
# --------------------------------------------------------------------------- #
# A scenario is a folder of four JSONs sharing a <PREFIX>:
#   <PREFIX>_camera.json            {H, W, FOV_H, FOV_V}   (FOV in DEGREES)
#   <PREFIX>_camera_view.json       {"camera_view":  [ {id, nose, tail, ...}, ]}
#   <PREFIX>_coords_wrt_camera.json {"coords_wrt_camera": [ {id, nose, ...}, ]}
#   <PREFIX>_metadata.json          {"metadata": [ {id, range, velocity_*}, ]}
#   <PREFIX>_trajectory.json        {"trajectory": [ {id, time_stamp, ...}, ]}
#                                   (optional; per-frame time in seconds)
# Each frame is turned into a standard single-document (the schema the rest of
# the viewer already works on); only the four rendered keypoints are used.
SCENARIO_KP = {  # source keypoint name -> (3D key, 2D key)
    "tail": ("P1_tail", "p1_tail"),
    "nose": ("P2_nose", "p2_nose"),
    "left_wing": ("P3_left_wing", "p3_left_wing"),
    "right_wing": ("P4_right_wing", "p4_right_wing"),
}
SCENARIO_JUMP = 20       # frames stepped by the "<<" / ">>" buttons
PLAY_MAX_STEPS = 500     # Play spans the scenario in at most this many ticks


def _jsonable(obj):
    """Recursively turn numpy scalars/arrays (and tuples) into JSON types."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _code_version():
    """{"git_commit", "dirty"} of the project checkout (None if unavailable)."""
    import subprocess
    try:
        def _git(*args):
            return subprocess.run(["git", "-C", _ROOT, *args], check=True,
                                  capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        return {"git_commit": _git("rev-parse", "HEAD"),
                "dirty": bool(_git("status", "--porcelain",
                                   "--untracked-files=no"))}
    except Exception:
        return {"git_commit": None, "dirty": None}


def load_scenario(folder):
    """Load a multi-frame scenario folder into aligned per-frame records.

    Returns a dict ``{camera, views, coords, meta, times, folder, prefix, n}``
    where ``n`` is the common frame count, ``meta`` is ``None`` if no metadata
    file and ``times`` the per-frame ``time_stamp`` [s] from the trajectory
    file (``None`` if absent; entries without a stamp are ``None``).
    """
    import glob
    view_files = sorted(glob.glob(os.path.join(folder, "*_camera_view.json")))
    if not view_files:
        raise FileNotFoundError(
            f"no *_camera_view.json in {folder}")
    vf = view_files[0]
    prefix = os.path.basename(vf)[:-len("_camera_view.json")]

    def _p(suffix):
        return os.path.join(folder, prefix + suffix)

    camera = aio.load_json(_p("_camera.json"))
    views = aio.load_json(vf)["camera_view"]
    # 3D ground truth (coords_wrt_camera) is optional: a real-data scenario ships
    # only the measured 2D keypoints + metadata. Without it the scenario still
    # loads and solves off the 2D measurements; the GT-scored charts (3D error,
    # attitude) are hidden rather than shown empty (see has_3d_gt below).
    coords_path = _p("_coords_wrt_camera.json")
    coords = (aio.load_json(coords_path)["coords_wrt_camera"]
              if os.path.exists(coords_path) else None)
    meta_path = _p("_metadata.json")
    meta = (aio.load_json(meta_path)["metadata"]
            if os.path.exists(meta_path) else None)

    n = len(views) if coords is None else min(len(views), len(coords))
    if meta is not None:
        n = min(n, len(meta))
    times = None
    traj_path = _p("_trajectory.json")
    if os.path.exists(traj_path):
        stamp = {r.get("id"): r.get("time_stamp")
                 for r in aio.load_json(traj_path).get("trajectory", [])}
        times = [stamp.get(views[i].get("id", i)) for i in range(n)]
    # Gimbal pose per frame (azimute/altitude/roll) -- optional; used by the
    # stabilizer filter to undo a re-pointing (lock-delta) camera. Aligned by id.
    gimbal = None
    gimbal_path = _p("_gimbal_pose.json")
    if os.path.exists(gimbal_path):
        pose = {r.get("id"): r
                for r in aio.load_json(gimbal_path).get("gimbal_poses", [])}
        gimbal = [pose.get(views[i].get("id", i)) for i in range(n)]
    # Optional GT dimensions reference for the Scenario: Dimensions view when
    # there is no 3D GT -- a ``*_aircraft.json`` dropped in the scenario folder.
    dims_ref = _load_dims_ref(folder)
    return {"camera": camera, "views": views, "coords": coords, "meta": meta,
            "times": times, "gimbal": gimbal, "folder": folder, "prefix": prefix,
            "n": n, "has_3d_gt": coords is not None, "dims_ref": dims_ref}


def _load_dims_ref(folder):
    """GT aircraft dimensions from a ``*_aircraft.json`` in ``folder``, or None.

    Supplies the horizontal reference line in the Scenario: Dimensions view for a
    scenario without 3D GT. Parses ``Aircraft_Schema[0]`` (``bodyLength`` [m],
    ``wingSpan`` [m], ``wingsToBodyRatio`` -> cross in 0..1) into the key names
    ``aircraft_stats`` uses (``body_len`` / ``wing_span`` / ``cross``). Any
    missing/malformed file yields None.
    """
    import glob
    hits = sorted(glob.glob(os.path.join(folder, "*_aircraft.json")))
    if not hits:
        return None
    try:
        schema = aio.load_json(hits[0])["Aircraft_Schema"][0]
        ref = {}
        if schema.get("bodyLength") is not None:
            ref["body_len"] = float(schema["bodyLength"])
        if schema.get("wingSpan") is not None:
            ref["wing_span"] = float(schema["wingSpan"])
        if schema.get("wingsToBodyRatio") is not None:
            ref["cross"] = float(schema["wingsToBodyRatio"])
        return ref or None
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def scenario_doc(scn, i):
    """Build the standard reconstruction document for scenario frame ``i``.

    With 3D GT (``scn["coords"]``) the 2D GT is the exact projection of the
    (Y-flipped) 3D GT. Without it -- a real-data scenario carrying only the
    measured 2D keypoints -- those pixels are taken directly as the 2D GT and the
    3D GT blocks are left null (the document schema is otherwise identical, so the
    shared error/stats helpers simply report None for anything needing 3D GT).
    """
    cam = scn["camera"]
    coords = scn["coords"][i] if scn["coords"] is not None else None
    meta = scn["meta"][i] if scn["meta"] is not None else None

    doc = {
        "Camera_parameters": {
            "fov_X_deg": float(cam["FOV_H"]),   # FOV_H/FOV_V are degrees
            "fov_Y_deg": float(cam["FOV_V"]),
            "H_pixels": int(cam["H"]),
            "W_pixels": int(cam["W"]),
        },
        "Coordinates_3D": {},
        "Coordinates_2D": {},
    }
    # The dataset uses a Y-up (left-handed) camera frame; this viewer's pinhole
    # model uses the standard Y-down convention. Negating Y on a 3D vector
    # converts between them (used for the 3D GT and the velocity).
    def _yflip(v):
        return None if v is None else [v[0], -v[1], v[2]]

    # The 2D keypoints are ALWAYS the measured camera_view pixels -- the solver's
    # real input, identical whether or not the scenario ships 3D GT. The 3D GT,
    # when present, is used only to SCORE the result, never to re-derive the 2D
    # input: re-projecting it reproduces the stored pixels only to ~0.01 px, and
    # at this narrow FOV the (near-unobservable) trajectory filter amplifies that
    # into metres -- so a with-GT and a without-GT run of the same data would
    # otherwise diverge. Range reference likewise comes from the measured 2D
    # center (the 2D and 3D decisions agree on every TEST4/TEST5 frame).
    view = scn["views"][i]
    for src, (k3, k2) in SCENARIO_KP.items():
        P = _yflip(coords[src]) if coords is not None else None
        doc["Coordinates_3D"][k3] = aio.variant_block(aio.VARIANTS_3D,
                                                      GT=aio.vec3(P))
        doc["Coordinates_2D"][k2] = aio.variant_block(GT=aio.vec2(view[src]))
    # The fin tip (tail_top), when the dataset has it: an illustration-only 2D
    # keypoint (drawn schematically); neither the solvers nor FixFlip use it.
    if view.get("tail_top") is not None:
        doc["Tail_top_2D"] = aio.variant_block(GT=aio.vec2(view["tail_top"]))
    ref = scenario_range_reference_2d(view)
    # Velocity + range come from the metadata (per the dataset's own fields).
    vel_gt = meta["velocity_wrt_camera"] if meta else None
    rng_gt = meta["range"] if meta else None
    doc["Velocity_vector_3D"] = aio.variant_block(GT=aio.vel(_yflip(vel_gt)))
    doc["Range_meters"] = aio.variant_block(GT=aio.scalar(rng_gt))
    # The metadata range is |center|, and the dataset's "center" is the wing
    # midpoint (not the body midpoint the paper's solvers assume); record which
    # one so the solvers (range_reference="auto") anchor the range correctly.
    if ref is not None:
        doc["Range_reference"] = ref
    # Frame time [s] for the trajectory filter (non-uniform frame rates).
    times = scn.get("times")
    if times is not None and times[i] is not None:
        doc["Time_stamp"] = float(times[i])
    # Gimbal pose [deg] for the stabilizer filter (undo a re-pointing camera).
    gimbal = scn.get("gimbal")
    if gimbal is not None and gimbal[i] is not None:
        gp = gimbal[i]
        doc["Gimbal_pose"] = {
            "azimute": float(gp.get("azimute", 0.0)),
            "altitude": float(gp.get("altitude", 0.0)),
            "roll": float(gp.get("roll", 0.0)),
        }
    return doc


def _center_reference(points, dim):
    """"wing_center" / "body_center" for a frame's ``center``, or None.

    ``points`` maps ``center`` / ``left_wing`` / ``right_wing`` / ``tail`` /
    ``nose`` to ``dim``-length coordinate lists (3D camera coords or 2D pixels).
    Picks the keypoint midpoint (wings or body) the ``center`` coincides with.
    """
    try:
        c = np.asarray(points.get("center"), dtype=float)
        wing = 0.5 * (np.asarray(points["left_wing"], float)
                      + np.asarray(points["right_wing"], float))
        body = 0.5 * (np.asarray(points["tail"], float)
                      + np.asarray(points["nose"], float))
    except (TypeError, ValueError, KeyError):
        return None
    if c.shape != (dim,):
        return None
    dw, db = np.linalg.norm(c - wing), np.linalg.norm(c - body)
    return "wing_center" if dw <= db else "body_center"


def scenario_range_reference(coords):
    """"wing_center" / "body_center" from a frame's 3D dataset ``center``, or None."""
    return _center_reference(coords, 3)


def scenario_range_reference_2d(view):
    """"wing_center" / "body_center" from a frame's measured 2D ``center``, or None.

    The no-3D-GT fallback: the metadata range is still ``|center|``, so the range
    anchor must know which keypoint midpoint the 2D ``center`` sits on. Decided in
    pixel space (the projection preserves which midpoint is nearer here)."""
    return _center_reference(view, 2)


# --------------------------------------------------------------------------- #
# Custom widgets (matplotlib has no native grid-of-checkboxes or dropdown)
# --------------------------------------------------------------------------- #
class CheckGrid:
    """A compact grid of independent, individually-enableable checkboxes.

    Callbacks query live state so the grid always reflects the current document:
        is_enabled(col_index, variant) -> bool
        is_checked(col_index, variant) -> bool
        on_toggle(col_index, variant)       (called on a click of an enabled cell)
        on_toggle_many(cells)               (optional; a list of (col, variant) to
                                             flip in one batch -- used for row and
                                             column title clicks so they re-render
                                             once. Falls back to on_toggle.)

    Clicking a column title toggles that whole column and a row title that whole
    row: if every enabled cell is checked they all clear, otherwise they all set.
    """

    def __init__(self, ax, variants, row_labels, columns, groups,
                 is_enabled, is_checked, on_toggle, on_toggle_many=None):
        self.ax = ax
        self.variants = variants
        self.row_labels = row_labels
        self.columns = columns
        self.groups = groups
        self.is_enabled = is_enabled
        self.is_checked = is_checked
        self.on_toggle = on_toggle
        self.on_toggle_many = on_toggle_many
        self.ncols = len(columns)
        self.nrows = len(variants)
        ax.figure.canvas.mpl_connect("button_press_event", self._on_click)
        self.draw()

    def _frame(self):
        self.ax.clear()
        self.ax.set_axis_off()
        self.ax.set_xlim(-1.7, self.ncols + 0.1)
        self.ax.set_ylim(self.nrows + 0.1, -1.7)  # inverted: row 0 on top

    def draw(self):
        self._frame()
        ax = self.ax
        for label, c0, c1 in self.groups:
            if label == "aux":
                continue
            xc = (c0 + c1 + 1) / 2.0
            ax.text(xc, -1.25, label, ha="center", va="center",
                    fontsize=7, fontweight="bold", color="#333333")
            ax.plot([c0 + 0.05, c1 + 0.95], [-0.75, -0.75],
                    color="#aaaaaa", lw=0.8)
        for c, (_k, _kind, lbl) in enumerate(self.columns):
            ax.text(c + 0.5, -0.35, lbl, ha="center", va="center", fontsize=7)
        for r, v in enumerate(self.variants):
            ax.text(-0.15, r + 0.5, self.row_labels[r], ha="right",
                    va="center", fontsize=7)
            for c in range(self.ncols):
                en = self.is_enabled(c, v)
                self._cell(c, r, en, en and self.is_checked(c, v))

    def _cell(self, c, r, enabled, checked):
        x, y, s = c + 0.5, r + 0.5, 0.44
        face = "white" if enabled else "#e9e9e9"
        edge = "#333333" if enabled else "#c3c3c3"
        self.ax.add_patch(Rectangle((x - s, y - s), 2 * s, 2 * s,
                                    facecolor=face, edgecolor=edge, lw=1.0))
        if checked:
            i = s * 0.56
            self.ax.add_patch(Rectangle((x - i, y - i), 2 * i, 2 * i,
                                        facecolor="#1f77b4", edgecolor="none"))

    def _apply(self, flip):
        """Flip a list of (col, variant) cells and refresh the grid once."""
        if not flip:
            return
        if self.on_toggle_many is not None:
            self.on_toggle_many(flip)
        else:
            for c, v in flip:
                self.on_toggle(c, v)
        self.draw()
        self.ax.figure.canvas.draw_idle()

    def _toggle_cells(self, cells):
        """Smart-toggle enabled ``cells``: clear all if all set, else set all."""
        cells = [(c, v) for c, v in cells if self.is_enabled(c, v)]
        if not cells:
            return
        target = not all(self.is_checked(c, v) for c, v in cells)
        self._apply([(c, v) for c, v in cells
                     if self.is_checked(c, v) != target])

    def _on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None \
                or event.ydata is None:
            return
        c = int(np.floor(event.xdata))
        r = int(np.floor(event.ydata))
        # Column title band (just above the cells) -> toggle the whole column.
        if r == -1 and 0 <= c < self.ncols:
            self._toggle_cells([(c, v) for v in self.variants])
            return
        # Row title band (left of the cells) -> toggle the whole row.
        if c == -1 and 0 <= r < self.nrows:
            self._toggle_cells([(cc, self.variants[r])
                                for cc in range(self.ncols)])
            return
        if 0 <= c < self.ncols and 0 <= r < self.nrows:
            v = self.variants[r]
            if self.is_enabled(c, v):
                self.on_toggle(c, v)
                self.draw()
                self.ax.figure.canvas.draw_idle()


class Dropdown:
    """A one-line dropdown: a header button that expands a clickable list."""

    def __init__(self, fig, rect, options, initial, on_select):
        self.fig = fig
        self.options = options
        self.on_select = on_select
        self.current = initial
        self.expanded = False

        self.ax_header = fig.add_axes(rect)
        self.btn = Button(self.ax_header, self._label())
        self.btn.label.set_fontsize(9)
        self.btn.on_clicked(self._toggle)

        x, y, w, h = rect
        n = len(options)
        self.ax_list = fig.add_axes([x, y - h * n, w, h * n])
        self.ax_list.set_visible(False)
        self._draw_list()
        fig.canvas.mpl_connect("button_press_event", self._on_list_click)

    def _label(self):
        return f"View: {self.current}  ▾"

    def _draw_list(self):
        ax = self.ax_list
        ax.clear()
        ax.set_axis_off()
        n = len(self.options)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, n)
        for i, opt in enumerate(self.options):
            yb = n - i - 1
            ax.add_patch(Rectangle((0, yb), 1, 1, facecolor="#f5f5f5",
                                   edgecolor="#cccccc"))
            ax.text(0.06, yb + 0.5, opt, va="center", ha="left", fontsize=9)

    def _toggle(self, _event):
        self.expanded = not self.expanded
        self.ax_list.set_visible(self.expanded)
        self.fig.canvas.draw_idle()

    def _on_list_click(self, event):
        if not self.expanded or event.inaxes is not self.ax_list:
            return
        n = len(self.options)
        i = n - 1 - int(np.floor(event.ydata))
        if 0 <= i < n:
            self.current = self.options[i]
            self.btn.label.set_text(self._label())
            self.expanded = False
            self.ax_list.set_visible(False)
            self.on_select(self.current)
            self.fig.canvas.draw_idle()


# --------------------------------------------------------------------------- #
# Viewer
# --------------------------------------------------------------------------- #
class AircraftViewer:
    def __init__(self, path=None, prefs_path=None):
        self.path = path or self._default_path()
        self._prefs_path = prefs_path or self._default_prefs_path()
        self.doc = aio.load_json(self.path)
        self._ensure_gt_2d_consistent()
        self._scenario = None      # loaded multi-frame scenario (or None)
        self._frame_idx = 0        # current frame within the scenario
        self._playing = False      # Play/Pause auto-advance state
        self._play_timer = None    # matplotlib canvas timer driving playback
        self._save_all_enabled = False  # Save All gated on a full solve
        self.view = "2D"
        self.show_legends = True
        self.show_local_axes = True
        self.show_weights = False   # ShowWeights checkbox: overlay weights in 2D
        self.visible = {}
        self._undo_stack = []      # GT snapshots for the Change-GT view
        self._edit_anchor = None   # frozen virtual-scene anchor (edit view)
        self._traj_diff = False    # 3D-trajectory view: Space toggles abs/diff
        self.noise_target = "2D"   # radio: which Noisy_GT block to re-sample
        self.noise_sigma = {t: p["default"] for t, p in NOISE_PARAMS.items()}
        self.outlier_prob = 0.0    # per-keypoint gross-outlier rate in 2D Noisy_GT
        # Noise is reproducible: each sample's RNG is seeded from
        # (base, frame, target, sigma), so the same noise level on the same
        # frame/component always yields the same Noisy_GT (across presses and
        # runs). See _sample_noisy_doc.
        self._noise_seed = 0
        self._last_solve_source = None  # last solve's input variant; it is the
                                        # error reference of the 2D-results view
        # Algorithm parameters (Set Algo Params form). Priority: built-in
        # defaults < the document's own Algorithm_parameters block < the
        # remembered last choice (prefs file), so a Set-Algo-Params choice
        # sticks across runs.
        self.algo_params = self._startup_algo_params()
        # Weight parameters (Set Weights form), same priority chain as algo params.
        self.weight_params = self._startup_weight_params()
        # Filter parameters (Set Filter Params form), same priority chain.
        self.filter_params = self._startup_filter_params()
        self._refresh_corrected_velocity()  # populate the live Computed velocity
        self._init_visibility()

        # Prototype Dialog state (UI only for now): the last-loaded prototype
        # rows, the path they came from, and the master Enable toggle. Each row
        # is {"name","icon","body_length","wing_span","alpha","use"}; the final
        # UNKNOWN row has no icon and blank dimensions.
        self._prototypes = []
        self._prototypes_path = None
        self._prototypes_enabled = True
        # Prototype-matching knobs (Prototype Dialog upper row + Prototype
        # Matching view); see prototype_based_matching.DEFAULTS.
        self._match_params = dict(pbm.DEFAULTS)

        self.fig = None
        self.ax = None
        self._grid = None
        self._scene3d_drawn = False
        self._scene3d_kind = None   # "scheme" | "results": 3D scenes differ in
                                    # scale, so the kept camera is per-kind
        self._refit_3d = False      # next 3D render re-fits limits (keeps angle)
        self._home3d = None
        self._ax_sc2d = None        # scenario-results stacked axes (built lazily
        self._ax_sc3d = None        # in build_figure)
        self._ax_scang = None
        self._scn_xlim = None       # scenario-results x-zoom (frames); None=full
        self._scn_press = None      # (pixel_x, data_x, axes) of a scenario press

    @staticmethod
    def _default_path():
        out = os.path.join(_ROOT, "outputs", "aircraft_output.json")
        return out if os.path.exists(out) else \
            os.path.join(_ROOT, "inputs", "aircraft_input.json")

    # ----------------------------------------- algorithm-parameter prefs #
    @staticmethod
    def _default_prefs_path():
        """Where the last Set-Algo-Params choice is remembered across runs.

        Overridable with the RECONSTRUCT3D_PREFS environment variable (used by
        the tests to stay out of the real user config).
        """
        env = os.environ.get("RECONSTRUCT3D_PREFS")
        if env:
            return env
        base = os.environ.get("XDG_CONFIG_HOME") or \
            os.path.join(os.path.expanduser("~"), ".config")
        return os.path.join(base, "reconstruct3d", "algo_params.json")

    def _load_prefs(self):
        """Remembered algorithm parameters, or {} if none / unreadable."""
        try:
            with open(self._prefs_path) as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_prefs(self):
        """Persist the current algorithm + weight parameters (remembered choice).

        Weight params are stored under the reserved ``_weight_params`` key, which
        ``_startup_algo_params`` ignores (it only picks algo-param keys).
        """
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self._prefs_path)),
                        exist_ok=True)
            data = dict(self.algo_params)
            data["_weight_params"] = dict(getattr(self, "weight_params", {}))
            data["_filter_params"] = dict(getattr(self, "filter_params", {}))
            with open(self._prefs_path, "w") as fh:
                json.dump(data, fh, indent=2)
        except Exception:  # pragma: no cover - best-effort persistence
            pass

    def _startup_algo_params(self):
        """Effective parameters at load: defaults < doc block < remembered pref.

        The remembered Set-Algo-Params choice wins so it genuinely sticks from
        one run to the next (otherwise a loaded output file, which always
        carries its own Algorithm_parameters block, would shadow it). When no
        preference has been set, a document's embedded params still apply.
        """
        p = dict(algo.DEFAULT_ALGO_PARAMS)
        for layer in (self.doc.get("Algorithm_parameters") or {},
                      self._load_prefs()):
            p.update({k: v for k, v in layer.items() if k in p})
        try:
            return algo.algo_params(override=p)   # validates values
        except ValueError:                        # corrupt pref value
            return dict(algo.DEFAULT_ALGO_PARAMS)

    def _startup_weight_params(self):
        """Effective weight params at load: defaults < doc block < remembered."""
        p = dict(algo.DEFAULT_WEIGHT_PARAMS)
        prefs = self._load_prefs().get("_weight_params") or {}
        for layer in (self.doc.get("Weight_parameters") or {}, prefs):
            p.update({k: v for k, v in layer.items() if k in p})
        try:
            return algo.weight_params(override=p)
        except ValueError:
            return dict(algo.DEFAULT_WEIGHT_PARAMS)

    def _startup_filter_params(self):
        """Effective filter params at load: defaults < remembered preference."""
        p = dict(tf.DEFAULT_FILTER_PARAMS)
        prefs = self._load_prefs().get("_filter_params") or {}
        p.update({k: v for k, v in prefs.items() if k in p})
        try:
            return tf.filter_params(override=p)
        except ValueError:
            return tf.filter_params()

    # --------------------------------------------------------- visibility #
    def _init_visibility(self):
        """Default: GT checked wherever the field exists; everything else off."""
        self.visible = {}
        for c, (_k, _kind, _lbl) in enumerate(COLUMNS):
            for v in DISPLAY_VARIANTS:
                self.visible[(c, v)] = (v == "GT") and self._cell_enabled(c, v)

    def _sync_visibility(self):
        """After load/solve: drop any selection whose field became null."""
        for c, (_k, _kind, _lbl) in enumerate(COLUMNS):
            for v in DISPLAY_VARIANTS:
                if self.visible.get((c, v)) and not self._cell_enabled(c, v):
                    self.visible[(c, v)] = False

    def _auto_show_variant(self, variant):
        """Check ``variant``'s keypoint cells wherever it now has data.

        Called after a solve (Computed) or Filter All (FiltCmp) so the fresh
        result is visible at once; the user can still uncheck it in the grid.
        """
        for c, (_k, kind, _lbl) in enumerate(COLUMNS):
            if kind in ("2D", "3D") and self._cell_enabled(c, variant):
                self.visible[(c, variant)] = True

    def _cell_enabled(self, c, variant):
        key, kind, _lbl = COLUMNS[c]
        if variant == FILT:
            # FiltCmp lives in doc["Filtered"] (keypoints only; no vel/range).
            fb = self.doc.get("Filtered")
            if fb is None:
                return False
            if kind == "2D":
                return fb["coords_2d"].get(ELEMENT_2D[key]) is not None
            if kind == "3D" and key in ELEMENT_2D:
                return fb["coords_3d"].get(key) is not None
            return False
        if kind == "2D":
            return self.doc["Coordinates_2D"][ELEMENT_2D[key]][variant] is not None
        if kind == "3D" and key in ELEMENT_2D:
            # 3D keypoints have no Noisy_GT: the noisy algorithm inputs are
            # 2D + velocity + range only.
            return (variant != "Noisy_GT"
                    and self.doc["Coordinates_3D"][key].get(variant) is not None)
        if key == "velocity":
            return self.doc["Velocity_vector_3D"][variant] is not None
        if key == "range":
            return self.doc["Range_meters"][variant] is not None
        return False

    def _cell_checked(self, c, variant):
        return bool(self.visible.get((c, variant)))

    def _toggle(self, c, variant):
        self.visible[(c, variant)] = not self.visible.get((c, variant))
        self.render()
        self.fig.canvas.draw_idle()

    def _toggle_many(self, cells):
        """Flip several (col, variant) cells at once, then render once.

        Used by the grid's row/column title clicks so a whole row or column
        toggles with a single redraw.
        """
        for c, variant in cells:
            self.visible[(c, variant)] = not self.visible.get((c, variant))
        self.render()
        self.fig.canvas.draw_idle()

    def _col_index(self, key, kind):
        for c, (k, knd, _lbl) in enumerate(COLUMNS):
            if k == key and knd == kind:
                return c
        raise KeyError((key, kind))

    def _is_visible(self, key, kind, variant):
        return self._cell_checked(self._col_index(key, kind), variant)

    def _variant_curve_visible(self, variant):
        """True if any keypoint cell for ``variant`` is checked in the Show grid.

        The scenario error/dimension plots draw one aggregate curve per variant
        (no per-keypoint split), so a whole-variant flag gates them: toggling the
        Cmp or Filt row in the grid shows/hides that variant's error curve.
        """
        return any(kind in ("2D", "3D") and self._cell_checked(c, variant)
                   for c, (_k, kind, _lbl) in enumerate(COLUMNS))

    @staticmethod
    def _legend_if_labeled(ax, loc="upper right", fontsize=8):
        """Draw a legend only if the axes has labelled artists (avoids the
        "No artists with labels" warning when every curve is toggled off)."""
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc=loc, fontsize=fontsize)

    # --------------------------------------------------------------- data #
    def point2d(self, element, variant):
        if variant == FILT:
            fb = self.doc.get("Filtered")
            px = None if fb is None else fb["coords_2d"].get(ELEMENT_2D[element])
            return None if px is None else np.array([px[0], px[1]], dtype=float)
        entry = self.doc["Coordinates_2D"][ELEMENT_2D[element]][variant]
        return None if entry is None else np.array([entry["u"], entry["v"]])

    def point3d(self, element, variant):
        if variant == FILT:
            fb = self.doc.get("Filtered")
            P = None if fb is None else fb["coords_3d"].get(element)
            return None if P is None else np.array(P, dtype=float)
        # .get(): 3D keypoints carry no Noisy_GT key (see aio.VARIANTS_3D)
        entry = self.doc["Coordinates_3D"][element].get(variant)
        return None if entry is None else \
            np.array([entry["X"], entry["Y"], entry["Z"]])

    def velocity(self, variant):
        if variant == FILT:             # no filtered velocity
            return None
        entry = self.doc["Velocity_vector_3D"][variant]
        return None if entry is None else \
            np.array([entry["V_x"], entry["V_y"], entry["V_z"]])

    # --------------------------------------------- tail fin (derived) #
    @staticmethod
    def _fin_from_points(P1, P2, P3w, P4w):
        """Fin segment (tail, tip) from the four keypoints, or None.

        tip = P1 + FIN_FRACTION * |P2-P1| * Z_local with
        Z_local = normalize((P4-P3) x (P2-P1)) — the aircraft's local "up".
        """
        if any(p is None for p in (P1, P2, P3w, P4w)):
            return None
        Y = P2 - P1
        Z = np.cross(P4w - P3w, Y)
        n = np.linalg.norm(Z)
        if n < 1e-12:
            return None
        return P1, P1 + FIN_FRACTION * np.linalg.norm(Y) * (Z / n)

    def _fin_segment(self, variant):
        """Fin segment of ``variant`` in camera coordinates, or None."""
        pts = {el: self.point3d(el, variant) for el in KEYPOINTS}
        return self._fin_from_points(pts["P1_tail"], pts["P2_nose"],
                                     pts["P3_left_wing"], pts["P4_right_wing"])

    # --------------------------------------------- GT 2D/3D consistency #
    def _check_gt_2d_consistency(self):
        """Re-derive any stale 2D GT from the 3D GT; return corrected elements.

        The 2D GT pixels must always be the pinhole projection of the 3D GT
        points. Loaded files may violate this; stale (or missing) values are
        corrected in place.
        """
        fx, fy, cx, cy = aio.camera_intrinsics(self.doc["Camera_parameters"])
        fixed = []
        for el in KEYPOINTS:
            P = self.point3d(el, "GT")
            if P is None or P[2] <= 1e-9:
                continue              # nothing to project from
            proj = aio.project_pixel(P, fx, fy, cx, cy)
            stored = self.point2d(el, "GT")
            if stored is None or np.max(np.abs(stored - proj)) > GT2D_TOL_PX:
                self.doc["Coordinates_2D"][ELEMENT_2D[el]]["GT"] = aio.vec2(proj)
                fixed.append(el)
        return fixed

    def _ensure_gt_2d_consistent(self, show=True):
        """Run the GT 2D check after a load; pop an info box if it corrected.

        ``show=False`` (used when stepping through a scenario) applies the same
        correction silently, so no box pops on every frame change.
        """
        fixed = self._check_gt_2d_consistency()
        if fixed and show:
            self._show_info(
                "2D GT corrected",
                "The 2D GT points in the loaded JSON did not match the "
                "pinhole projection of the 3D GT points for:\n\n    "
                + ", ".join(fixed) +
                "\n\nThey were re-derived from the 3D GT. The document in "
                "memory is now consistent; use Save JSON to persist it.")
        return fixed

    def _priority_variant_2d(self, elements):
        for v in VARIANTS:
            if all(self._is_visible(el, "2D", v) and self.point2d(el, v) is not None
                   for el in elements):
                return v
        return None

    # ------------------------------------------------------------- figure #
    def build_figure(self):
        self.fig = plt.figure(figsize=(14, 8))
        try:
            self.fig.canvas.manager.set_window_title("Aircraft 3D-2D viewer")
        except Exception:
            pass
        self.ax = self.fig.add_axes(AXES_RECT)
        self.ax3d = self.fig.add_axes(AXES_RECT, projection="3d")
        self.ax3d.set_visible(False)
        # Scenario-results view: four stacked time-series axes (2D px, 3D m,
        # body-angle deg, roll deg over frames) sharing the main plotting region,
        # hidden until that view is selected. The Scenario: Dimensions view
        # reuses the first three (BodyLength / WingsSpan / Alpha).
        x, _, w, _ = AXES_RECT
        self._ax_sc2d = self.fig.add_axes([x, 0.71, w, 0.20])   # 2D error (px)
        self._ax_sc3d = self.fig.add_axes([x, 0.50, w, 0.17])   # 3D error (m)
        self._ax_scang = self.fig.add_axes([x, 0.29, w, 0.17])  # body angle (°)
        self._ax_scroll = self.fig.add_axes([x, 0.08, w, 0.17])  # roll (°)
        for a in (self._ax_sc2d, self._ax_sc3d, self._ax_scang,
                  self._ax_scroll):
            a.set_visible(False)
        # 3D-trajectory view: seven stacked time-series axes (X, Y, Z, Yaw,
        # Pitch, Roll, Range over frames), hidden until that view is selected.
        # Their exact positions are set each render in _render_trajectory.
        self._ax_traj = [self.fig.add_axes([x, 0.08, w, 0.11]) for _ in range(7)]
        for a in self._ax_traj:
            a.set_visible(False)

        # Free the arrow keys from matplotlib's default back/forward bindings so
        # they can drive 3D panning.
        for km in ("keymap.back", "keymap.forward"):
            mpl.rcParams[km] = [k for k in mpl.rcParams[km]
                                if k not in ("left", "right", "up", "down")]
        # Free "s" for the wings-slide edit control (ctrl+s still saves) and
        # "q" for the body-length control (ctrl+w still quits).
        mpl.rcParams["keymap.save"] = [k for k in mpl.rcParams["keymap.save"]
                                       if k != "s"]
        mpl.rcParams["keymap.quit"] = [k for k in mpl.rcParams["keymap.quit"]
                                       if k != "q"]
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        # Scenario-results interaction: drag=zoom X, click=go to frame,
        # double-click=reset to the full view.
        self.fig.canvas.mpl_connect("button_press_event", self._on_scn_press)
        self.fig.canvas.mpl_connect("button_release_event", self._on_scn_release)

        self._build_controls()
        self.render()
        return self.fig

    def _build_controls(self):
        self.fig.text(0.012, 0.947, "Show  (variant × element)", fontsize=10,
                      fontweight="bold")
        ax_grid = self.fig.add_axes([0.012, 0.63, 0.25, 0.305])
        # Four variant rows (GT/Noisy/Computed/FiltCmp) in the same axes box, so
        # CheckGrid auto-scales the cells smaller to keep the panel's footprint.
        row_labels = [VARIANT_SHORT[v] for v in DISPLAY_VARIANTS]
        self._grid = CheckGrid(ax_grid, DISPLAY_VARIANTS, row_labels, COLUMNS,
                               GROUPS,
                               is_enabled=self._cell_enabled,
                               is_checked=self._cell_checked,
                               on_toggle=self._toggle,
                               on_toggle_many=self._toggle_many)

        ax_leg = self.fig.add_axes([0.015, 0.535, 0.16, 0.085])
        self._leg_check = CheckButtons(
            ax_leg, ["Legends", "Local axes"],
            [self.show_legends, self.show_local_axes])
        for lbl in self._leg_check.labels:
            lbl.set_fontsize(9)
        self._leg_check.on_clicked(self._on_checkbox)

        # Load / Solve / Save -- same order as the scenario row below.
        ax_load = self.fig.add_axes([0.015, 0.475, 0.078, 0.045])
        self._btn_load = Button(ax_load, "Load JSON")
        self._btn_load.on_clicked(self._on_load)
        ax_slv = self.fig.add_axes([0.097, 0.475, 0.078, 0.045])
        self._btn_solve = Button(ax_slv, "Solve")
        self._btn_solve.on_clicked(lambda _e: self._solve())
        ax_save = self.fig.add_axes([0.179, 0.475, 0.078, 0.045])
        self._btn_save = Button(ax_save, "Save JSON")
        self._btn_save.on_clicked(self._on_save)

        # Noise controls. "Noise level" labels the small Up/Down pair; the
        # Outliers-prob dropdown sits directly under them; the target radio is to
        # the right.
        self.fig.text(0.015, 0.442, "Noise level", fontsize=8, fontweight="bold")
        ax_nu = self.fig.add_axes([0.015, 0.400, 0.055, 0.038])
        self._btn_noise_up = Button(ax_nu, "Up")
        self._btn_noise_up.on_clicked(lambda _e: self._on_noise(up=True))
        ax_nd = self.fig.add_axes([0.015, 0.358, 0.055, 0.038])
        self._btn_noise_down = Button(ax_nd, "Down")
        self._btn_noise_down.on_clicked(lambda _e: self._on_noise(up=False))

        # Outliers prob: dropdown UNDER the noise-level buttons. Per-keypoint rate
        # at which a 2D keypoint is made a gross outlier (OUTLIER_PROB_OPTIONS /
        # _sample_noisy_doc). A real Tk combobox (the app's backend); skipped under
        # a headless/Agg backend, where the value stays at its default 0.
        self.fig.text(0.015, 0.343, "Outliers prob", fontsize=8, fontweight="bold")
        self._outlier_combo_rect = (0.015, 0.305, 0.075, 0.030)
        self._build_outlier_combobox()

        # Noise target: which Noisy_GT block the Up/Down buttons act on.
        self.fig.text(0.090, 0.442, "Target", fontsize=8, fontweight="bold")
        ax_nt = self.fig.add_axes([0.090, 0.347, 0.050, 0.093])
        ax_nt.set_facecolor("#f2f2f2")
        self._noise_radio = RadioButtons(ax_nt, list(NOISE_PARAMS),
                                         active=0)
        for lbl in self._noise_radio.labels:
            lbl.set_fontsize(8)
        self._noise_radio.on_clicked(self._on_noise_target)

        # Set Algo Params / Set Weights: stacked to the right of the Noise-target
        # radio, with the ShowWeights checkbox beside Set Weights.
        ax_prm = self.fig.add_axes([0.156, 0.388, 0.081, 0.048])
        self._btn_params = Button(ax_prm, "Set Algo Params")
        self._btn_params.on_clicked(self._on_set_params)

        ax_wts = self.fig.add_axes([0.156, 0.336, 0.081, 0.048])
        self._btn_weights = Button(ax_wts, "Set Weights")
        self._btn_weights.on_clicked(self._on_set_weights)

        # Set Filter Params: to the right of Set Algo Params (temporal filtering).
        ax_fprm = self.fig.add_axes([0.241, 0.388, 0.081, 0.048])
        self._btn_filter_params = Button(ax_fprm, "Set Filter Params")
        self._btn_filter_params.on_clicked(self._on_set_filter_params)

        # ShowWeights: overlay per-keypoint weights in the 2D views.
        ax_showw = self.fig.add_axes([0.241, 0.333, 0.093, 0.052])
        ax_showw.set_facecolor("none")
        self._showw_check = CheckButtons(ax_showw, ["ShowWeights"],
                                         [self.show_weights])
        for lbl in self._showw_check.labels:
            lbl.set_fontsize(8)
        self._showw_check.on_clicked(self._on_show_weights)

        for btn in (self._btn_load, self._btn_save, self._btn_solve,
                    self._btn_params, self._btn_weights, self._btn_filter_params,
                    self._btn_noise_up, self._btn_noise_down):
            btn.label.set_fontsize(8)
        self._btn_solve.label.set_fontweight("bold")   # emphasize Solve

        # Reject/accept banner for "joint constrained": figure-level so it shows
        # over whichever view is active. Updated in render() from doc["Rejection"].
        self._reject_banner = self.fig.text(
            0.63, 0.978, "", fontsize=11, fontweight="bold",
            ha="center", va="top", color="#b00020")

        self._status = self.fig.text(
            0.015, 0.283, self._status_text(), fontsize=7, va="top",
            family="monospace")

        # Scenario (multi-frame) controls, lower-left corner, two rows (a small
        # gap separates each row's groups):
        #   1: Load Scenario | << Prev Next >> Play
        #   2: Solve Full | Solve by Frame, Fix Flip, Rigid Refit, Filter All
        #      (the steps Solve Full runs, in its order) | Save All
        self.fig.text(0.015, 0.252, "Scenario (multi-frame)", fontsize=9,
                      fontweight="bold")
        scn_w, scn_gap, grp_gap = 0.044, 0.004, 0.012

        def _scn_row(y, groups):
            """Button axes for ``groups`` (lists of widths), left to right."""
            axes, x = [], 0.015
            for g, widths in enumerate(groups):
                x += (grp_gap - scn_gap) if g else 0.0
                for w in widths:
                    axes.append(self.fig.add_axes([x, y, w, 0.045]))
                    x += w + scn_gap
            return axes

        (ax_load_scn, ax_jprev, ax_prev, ax_next, ax_jnext,
         ax_play) = _scn_row(0.205, [[scn_w],
                                     [0.040, 0.048, 0.048, 0.040, 0.060]])
        (ax_solve_full, ax_solve_by_frame, ax_fix_flip, ax_rigid_refit,
         ax_filter_all, ax_save_all, ax_save_replay) = _scn_row(
             0.15, [[scn_w], [scn_w] * 4, [scn_w, scn_w]])
        self._btn_load_scn = Button(ax_load_scn, "Load\nScenario")
        self._btn_load_scn.on_clicked(self._on_load_scenario)
        self._btn_solve_full = Button(ax_solve_full, "Solve\nFull")
        self._btn_solve_full.on_clicked(self._on_solve_full)
        self._btn_solve_by_frame = Button(ax_solve_by_frame, "Solve by\nFrame")
        self._btn_solve_by_frame.on_clicked(self._on_solve_by_frame)
        self._btn_save_all = Button(ax_save_all, "Save\nAll")
        self._btn_save_all.on_clicked(self._on_save_all)
        self._btn_save_replay = Button(ax_save_replay, "Save\nReplay")
        self._btn_save_replay.on_clicked(self._on_save_scenario_to_replay)
        self._btn_fix_flip = Button(ax_fix_flip, "Fix\nFlip")
        self._btn_fix_flip.on_clicked(self._on_fix_flip)
        self._btn_rigid_refit = Button(ax_rigid_refit, "Rigid\nRefit")
        self._btn_rigid_refit.on_clicked(self._on_rigid_refit)
        self._btn_filter_all = Button(ax_filter_all, "Filter\nAll")
        self._btn_filter_all.on_clicked(self._on_filter_all)
        self._btn_jump_prev = Button(ax_jprev, "<<")
        self._btn_jump_prev.on_clicked(
            lambda _e: self._on_frame_step(-SCENARIO_JUMP))
        self._btn_prev = Button(ax_prev, "Prev")
        self._btn_prev.on_clicked(lambda _e: self._on_frame_step(-1))
        self._btn_next = Button(ax_next, "Next")
        self._btn_next.on_clicked(lambda _e: self._on_frame_step(1))
        self._btn_jump_next = Button(ax_jnext, ">>")
        self._btn_jump_next.on_clicked(
            lambda _e: self._on_frame_step(SCENARIO_JUMP))
        self._btn_play = Button(ax_play, "Play")
        self._btn_play.on_clicked(lambda _e: self._on_play_toggle())
        for btn in (self._btn_load_scn, self._btn_solve_full,
                    self._btn_solve_by_frame,
                    self._btn_save_all, self._btn_save_replay,
                    self._btn_fix_flip,
                    self._btn_rigid_refit, self._btn_filter_all,
                    self._btn_jump_prev, self._btn_prev,
                    self._btn_next, self._btn_jump_next, self._btn_play):
            btn.label.set_fontsize(8)
        for btn in (self._btn_load_scn, self._btn_solve_full,
                    self._btn_solve_by_frame,
                    self._btn_save_all, self._btn_save_replay,
                    self._btn_fix_flip,
                    self._btn_rigid_refit, self._btn_filter_all):
            btn.label.set_linespacing(0.95)   # two-line labels fit the row
        self._btn_solve_full.label.set_fontweight("bold")   # the one-click run
        self._set_save_all_enabled(False)   # until every frame is solved
        self._frame_status = self.fig.text(
            0.015, 0.115, "frame –/–", fontsize=9, family="monospace")

        # Prototype Dialog: own row in the lower-left corner, under the scenario
        # controls. Opens a Tk dialog to load/show known aircraft prototypes.
        ax_proto = self.fig.add_axes([0.015, 0.045, 0.11, 0.045])
        self._btn_prototype = Button(ax_proto, "Prototype\nDialog")
        self._btn_prototype.on_clicked(self._on_prototype_dialog)
        self._btn_prototype.label.set_fontsize(8)
        self._btn_prototype.label.set_linespacing(0.95)

        # Dropdown created last so its expanded list axes is on top of every
        # other widget in z-order. The rect positions the header at the top of
        # the left panel; the list opens downward over the check grid.
        self._dropdown = Dropdown(
            self.fig, [0.012, 0.955, 0.25, 0.038], VIEW_OPTIONS, "2D",
            on_select=self._on_view)

    def _status_text(self):
        return f"file: {os.path.relpath(self.path, _ROOT)}"

    # -------------------------------------------------------------- events #
    def _on_checkbox(self, label):
        if label == "Legends":
            self.show_legends = not self.show_legends
        else:  # "Local axes"
            self.show_local_axes = not self.show_local_axes
        self.render()
        self.fig.canvas.draw_idle()

    def _on_view(self, label):
        self.view = VIEW_KEY[label]
        # Change GT: freeze the virtual-scene anchor at the entry configuration
        # (so GT edits move only the aircraft) and start from aircraft view (4).
        self._edit_anchor = self._scheme_anchor() if self.view == "edit" \
            else None
        self.render()
        if self.view == "edit":
            view = self._view3d_aircraft45()
            if view is not None:
                self.ax3d.view_init(**view)
        self.fig.canvas.draw_idle()

    def _on_load(self, _event):
        path = self._ask_open()
        if not path:
            return
        if self._playing:
            self._stop_play()
        self._scenario = None           # a single-file load leaves scenario mode
        self._set_save_all_enabled(False)
        self._install_doc(aio.load_json(path), path)

    def _install_doc(self, doc, path_label, silent_gt2d=False):
        """Make ``doc`` the live document and refresh everything around it.

        Shared by single-file loads (``_on_load``) and scenario frame steps
        (``_apply_scenario_frame``, which passes ``silent_gt2d=True`` so the
        GT-2D correction does not pop a box on every frame).
        """
        self.path = path_label
        self.doc = doc
        self._ensure_gt_2d_consistent(show=not silent_gt2d)
        self._undo_stack = []
        self._last_solve_source = None
        self.algo_params = self._startup_algo_params()
        self._refresh_corrected_velocity()
        if self.view == "edit":    # re-anchor the edit scene to the new data
            self._edit_anchor = self._scheme_anchor()
        self._init_visibility()
        self._status.set_text(self._status_text())
        self._update_frame_status()
        self._grid.draw()
        self.render()
        self.fig.canvas.draw_idle()

    # ----------------------------------------------- multi-frame scenarios #
    def _on_load_scenario(self, _event):
        if self._playing:
            self._stop_play()
        folder = self._ask_folder()
        if not folder:
            return
        try:
            scn = load_scenario(folder)
        except Exception as exc:  # pragma: no cover - surfaced in the GUI
            self._status.set_text(f"scenario load failed: {exc}")
            self.fig.canvas.draw_idle()
            return
        # Build a persistent document per frame: GT from the JSONs plus a
        # Noisy_GT sampled from the current noise sigmas. Computed stays null
        # until Solve (this frame) or Solve Full / Solve by Frame (every
        # frame). Keeping the docs means navigation/Play replays stored
        # GT+Noisy+Computed per frame.
        scn["label"] = os.path.join(scn["folder"], scn["prefix"].rstrip("_"))
        docs = []
        for i in range(scn["n"]):
            d = scenario_doc(scn, i)
            for target in NOISE_PARAMS:
                self._sample_noisy_doc(d, target, self.noise_sigma[target],
                                       frame=i)
            docs.append(d)
        scn["docs"] = docs
        self._scenario = scn
        self._frame_idx = 0
        self._scn_xlim = None           # a new scenario opens at the full view
        self.algo_params = self._startup_algo_params()
        self.doc = docs[0]
        self._set_save_all_enabled(False)   # no solutions yet
        self._init_visibility()         # reset checkboxes once, on load
        self._apply_scenario_frame()

    def _apply_scenario_frame(self):
        """Show the current frame's stored document (GT+Noisy+Computed).

        Unlike a fresh load this keeps the checkbox selections and the per-frame
        Computed/Noisy data, so stepping/Play animates the stored solutions.
        """
        scn = self._scenario
        self.doc = scn["docs"][self._frame_idx]
        self.path = scn["label"]
        self._undo_stack = []
        # The aircraft translates between frames (esp. in the metre-scale "3D
        # results" view), so re-fit the 3D axis limits to this frame while
        # keeping the viewing angle; otherwise it drifts out of the kept frame.
        self._refit_3d = True
        self._refresh_corrected_velocity()
        self._sync_visibility()         # drop only selections now null
        if self.view == "edit":         # re-anchor the edit scene to this frame
            self._edit_anchor = self._scheme_anchor()
        self._status.set_text(self._status_text())
        self._update_frame_status()
        self._grid.draw()
        self.render()
        self.fig.canvas.draw_idle()

    def _on_frame_step(self, delta):
        """Prev/Next/jump: step the current frame, wrapping around the ends."""
        if self._scenario is None:
            return
        self._frame_idx = (self._frame_idx + delta) % self._scenario["n"]
        self._apply_scenario_frame()

    def _on_solve_full(self, _event):
        """Solve Full button: the whole scenario pipeline in ONE causal pass.

        Runs solve -> fix flip -> rigid refit -> filter frame by frame
        (``online_pipeline.OnlineTracker``), as a live tracker would: frame i
        is processed as it "arrives", using only frames <= i (the rigid-size
        window and the filter state are carried forward). This replaces the old
        four full sweeps; the result matches them frame for frame
        (unitests/test_online_pipeline.py). The four individual buttons remain
        for inspecting a single step in isolation.
        """
        if self._scenario is None:
            self._show_info("Solve Full", "Load a scenario first.")
            return None
        if self._playing:
            self._stop_play()
        docs = self._scenario["docs"]
        n = len(docs)
        if n == 0:
            return None
        step = max(1, n // 40)          # repaint ~40 times (redraw cost adds up)

        def _progress(k, _n):
            if k % step == 0 or k == _n:
                self._status.set_text(f"Solve Full (real-time)… {k}/{_n}")
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()

        try:
            tracker = op.OnlineTracker(
                algo_params=self.algo_params, weight_params=self.weight_params,
                filter_overrides=self.filter_params)
            c = tracker.run(docs, progress=_progress)
        except Exception as exc:  # pragma: no cover - surfaced in the GUI
            self._status.set_text(f"solve full failed: {exc}")
            self.fig.canvas.draw_idle()
            return None

        # Record the run for Save All, the same blocks the batch steps record.
        self._scenario["flip_fix_run"] = {"params": dict(ff.FLIP_PARAMS)}
        self._scenario["rigid_refit_run"] = {
            "params": {"unreject": rr.REFIT_PARAMS["unreject"],
                       "history_frames": int(self.filter_params.get(
                           "refit_history_frames", 0)),
                       "min_usable": rr.REFIT_PARAMS["min_usable"]},
            "final_geometry": tracker.last_geometry}
        self._scenario["filtered"] = True
        self._last_solve_source = \
            "Noisy_GT" if self.algo_params["input_noisy"] else "GT"
        self._set_save_all_enabled(c["failed"] == 0 and n > 0)
        self._sync_visibility()
        self._auto_show_variant("Computed")
        self._auto_show_variant(FILT)
        summary = (f"solved {c['solved']}/{n}"
                   + (f", {c['failed']} failed" if c["failed"] else "")
                   + f"; flip {c['switched']} switched; refit {c['refit']}"
                   + f"; filtered {c['filtered']}/{n}, {c['predicted']} predicted")
        # The stabilizer silently no-ops without a gimbal pose; warn (issue #5).
        if (self.algo_params.get("use_stabilizer_filter")
                and not any(d.get("Gimbal_pose") for d in docs)):
            summary += ("  [stabilizer ON but no Gimbal_pose in scenario — "
                        "filtered in camera frame]")
        self._status.set_text(self._status_text()
                              + f"  [solve full (real-time): {summary}]")
        self._grid.draw()
        self.render()
        self.fig.canvas.draw_idle()
        return summary

    def _on_solve_by_frame(self, _event):
        """Solve by Frame button: solve every scenario frame on its own.

        Uses the current algorithm parameters. The per-frame Computed solutions
        are stored in each frame's document, so navigation/Play replay them.
        Progress is shown in the status line and the canvas is flushed in chunks
        so the long (~seconds) loop stays responsive instead of freezing
        silently. Returns a short summary for Solve Full, or None when no frame
        could be solved.
        """
        if self._scenario is None:
            self._show_info("Solve by Frame", "Load a scenario first.")
            return None
        if self._playing:
            self._stop_play()
        docs = self._scenario["docs"]
        n = len(docs)
        step = max(1, n // 40)          # repaint ~40 times (redraw cost adds up)
        self._scenario["filtered"] = False   # re-solve invalidates old filtering
        # Causal multi-frame outlier detection up front (it is causal over the
        # ordered docs, so this matches the online tracker's inline per-frame
        # detection), so Solve Full == Solve by Frame + Fix Flip + Rigid Refit +
        # Filter All for every parameter combination. When off, clear any stale
        # flags from an earlier Solve Full so they are not dropped again.
        if self.algo_params.get("temporal_outliers"):
            src = "Noisy_GT" if self.algo_params.get("input_noisy", True) else "GT"
            to.detect_in_docs(
                docs, sigma_px=float(self.algo_params.get("sigma_px", 1.0)),
                threshold_sigma=float(
                    self.algo_params.get("temporal_outlier_sigma", 6.0)),
                source=src)
        else:
            for d in docs:
                d["Temporal_outliers_2D"] = []
        ok = fail = 0
        for i, d in enumerate(docs):
            d["Filtered"] = None
            try:
                algo.solve_document(d, params=self.algo_params,
                                    weights=self.weight_params)
                ok += 1
            except Exception:           # a bad frame must not abort the batch
                fail += 1
            if i % step == 0 or i == n - 1:
                self._status.set_text(
                    f"Solving by frame… {i + 1}/{n}"
                    + (f"  ({fail} failed)" if fail else ""))
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()
        self._last_solve_source = \
            "Noisy_GT" if self.algo_params["input_noisy"] else "GT"
        self._sync_visibility()
        self._auto_show_variant("Computed")     # show the fresh solutions
        # Save All is only allowed once EVERY frame has a solution.
        self._set_save_all_enabled(fail == 0 and n > 0)
        self._status.set_text(
            self._status_text()
            + f"  [solved by frame: {ok}/{n}"
            + (f", {fail} failed" if fail else "")
            + f"; {self._params_text()}]")
        self._grid.draw()
        self.render()
        self.fig.canvas.draw_idle()
        if ok == 0:
            return None
        return f"solved {ok}/{n}" + (f" ({fail} failed)" if fail else "")

    def _on_play_toggle(self):
        """Play/Pause: auto-advance frames until the end, then stop."""
        if self._scenario is None:
            return
        if self._playing:
            self._stop_play()
            return
        # Starting at the last frame replays from the beginning.
        if self._frame_idx >= self._scenario["n"] - 1:
            self._frame_idx = 0
            self._apply_scenario_frame()
        self._playing = True
        self._btn_play.label.set_text("Pause")
        if self._play_timer is None:
            self._play_timer = self.fig.canvas.new_timer(interval=120)
            self._play_timer.add_callback(self._play_tick)
        self._play_timer.start()
        self.fig.canvas.draw_idle()

    def _play_step(self):
        """Frames advanced per Play tick: span the scenario in <=500 ticks.

        step = ceil(n / PLAY_MAX_STEPS), at least 1 (e.g. 5000 frames -> 10,
        anything under 500 frames -> 1).
        """
        n = self._scenario["n"]
        return max(1, -(-n // PLAY_MAX_STEPS))

    def _play_tick(self):
        """Timer callback: advance one step, stopping at the scenario end."""
        if self._scenario is None or not self._playing:
            self._stop_play()
            return
        n = self._scenario["n"]
        if self._frame_idx >= n - 1:
            self._stop_play()           # reached the end
            return
        self._frame_idx = min(self._frame_idx + self._play_step(), n - 1)
        self._apply_scenario_frame()

    def _stop_play(self):
        self._playing = False
        if self._play_timer is not None:
            self._play_timer.stop()
        self._btn_play.label.set_text("Play")
        self.fig.canvas.draw_idle()

    def _set_save_all_enabled(self, enabled):
        """Enable/disable (and grey) the Save All button.

        Save All exports computed solutions, so it is only usable once every
        frame is solved; it is disabled again whenever the solutions go stale
        (noise re-sampled, algo params changed, a new scenario loaded).
        """
        self._save_all_enabled = bool(enabled)
        btn = getattr(self, "_btn_save_all", None)
        if btn is None:
            return
        face = "0.85" if enabled else "#ececec"
        btn.color = face
        btn.hovercolor = "0.95" if enabled else "#ececec"
        btn.ax.set_facecolor(face)
        btn.label.set_color("black" if enabled else "#b0b0b0")
        if self.fig is not None:
            self.fig.canvas.draw_idle()

    def _on_save_all(self, _event):
        """Save one JSON combining all scenario inputs + noisy + computed data.

        Enabled only after every frame was solved without failure (Solve Full
        or Solve by Frame), so every frame's Computed solution
        exists. Computed 3D / velocity / YPR are written back in the dataset's
        original (Y-up) camera frame to match the input files.
        """
        if not getattr(self, "_save_all_enabled", False) \
                or self._scenario is None:
            self._show_info("Save All", "Solve every frame first (Solve Full "
                            "or Solve by Frame; Save All stays disabled until "
                            "a full solution exists).")
            return
        scn = self._scenario
        default = f"{scn['prefix'].rstrip('_')}_scenario_reconstruct.json"
        path = self._ask_save_path(scn["folder"], default)
        if not path:
            return
        try:
            out = self._build_scenario_output()
            aio.save_json(path, out)
            self._status.set_text(
                f"saved scenario: {os.path.relpath(path, _ROOT)} "
                f"({scn['n']} frames)")
        except Exception as exc:  # pragma: no cover - surfaced in the GUI
            self._status.set_text(f"save all failed: {exc}")
        self.fig.canvas.draw_idle()

    # The replay export keeps every frame up to this many; larger scenarios are
    # strided down to about this count so the .csv stays light and scrubbable.
    REPLAY_MAX_FRAMES = 4000

    def _prototype_mesh_info(self, name):
        """Mesh path + mesh-local keypoints for a prototype model, or None.

        Reads the prototype's model JSON (``Aircraft_Mesh[0]``: ``mesh_path`` plus
        nose/tail/wing keypoints in the mesh's own frame). Cached per name; None
        when the model has no usable mesh (then the skeleton overlay is used).
        """
        cache = self.__dict__.setdefault("_proto_mesh_cache", {})
        if name in cache:
            return cache[name]
        info = None
        row = next((r for r in self._prototypes if r.get("name") == name), None)
        if row and row.get("path"):
            try:
                with open(row["path"], "r") as fh:
                    text = re.sub(r",(\s*[}\]])", r"\1", fh.read())  # trailing commas
                m = json.loads(text).get("Aircraft_Mesh", [{}])[0]
                mp = m.get("mesh_path")
                kp = ("nose", "tail", "left_wing", "right_wing")
                if mp and os.path.exists(mp) and all(k in m for k in kp):
                    info = {"mesh_path": mp,
                            "local": {k: np.asarray(m[k], dtype=float) for k in kp}}
            except Exception:
                info = None
        cache[name] = info
        return info

    def _frame_solution_points(self, doc, prefer_filtered):
        """Solution keypoints {tail,nose,left_wing,right_wing} in the viewer (camera)
        frame for one doc, or None when the chosen solution is incomplete.

        Prefers the Filtered trajectory when ``prefer_filtered`` (and present), else
        the per-frame Computed solve.
        """
        fb = doc.get("Filtered") if prefer_filtered else None
        pts = {}
        for src, (k3, _k2) in SCENARIO_KP.items():
            if fb is not None:
                P = fb.get("coords_3d", {}).get(k3)
                if P is None:
                    return None
                pts[src] = np.asarray(P, dtype=float)
            else:
                e = doc["Coordinates_3D"][k3].get("Computed")
                if e is None:
                    return None
                pts[src] = np.array([e["X"], e["Y"], e["Z"]], dtype=float)
        return pts

    @classmethod
    def _replay_stride(cls, n):
        """Frame stride for the replay export: 1 up to the cap, else ceil(n/cap)."""
        return 1 if n <= cls.REPLAY_MAX_FRAMES else -(-n // cls.REPLAY_MAX_FRAMES)

    def _on_save_scenario_to_replay(self, _event=None, outdir=None):
        """Export world-frame replay CSVs (for the replayScenario project).

        Builds ``outputs/scene4replay/{primitives,poses}.csv`` with the aircraft
        moving along its world trajectory, the camera fixed at the battery position
        but rotating with the gimbal, and (when solved) the 3D solution and matched
        prototype overlaid. Needs the dataset's ``<prefix>_coords_wrt_world.json``;
        the camera world pose per frame is recovered by rigidly fitting the GT
        keypoints (camera frame) onto their world coordinates. ``outdir`` overrides
        the default output directory (used by tests).
        """
        if self._scenario is None:
            self._show_info("Save Replay", "Load a scenario first (Load Scenario).")
            return
        import scenario_to_replay as s2r
        scn = self._scenario
        folder, prefix = scn.get("folder"), scn.get("prefix")
        world_path = os.path.join(folder or "", (prefix or "") +
                                  "_coords_wrt_world.json")
        if not os.path.exists(world_path):
            self._show_info("Save Replay",
                            "World replay needs the dataset's\n"
                            f"{os.path.basename(world_path)} (coords_wrt_world).")
            return
        try:
            world = aio.load_json(world_path).get("coords_wrt_world", [])
            world_by_id = {w.get("id", j): w for j, w in enumerate(world)}
            docs, n = scn["docs"], scn["n"]
            views, coords = scn["views"], scn["coords"]
            times = scn.get("times")
            prefer_filtered = bool(scn.get("filtered"))

            pm, _ = self._prototype_match_data()
            labels = pm["out"]["labels"] if pm else None
            proto_dims = {p["name"]: p for p in pm["protos"]} if pm else {}

            KP6 = ["tail", "nose", "left_wing", "right_wing", "tail_top", "center"]
            # Keep every frame up to the cap; only stride larger scenarios.
            stride = self._replay_stride(n)
            frames = []
            for i in range(0, n, stride):
                wv = world_by_id.get(views[i].get("id", i))
                if wv is None:
                    continue
                gt = {k: np.asarray(wv[k], dtype=float)
                      for k in KP6 if wv.get(k) is not None}
                if not all(k in gt for k in
                           ("tail", "nose", "left_wing", "right_wing")):
                    continue
                # Camera world pose: fit GT (viewer frame = dataset Y-flipped) to
                # the same points' world coordinates.
                cc = coords[i]
                src, dst = [], []
                for k in KP6:
                    if cc.get(k) is not None and wv.get(k) is not None:
                        src.append([cc[k][0], -cc[k][1], cc[k][2]])
                        dst.append(wv[k])
                R, t = s2r.rigid_fit(np.array(src), np.array(dst))

                sol_cam = self._frame_solution_points(docs[i], prefer_filtered)
                solution = (None if sol_cam is None else
                            {k: R @ sol_cam[k] + t for k in s2r.SOL_KP})
                # Matched prototype: draw its mesh when the model has one, else a
                # skeleton. Both are posed onto the solution; UNKNOWN frames draw
                # neither (so the overlay vanishes there).
                prototype, mesh = None, None
                if labels is not None and i < len(labels) and sol_cam is not None:
                    lab = labels[i]
                    if lab and lab != "UNKNOWN":
                        minfo = self._prototype_mesh_info(lab)
                        if minfo is not None:
                            mesh = {"name": lab, "mesh_path": minfo["mesh_path"],
                                    "local": minfo["local"]}
                        elif lab in proto_dims:
                            pd = proto_dims[lab]
                            pcam = s2r._prototype_points(sol_cam, pd["L1"],
                                                         pd["L2"], pd["alpha"])
                            prototype = {k: R @ pcam[k] + t for k in s2r.SOL_KP}

                t_s = float(times[i]) if (times and times[i] is not None) else i
                frames.append({"t": t_s, "cam_pos": t, "cam_R": R, "gt": gt,
                               "solution": solution, "prototype": prototype,
                               "mesh": mesh})

            outdir = outdir or os.path.join(_ROOT, "outputs", "scene4replay")
            n_prim, _n_rows, n_fr = s2r.build_world_replay(frames, outdir)
            self._status.set_text(
                f"saved replay: {os.path.relpath(outdir, _ROOT)} "
                f"({n_fr} frames, {n_prim} primitives)")
        except Exception as exc:  # pragma: no cover - surfaced in the GUI
            self._status.set_text(f"save replay failed: {exc}")
        self.fig.canvas.draw_idle()

    def _computed_ypr_dataset(self, doc):
        """Computed yaw/pitch/roll (deg) in the dataset Y-up frame, or None.

        The stored Computed keypoints are in the viewer's Y-down frame; flip Y
        back and reuse the solver's pose metric so the angles match the dataset
        convention.
        """
        c3 = doc["Coordinates_3D"]
        pts = {}
        for k in aio.KEYPOINTS_3D:
            e = c3[k].get("Computed")
            if e is None:
                return None
            pts[k] = aio.vec3([e["X"], -e["Y"], e["Z"]])
        tmp = {"Coordinates_3D": {k: {"Computed": pts[k]} for k in pts}}
        st = algo.aircraft_stats(tmp, "Computed")
        return None if st is None or "ypr" not in st else \
            [float(a) for a in st["ypr"]]

    def _build_scenario_output(self):
        """Assemble the combined inputs+noisy+computed document (dataset frame)."""
        scn = self._scenario
        docs = scn["docs"]

        filtered = bool(scn.get("filtered"))
        noisy_camera_view, noisy_metadata = [], []
        computed_coord, computed_ypr, computed_camera_view = [], [], []
        filtered_coord, filtered_ypr, filtered_camera_view = [], [], []
        for i, d in enumerate(docs):
            c2, c3 = d["Coordinates_2D"], d["Coordinates_3D"]
            fx, fy, cx, cy = aio.camera_intrinsics(d["Camera_parameters"])
            ncv, cc, ccv = {"id": i}, {"id": i}, {"id": i}
            for src, (k3, k2) in SCENARIO_KP.items():
                e2 = c2[k2].get("Noisy_GT")
                ncv[src] = None if e2 is None else [e2["u"], e2["v"]]
            et = (d.get("Tail_top_2D") or {}).get("Noisy_GT")
            if et is not None:
                ncv["tail_top"] = [et["u"], et["v"]]
            for src, (k3, k2) in SCENARIO_KP.items():
                e3 = c3[k3].get("Computed")
                # Computed 3D back in the dataset Y-up frame.
                cc[src] = None if e3 is None else [e3["X"], -e3["Y"], e3["Z"]]
                # Reproject the computed 3D to pixels (dataset pixel convention).
                if e3 is None:
                    ccv[src] = None
                else:
                    px = aio.project_pixel(
                        np.array([e3["X"], e3["Y"], e3["Z"]]), fx, fy, cx, cy)
                    ccv[src] = [float(px[0]), float(px[1])]
            noisy_camera_view.append(ncv)
            computed_coord.append(cc)
            computed_camera_view.append(ccv)

            ev = d["Velocity_vector_3D"].get("Noisy_GT")
            rr = d["Range_meters"].get("Noisy_GT")
            noisy_metadata.append({
                "id": i,
                "velocity": None if ev is None else
                [ev["V_x"], -ev["V_y"], ev["V_z"]],   # back to dataset frame
                "range": None if rr is None else float(rr)})

            ypr = self._computed_ypr_dataset(d)
            computed_ypr.append({
                "id": i,
                "yaw": None if ypr is None else ypr[0],
                "pitch": None if ypr is None else ypr[1],
                "roll": None if ypr is None else ypr[2]})

            if filtered:
                fb = d.get("Filtered")
                fc, fcv = {"id": i}, {"id": i}
                for src, (k3, k2) in SCENARIO_KP.items():
                    P = None if fb is None else fb["coords_3d"].get(k3)
                    # Filtered 3D back in the dataset Y-up frame.
                    fc[src] = None if P is None else [P[0], -P[1], P[2]]
                    px = None if fb is None else fb["coords_2d"].get(k2)
                    fcv[src] = None if px is None else [float(px[0]),
                                                        float(px[1])]
                fc["source"] = None if fb is None else fb["source"]
                filtered_coord.append(fc)
                filtered_camera_view.append(fcv)
                fypr = self._filtered_ypr_dataset(fb)
                filtered_ypr.append({
                    "id": i,
                    "source": None if fb is None else fb["source"],
                    "yaw": None if fypr is None else fypr[0],
                    "pitch": None if fypr is None else fypr[1],
                    "roll": None if fypr is None else fypr[2]})

        out = {
            "camera": scn["camera"],
            "camera_view": scn["views"],
            "coords_wrt_camera": scn["coords"],
            "metadata": scn["meta"],
            # Everything below the inputs is what a re-run needs: the source,
            # code version, every parameter set and the frame times used.
            "scenario_source": {
                "folder": (None if not scn.get("folder") else
                           os.path.relpath(scn["folder"], _ROOT)),
                "prefix": scn.get("prefix")},
            "software": _code_version(),
            "algorithm_params": dict(self.algo_params),
            "weight_params": dict(self.weight_params),
            "filter_params": dict(self.filter_params),
            "frame_times_s": [float(t) for t in
                              tf.frame_times(docs, self.filter_params)],
            "noise_params": {
                "seed": self._noise_seed,
                "sigma_2D_px": self.noise_sigma["2D"],
                "sigma_velocity_deg": self.noise_sigma["Velocity"],
                "sigma_range_m": self.noise_sigma["Range"],
                "outlier_prob": self.outlier_prob},
            "noisy_camera_view": noisy_camera_view,
            "noisy_metadata": noisy_metadata,
            "computed_coord_wrt_camera": computed_coord,
            "computed_ypr_deg_wrt_camera": computed_ypr,
            "computed_camera_view": computed_camera_view,
            "computed_rejection": [
                None if not d.get("Rejection") else
                _jsonable({"id": i, **d["Rejection"]})
                for i, d in enumerate(docs)],
        }
        # Per-frame confidence weights that actually fed the solver (only the
        # "joint constrained" weighted mode writes them; omitted when disabled,
        # i.e. all weights 1). weight_params above says how they were derived.
        weights = [d.get("Weights") for d in docs]
        if any(weights):
            out["computed_weights"] = [
                None if not w else _jsonable({"id": i, **w})
                for i, w in enumerate(weights)]
        if filtered:
            out["filtered_coord_wrt_camera"] = filtered_coord
            out["filtered_ypr_deg_wrt_camera"] = filtered_ypr
            out["filtered_camera_view"] = filtered_camera_view
        # FixFlip (when run): the computed_* entries above already hold the
        # switched frames' chosen-branch solutions; the solver's own solutions
        # of those frames are kept in solved_coord_wrt_camera.
        ffb = [d.get("Flip_fix") for d in docs if d.get("Flip_fix")]
        if ffb:
            run = scn.get("flip_fix_run") or {}
            frames, solved = [], []
            for i, d in enumerate(docs):
                b = d.get("Flip_fix")
                frames.append(None if not b else _jsonable({
                    "id": i, **{k: v for k, v in b.items()
                                if k != "solved_P"}}))
                if b and b.get("switched"):
                    sp = b["solved_P"]
                    solved.append({"id": i, **{
                        src: [float(sp[j][0]), -float(sp[j][1]),
                              float(sp[j][2])]                  # dataset frame
                        for j, src in enumerate(SCENARIO_KP)}})
            out["flip_fix"] = {
                "switched_ids": [i for i, d in enumerate(docs)
                                 if (d.get("Flip_fix") or {}).get("switched")],
                "unrejected_ids": [i for i, d in enumerate(docs)
                                   if (d.get("Flip_fix") or {}).get("unrejected")],
                "params": dict(run.get("params") or ff.FLIP_PARAMS),
                "frames": frames,
                "solved_coord_wrt_camera": solved}
        # Rigid Refit (when run): computed_* above hold the refit poses; each
        # frame's pose before the refit is in pre_refit_coord_wrt_camera.
        rrb = [d.get("Rigid_refit") for d in docs if d.get("Rigid_refit")]
        if rrb:
            run = scn.get("rigid_refit_run") or {}
            frames, prev = [], []
            for i, d in enumerate(docs):
                b = d.get("Rigid_refit")
                frames.append(None if not b else _jsonable({
                    "id": i, **{k: v for k, v in b.items()
                                if k != "prev_P"}}))
                if b:
                    pp = b["prev_P"]
                    prev.append({"id": i, **{
                        src: [float(pp[j][0]), -float(pp[j][1]),
                              float(pp[j][2])]                  # dataset frame
                        for j, src in enumerate(SCENARIO_KP)}})
            out["rigid_refit"] = {
                "refit_ids": [i for i, d in enumerate(docs)
                              if d.get("Rigid_refit")],
                "unrejected_ids": [
                    i for i, d in enumerate(docs)
                    if (d.get("Rigid_refit") or {}).get("unrejected")],
                "fin_switched_ids": [
                    i for i, d in enumerate(docs)
                    if (d.get("Rigid_refit") or {}).get("branch",
                                                        "refit") != "refit"],
                "final_geometry": _jsonable(rrb[-1].get("geometry")),
                "params": dict(run.get("params") or rr.REFIT_PARAMS),
                "frames": frames,
                "pre_refit_coord_wrt_camera": prev}
        # Prototype matching (when prototypes are loaded+enabled and the scenario
        # is solved): record which aircraft class each frame matched. Reuses the
        # same helper the Prototype Matching view and Scenario: Report consume, so
        # the saved tally matches what the report prints. Omitted (helper returns
        # None) when prototypes are off or the scenario is not fully solved.
        pm, _ = self._prototype_match_data()
        if pm is not None:
            labels = pm["out"]["labels"]
            n = len(labels)
            order = [p["name"] for p in pm["protos"]]
            if "UNKNOWN" in labels:
                order.append("UNKNOWN")
            summary = [{"name": name,
                        "count": labels.count(name),
                        "fraction": labels.count(name) / n}
                       for name in order]
            if labels.count(None):
                summary.append({"name": "(no match)",
                                "count": labels.count(None),
                                "fraction": labels.count(None) / n})
            out["prototype_match"] = {
                "source": "Filtered" if pm["show_f"] else "Computed",
                "params": _jsonable(pm["params"]),
                "prototypes": _jsonable(pm["protos"]),
                "labels": [{"id": i, "label": lab}
                           for i, lab in enumerate(labels)],
                "scores": _jsonable({name: list(arr) for name, arr
                                     in pm["out"]["scores"].items()}),
                "unknown_line": (None if pm["out"]["unknown"] is None
                                 else _jsonable(list(pm["out"]["unknown"]))),
                "summary": summary}
        return out

    def _filtered_ypr_dataset(self, block):
        """Filtered yaw/pitch/roll (deg) in the dataset Y-up frame, or None.

        The Filtered keypoints are in the viewer's Y-down frame; flip Y back and
        reuse the solver pose metric so the angles match the dataset convention
        (mirrors ``_computed_ypr_dataset``).
        """
        if block is None:
            return None
        pts = {}
        for k in aio.KEYPOINTS_3D:
            P = block["coords_3d"].get(k)
            if P is None:
                return None
            pts[k] = aio.vec3([P[0], -P[1], P[2]])
        tmp = {"Coordinates_3D": {k: {"Computed": pts[k]} for k in pts}}
        st = algo.aircraft_stats(tmp, "Computed")
        return None if st is None or "ypr" not in st else \
            [float(a) for a in st["ypr"]]

    @staticmethod
    def _ask_save_path(initialdir, initialfile):
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            path = filedialog.asksaveasfilename(
                title="Save scenario reconstruction JSON",
                initialdir=initialdir, initialfile=initialfile,
                defaultextension=".json",
                filetypes=[("JSON", "*.json"), ("All files", "*.*")])
            root.destroy()
            return path
        except Exception:
            return None

    def _update_frame_status(self):
        if self._scenario is None:
            self._frame_status.set_text("frame –/–")
        else:
            self._frame_status.set_text(
                f"frame {self._frame_idx + 1} / {self._scenario['n']}")

    def _solve(self):
        """Run the solver with the current algorithm parameters.

        This is the GUI's algorithm interface: ``main.solve_document(doc,
        params=...)`` reads the parameter-selected variant's 2D keypoints,
        velocity and range and fills the single Computed solution in place
        (plus the Algorithm_parameters and Results blocks).
        """
        try:
            algo.solve_document(self.doc, params=self.algo_params,
                                weights=self.weight_params)
            self._last_solve_source = \
                "Noisy_GT" if self.algo_params["input_noisy"] else "GT"
            self._sync_visibility()
            self._auto_show_variant("Computed")     # show the fresh solution
            rej = self.doc.get("Rejection")
            mark = ""
            if rej and rej.get("reject"):
                mark = "  [REJECT: " + ",".join(
                    rej.get("hard_reasons") or rej.get("reasons") or []) + "]"
            self._status.set_text(self._status_text()
                                  + f"  [solved: {self._params_text()}]" + mark)
        except Exception as exc:  # pragma: no cover - surfaced in the GUI
            self._status.set_text(f"solve failed: {exc}")
        self._grid.draw()
        self.render()
        self.fig.canvas.draw_idle()

    def _params_text(self):
        src = "Noisy" if self.algo_params["input_noisy"] else "GT"
        txt = f"input {src}, head/tail {self.algo_params['head_tail_solution']}"
        if self.algo_params.get("velocity_source") == "corrected_by_2D_vel_vec":
            txt += ", V=2D-corrected"
        return txt

    def _on_set_params(self, _event):
        """Set Algo Params button: pop the form, keep the result in the doc."""
        params = self._ask_algo_params()
        if params is None:          # cancelled (or Tk unavailable)
            return
        self.algo_params = algo.algo_params(override=params)
        # New params make any stored all-frames solution stale.
        self._set_save_all_enabled(False)
        # Persist with the document so Save JSON exports the parameters even
        # before a solve (a solve rewrites the block anyway).
        self.doc["Algorithm_parameters"] = dict(self.algo_params)
        # Remember this choice for the next run.
        self._save_prefs()
        self._status.set_text(self._status_text()
                              + f"  [params: {self._params_text()}]")
        self.fig.canvas.draw_idle()

    def _on_set_weights(self, _event):
        """Set Weights button: pop the weight form, keep the result."""
        params = self._ask_weight_params()
        if params is None:          # cancelled (or Tk unavailable)
            return
        self.weight_params = algo.weight_params(override=params)
        self._set_save_all_enabled(False)   # stale any stored all-frames solution
        self.doc["Weight_parameters"] = dict(self.weight_params)
        self._save_prefs()
        self._status.set_text(self._status_text()
                              + f"  [weights: {self._weights_text()}]")
        self.render()
        self.fig.canvas.draw_idle()

    def _on_show_weights(self, _label):
        """ShowWeights checkbox: overlay per-keypoint weights in the 2D views."""
        self.show_weights = not self.show_weights
        self.render()

    def _filter_params_text(self):
        f = self.filter_params
        base = ("kalman" if f["method"] == "kalman"
                else f"poly deg{f['poly_degree']} win{f['window_size']}")
        return (f"{base}, channels [{f['channels']}], "
                f"geom {f['geometry_mode']}")

    def _on_set_filter_params(self, _event):
        """Set Filter Params button: pop the form, keep the result."""
        params = self._ask_filter_params()
        if params is None:          # cancelled (or Tk unavailable)
            return
        self.filter_params = tf.filter_params(override=params)
        self._save_prefs()          # remember for the next run
        self._status.set_text(self._status_text()
                              + f"  [filter: {self._filter_params_text()}]")
        self.fig.canvas.draw_idle()

    def _on_fix_flip(self, _event):
        """Fix Flip button: resolve the wing up/down flip, frame by frame.

        An independent step (``flip_fix.fix_flips``), run after Solve by Frame
        and before Rigid Refit / Filter All, over EVERY solved frame, accepted or
        rejected (a rejected frame becomes accepted only when the flip caused
        its rejection -- see ``flip_fix.unreject_check``; otherwise Filter All
        still ignores it).
        Each frame is decided from that frame ALONE (no other frame, past or
        future): for a nose solved against the velocity, by the velocity (the
        head/tail turn); otherwise by which way its hypothetical fin points --
        the branch (solved or roll mirror) whose fin (the aircraft up-vector
        from the four keypoints) points toward camera-up becomes the Computed
        solution; otherwise the frame is undecided and keeps its solve.
        Re-running it is idempotent. It invalidates any earlier filtering.
        Returns a short summary for Solve Full (None when it did not run).
        """
        if self._scenario is None:
            self._show_info("Fix Flip", "Load a scenario and solve it first.")
            return None
        docs = self._scenario["docs"]
        if not any(d.get("Coordinates_3D", {}).get("P1_tail", {}).get("Computed")
                   for d in docs):
            self._show_info("Fix Flip", "Solve the scenario first (Solve Full "
                            "or Solve by Frame).")
            return None
        if self._playing:
            self._stop_play()
        # Fix Flip undoes an earlier Rigid Refit (it decides from the solver's
        # own solutions): tell the user to run it again.
        had_refit = any(d.get("Rigid_refit") for d in docs)
        step = max(1, len(docs) // 40)  # repaint ~40 times

        def _progress(k, n):
            if k % step == 0 or k == n:
                self._status.set_text(f"Fixing flips… {k}/{n}")
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()

        try:
            params = dict(ff.FLIP_PARAMS)
            res = ff.fix_flips(docs, params=params, progress=_progress)
        except Exception as exc:  # pragma: no cover - surfaced in the GUI
            self._status.set_text(f"fix flip failed: {exc}")
            self.fig.canvas.draw_idle()
            return None
        # Recorded for Save All (reproducibility of this run).
        self._scenario["flip_fix_run"] = {
            "params": dict(res.get("params") or params)}
        self._scenario.pop("rigid_refit_run", None)
        # The filtered trajectory was built from the old solutions.
        for d in docs:
            d["Filtered"] = None
        self._scenario["filtered"] = False
        self._sync_visibility()
        n_rej = res.get("n_switched_rejected", 0)
        n_all = res["n_chain"] + res.get("n_rejected", 0)
        n_unrej = res.get("n_unrejected", 0)
        msg = (f"  [flip fix (per frame): "
               f"{res['n_switched'] - n_rej}/{res['n_chain']} "
               f"accepted + {n_rej}/{res.get('n_rejected', 0)} rejected "
               f"frames switched"
               + (f" ({n_unrej} of them now accepted)" if n_unrej else "")
               + f"; {res.get('n_fin', 0)}/{n_all} decided by the fin, "
               f"{res.get('n_velocity', 0)} by the velocity, "
               f"{res.get('n_undecided', 0)} undecided")
        conflict = res.get("fin_conflict_idx") or []
        if conflict:
            msg += (f"; {len(conflict)} still have the fin down (frames "
                    + ", ".join(str(i + 1) for i in conflict[:5])
                    + (", …" if len(conflict) > 5 else "") + ")")
        if had_refit:
            msg += "; rigid refit undone -- run Rigid Refit again"
        self._status.set_text(self._status_text() + msg + "]")
        self._grid.draw()
        self.render()
        self.fig.canvas.draw_idle()
        return f"flip fix: {res['n_switched']}/{n_all} switched"

    def _on_rigid_refit(self, _event):
        """Rigid Refit button: re-fit every frame's pose with a fixed size.

        An independent step (``rigid_refit.refit_scenario``), run after Fix
        Flip and before Filter All, over EVERY solved frame, accepted or
        rejected. The aircraft is rigid, so L1 / L2 / alpha are held at a
        CAUSAL estimate (each the median of the accepted frames' usable values
        over the last ``refit_history_frames`` frames -- Set Filter Params; 0
        = all frames so far -- held when that window has none) and only the
        pose is re-fitted, seeded from each frame's current solution. This repairs the knife-edge frames where
        the free solve traded the span for the roll (a short wing, a wrong
        roll) -- the trajectory filter would otherwise smooth that wrong roll
        into its neighbours. A rejected frame becomes accepted when the refit
        cures its rejection (``flip_fix.unreject_check``).
        Re-running it is idempotent; Fix Flip undoes it. It invalidates any
        earlier filtering. Returns a short summary for Solve Full (None when it
        did not run).
        """
        if self._scenario is None:
            self._show_info("Rigid Refit",
                            "Load a scenario and solve it first.")
            return None
        docs = self._scenario["docs"]
        if not any(d.get("Coordinates_3D", {}).get("P1_tail", {}).get("Computed")
                   for d in docs):
            self._show_info("Rigid Refit", "Solve the scenario first (Solve "
                            "Full or Solve by Frame).")
            return None
        if self._playing:
            self._stop_play()
        step = max(1, len(docs) // 40)  # repaint ~40 times

        def _progress(k, n):
            if k % step == 0 or k == n:
                self._status.set_text(f"Rigid refit… {k}/{n}")
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()

        try:
            params = dict(rr.REFIT_PARAMS)
            params["history_frames"] = int(
                self.filter_params.get("refit_history_frames", 0))
            res = rr.refit_scenario(docs, params=params, progress=_progress)
        except Exception as exc:  # pragma: no cover - surfaced in the GUI
            self._status.set_text(f"rigid refit failed: {exc}")
            self.fig.canvas.draw_idle()
            return None
        # Recorded for Save All (reproducibility of this run).
        self._scenario["rigid_refit_run"] = {
            "params": dict(res.get("params") or params),
            "final_geometry": res.get("geometry")}
        # The filtered trajectory was built from the old solutions.
        for d in docs:
            d["Filtered"] = None
        self._scenario["filtered"] = False
        self._sync_visibility()
        g = res["geometry"]
        h = res["params"]["history_frames"]
        hist = f"history {h} frames" if h else "history all frames"
        if g is None:
            msg = (f"  [rigid refit ({hist}): no accepted frame to take "
                   f"the size from]")
        else:
            msg = (f"  [rigid refit ({hist}): {res['n_refit']} frames"
                   f" ({res['n_rejected']} rejected"
                   + (f", {res['n_unrejected']} of them now accepted"
                      if res["n_unrejected"] else "")
                   + f"); {res['n_changed_10deg']} rotated >10 deg"
                   + (f"; {res['n_fin_switched']} turned to the fin's branch"
                      if res.get("n_fin_switched") else "")
                   + (f"; {res['n_failed']} fits failed"
                      if res["n_failed"] else "")
                   + (f"; {res['n_no_geometry']} before any size, unchanged"
                      if res["n_no_geometry"] else "")
                   + f"; final geometry L1 {g['L1']:.2f} m, "
                   f"L2 {g['L2']:.2f} m, alpha {g['alpha']:.2f}]")
        self._status.set_text(self._status_text() + msg)
        self._grid.draw()
        self.render()
        self.fig.canvas.draw_idle()
        if g is None:
            return "rigid refit: no size"
        return f"rigid refit: {res['n_refit']} frames"

    def _on_filter_all(self, _event):
        """Filter All button: temporally filter the solved scenario poses.

        Requires a loaded scenario in which every frame has been solved (so each
        carries a Computed solution or a Rejection). Writes a Filtered block per
        frame (filling rejected frames by prediction) without touching the raw
        Computed solve; navigation/Play then overlay the filtered trajectory.
        Returns a short summary for Solve Full (None when it did not run).
        """
        if self._scenario is None:
            self._show_info("Filter All", "Load a scenario and solve it first.")
            return None
        docs = self._scenario["docs"]
        if not any(d.get("Coordinates_3D", {}).get("P1_tail", {}).get("Computed")
                   for d in docs):
            self._show_info("Filter All", "Solve the scenario first (Solve "
                            "Full or Solve by Frame).")
            return None
        if self._playing:
            self._stop_play()
        # Stabilizer filter: when enabled, filter in a gimbal-stabilized world
        # frame (needs per-frame Gimbal_pose); otherwise filter in the camera
        # frame exactly as before.
        want_stab = bool(self.algo_params.get("use_stabilizer_filter"))
        stab = tf.stabilize_rotations_from_docs(docs) if want_stab else None
        # The toggle silently no-ops without a gimbal pose; warn instead of
        # leaving the user to wonder why stabilization had no effect.
        stab_warn = ""
        if want_stab and stab is None:
            stab_warn = "  [stabilizer ON but no Gimbal_pose in scenario — filtered in camera frame]"
        try:
            res = tf.filter_scenario(docs, self.filter_params,
                                     stabilize_rotations=stab)
        except Exception as exc:  # pragma: no cover - surfaced in the GUI
            self._status.set_text(f"filter failed: {exc}")
            self.fig.canvas.draw_idle()
            return None
        self._scenario["filtered"] = True
        # Show the FiltCmp row at once (the user can uncheck it in the grid).
        self._auto_show_variant(FILT)
        n = len(res)
        filled = sum(1 for b in res if b and b["source"] == "predicted")
        got = sum(1 for b in res if b is not None)
        self._status.set_text(
            self._status_text()
            + f"  [filtered: {got}/{n}, {filled} predicted; "
            + f"{self._filter_params_text()}]" + stab_warn)
        self._grid.draw()
        self.render()
        self.fig.canvas.draw_idle()
        return f"filtered {got}/{n}, {filled} predicted" + stab_warn

    def _weight_source(self):
        """Variant the weights derive from (matches the solve input)."""
        return "Noisy_GT" if self.algo_params.get("input_noisy", True) else "GT"

    def _weights_text(self):
        w = self.weight_params
        if w["disable_weights"]:
            return "disabled (all = 1)"
        return (f"{w['error2weight_relation']}, "
                f"[{w['min_weight']:g}, {w['max_weight']:g}], "
                f"p_rand={w['probability_random_weight']:g}")

    def _draw_weights_2d(self, ax):
        """Overlay each keypoint's confidence weight on a 2D pixel view."""
        if not self.show_weights:
            return
        wdict = algo.compute_weights(self.doc, self.weight_params,
                                     self._weight_source())
        if wdict is None:
            ax.text(0.99, 0.985, "weights: disabled", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8, color="#888888")
            return
        for el in KEYPOINTS:
            p = self.point2d(el, self._weight_source())
            if p is None:
                p = self.point2d(el, "GT")
            if p is None:
                continue
            ax.annotate(f"w={wdict[ELEMENT_2D[el]]:.2f}", xy=(p[0], p[1]),
                        xytext=(6, 6), textcoords="offset points", fontsize=8,
                        fontweight="bold", color=POINT_COLORS[el], zorder=6)

    def _ask_weight_params(self):
        """Modal weight-parameters form; returns a params dict or None.

        Fields: a Use/Disable radio (Disable sets every weight to 1), minWeight,
        maxWeight, probability_random_weight, and the error2weight_relation combo
        (linear / pow2 / sqrt). Opens pre-filled with the current weight params.
        """
        try:
            import tkinter as tk
            from tkinter import ttk
            from tkinter import messagebox
        except Exception:
            return None

        parent = getattr(tk, "_default_root", None)
        try:
            win = tk.Toplevel(parent) if parent is not None else tk.Tk()
        except Exception:
            return None

        cur = self.weight_params
        win.title("Weight parameters")
        win.resizable(False, False)
        frm = ttk.Frame(win, padding=12)
        frm.grid()

        disable = tk.BooleanVar(win, bool(cur["disable_weights"]))
        ttk.Label(frm, text="Weights:").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(frm, text="Use weights", variable=disable,
                        value=False).grid(row=0, column=1, sticky="w")
        ttk.Radiobutton(frm, text="Disable (all = 1)", variable=disable,
                        value=True).grid(row=1, column=1, sticky="w")

        entries = {}
        fields = [("min_weight", "minWeight"),
                  ("max_weight", "maxWeight"),
                  ("probability_random_weight", "probability_random_weight")]
        for i, (key, label) in enumerate(fields):
            r = 2 + i
            ttk.Label(frm, text=label).grid(row=r, column=0, sticky="w",
                                            pady=(6, 0))
            var = tk.StringVar(win, f"{cur[key]:g}")
            ttk.Entry(frm, textvariable=var, width=10) \
                .grid(row=r, column=1, sticky="w", padx=(8, 0), pady=(6, 0))
            entries[key] = var

        rrel = 2 + len(fields)
        ttk.Label(frm, text="error2weight_relation") \
            .grid(row=rrel, column=0, sticky="w", pady=(6, 0))
        rel = ttk.Combobox(frm, state="readonly",
                           values=algo.WEIGHT_RELATION_OPTIONS, width=10)
        rel.grid(row=rrel, column=1, sticky="w", padx=(8, 0), pady=(6, 0))
        rel.set(cur["error2weight_relation"])

        result = {}

        def _ok():
            params = {"disable_weights": bool(disable.get()),
                      "error2weight_relation": rel.get()}
            for key, var in entries.items():
                params[key] = var.get().strip()
            try:
                algo.weight_params(override=params)      # validate before close
            except ValueError as exc:
                messagebox.showerror("Invalid parameter", str(exc), parent=win)
                return
            result["params"] = params
            win.destroy()

        def _reset():
            # Restore every widget to the built-in DEFAULT_WEIGHT_PARAMS.
            d = algo.DEFAULT_WEIGHT_PARAMS
            disable.set(bool(d["disable_weights"]))
            rel.set(d["error2weight_relation"])
            for key, var in entries.items():
                var.set(f"{d[key]:g}")

        bar = ttk.Frame(frm)
        bar.grid(row=rrel + 1, column=0, columnspan=2, sticky="we", pady=(12, 0))
        ttk.Button(bar, text="OK", command=_ok).pack(side="left")
        ttk.Button(bar, text="Cancel", command=win.destroy) \
            .pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Defaults", command=_reset).pack(side="right")

        try:
            if parent is not None:
                win.transient(parent)
            win.grab_set()
            if parent is not None:
                win.wait_window()
            else:
                win.mainloop()
        except Exception:
            try:
                win.destroy()
            except Exception:
                pass
            return None
        return result.get("params")

    def _ask_filter_params(self):
        """Modal trajectory-filter form; returns a params dict or None.

        Lists every ``trajectory_filter`` parameter: the choice combos
        (method, geometry_mode, orientation_model, position_noise_model,
        unusable_policy), the channels to filter, dt, the Kalman noise terms,
        the polynomial window/degree, the geometry noise terms, the Rigid
        Refit history window and the behaviour toggles (incl. use_timestamps).
        Opens pre-filled with the current filter params and validates on OK.
        """
        try:
            import tkinter as tk
            from tkinter import ttk
            from tkinter import messagebox
        except Exception:
            return None

        parent = getattr(tk, "_default_root", None)
        try:
            win = tk.Toplevel(parent) if parent is not None else tk.Tk()
        except Exception:
            return None

        cur = self.filter_params
        win.title("Filter parameters")
        win.resizable(False, False)
        frm = ttk.Frame(win, padding=12)
        frm.grid()

        row = 0
        combos = {}
        for key, options in tf._CHOICE_PARAMS:
            ttk.Label(frm, text=key).grid(row=row, column=0, sticky="w",
                                          pady=(6 if row else 0, 0))
            box = ttk.Combobox(frm, state="readonly", values=options, width=12)
            box.grid(row=row, column=1, sticky="w", padx=(8, 0),
                     pady=(6 if row else 0, 0))
            box.set(cur[key])
            combos[key] = box
            row += 1

        ttk.Label(frm, text="channels (comma)").grid(row=row, column=0,
                                                     sticky="w", pady=(6, 0))
        chan_var = tk.StringVar(win, cur["channels"])
        ttk.Entry(frm, textvariable=chan_var, width=22) \
            .grid(row=row, column=1, sticky="w", padx=(8, 0), pady=(6, 0))
        row += 1

        entries = {}
        fields = [
            ("dt_seconds", "dt_seconds"),
            ("process_noise_pos", "process_noise_pos (kalman)"),
            ("process_noise_ang", "process_noise_ang (kalman)"),
            ("meas_noise_pos_m", "meas_noise_pos_m (kalman)"),
            ("meas_noise_lateral_px", "meas_noise_lateral_px (los)"),
            ("meas_noise_ang_deg", "meas_noise_ang_deg (kalman)"),
            ("init_cov", "init_cov (kalman)"),
            ("unusable_noise_scale", "unusable_noise_scale (downweight)"),
            ("window_size", "window_size (poly)"),
            ("poly_degree", "poly_degree (poly)"),
            ("process_noise_geom", "process_noise_geom (geom filter)"),
            ("meas_noise_geom", "meas_noise_geom (geom filter)"),
            ("refit_history_frames", "refit_history_frames (rigid refit; 0 = all)"),
        ]
        for key, label in fields:
            ttk.Label(frm, text=label).grid(row=row, column=0, sticky="w",
                                            pady=(6, 0))
            var = tk.StringVar(win, f"{cur[key]:g}")
            ttk.Entry(frm, textvariable=var, width=12) \
                .grid(row=row, column=1, sticky="w", padx=(8, 0), pady=(6, 0))
            entries[key] = var
            row += 1

        bools = {}
        for key, label in [("use_timestamps", "use_timestamps"),
                           ("fill_rejected", "fill_rejected"),
                           ("angle_unwrap", "angle_unwrap"),
                           ("reproject_update_results",
                            "reproject_update_results")]:
            var = tk.BooleanVar(win, bool(cur[key]))
            ttk.Checkbutton(frm, text=label, variable=var) \
                .grid(row=row, column=0, columnspan=2, sticky="w", pady=(6, 0))
            bools[key] = var
            row += 1

        result = {}

        def _ok():
            params = {key: box.get() for key, box in combos.items()}
            params["channels"] = chan_var.get().strip()
            for key, var in entries.items():
                params[key] = var.get().strip()
            for key, var in bools.items():
                params[key] = bool(var.get())
            try:
                tf.filter_params(override=params)        # validate before close
            except ValueError as exc:
                messagebox.showerror("Invalid parameter", str(exc), parent=win)
                return
            result["params"] = params
            win.destroy()

        def _reset():
            # Restore every widget to the built-in DEFAULT_FILTER_PARAMS.
            d = tf.DEFAULT_FILTER_PARAMS
            for key, box in combos.items():
                box.set(d[key])
            chan_var.set(d["channels"])
            for key, var in entries.items():
                var.set(f"{d[key]:g}")
            for key, var in bools.items():
                var.set(bool(d[key]))

        bar = ttk.Frame(frm)
        bar.grid(row=row, column=0, columnspan=2, sticky="we", pady=(12, 0))
        ttk.Button(bar, text="OK", command=_ok).pack(side="left")
        ttk.Button(bar, text="Cancel", command=win.destroy) \
            .pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Defaults", command=_reset).pack(side="right")

        try:
            if parent is not None:
                win.transient(parent)
            win.grab_set()
            if parent is not None:
                win.wait_window()
            else:
                win.mainloop()
        except Exception:
            try:
                win.destroy()
            except Exception:
                pass
            return None
        return result.get("params")

    # --------------------------------------------------- rejection verdict #
    def _update_reject_banner(self):
        """Set the figure-level reject/accept banner from doc['Rejection']."""
        if not hasattr(self, "_reject_banner"):
            return
        rej = self.doc.get("Rejection")
        ffb = self.doc.get("Flip_fix") or {}
        rrb = self.doc.get("Rigid_refit") or {}
        switched = bool(ffb.get("switched"))
        flip = "  —  FLIP FIXED" if switched else ""
        if ffb.get("unrejected") and rej:
            flip += (" (was rejected: "
                     + ", ".join(rej.get("flip_fix_cleared") or []) + ")")
        if rrb:
            flip += "  —  RIGID REFIT"
            if rrb.get("unrejected") and rej:
                flip += (" (was rejected: "
                         + ", ".join(rej.get("rigid_refit_cleared") or [])
                         + ")")
        if not rej:                                   # None / absent / cleared
            self._reject_banner.set_color("#1f4e9c")
            self._reject_banner.set_text(flip.lstrip("  —"))
            return
        if rej.get("reject"):
            reasons = rej.get("hard_reasons") or rej.get("reasons") or []
            self._reject_banner.set_color("#b00020")
            self._reject_banner.set_text("FRAME REJECTED  —  " +
                                         ", ".join(reasons) + flip)
        elif rej.get("soft_reasons"):
            self._reject_banner.set_color("#b8860b")
            self._reject_banner.set_text("accepted (joint constrained)  —  soft: "
                                         + ", ".join(rej["soft_reasons"])
                                         + flip)
        else:
            self._reject_banner.set_color("#1a7f37")
            self._reject_banner.set_text("accepted (joint constrained)" + flip)

    def _rejection_lines(self, rej):
        """Monospace verdict/reasons/usable block for the results-view tables."""
        verdict = "REJECT" if rej.get("reject") else "accept"
        lines = ["", f"Verdict      {verdict}"]
        reasons = rej.get("reasons") or []
        if reasons:
            lines.append("Reasons      " + ", ".join(reasons))
        cleared = rej.get("flip_fix_cleared")
        if cleared:
            lines.append("Cleared      " + ", ".join(cleared) + " (flip fix)")
        cleared = rej.get("rigid_refit_cleared")
        if cleared:
            lines.append("Cleared      " + ", ".join(cleared)
                         + " (rigid refit)")
        oidx = rej.get("outlier_idx")
        if oidx is not None:
            name = aio.KEYPOINTS_2D[oidx] if 0 <= oidx < len(aio.KEYPOINTS_2D) \
                else f"p{oidx + 1}"
            what = "dropped" if "KEYPOINT_OUTLIER" in reasons else "suspected"
            lines.append(f"Outlier      {name} {what}")
        usable = rej.get("usable") or {}
        if usable:
            ok = [k for k, v in usable.items() if v]
            lines.append("Usable       " + (", ".join(ok) if ok else "none"))
        va = rej.get("view_angle_deg")
        if va is not None:
            lines.append(f"ViewAngle    {va:.1f} deg")
        return "\n".join(lines)

    def _ask_algo_params(self):
        """Modal algorithm-parameters form; returns a params dict or None.

        Parameters: the "Input Type: Noisy" checkbox, the "Head/Tail solution"
        dropdown (#1 / #2 / Joint with wings / joint constrained), the
        "Velocity" dropdown (vel_vec / corrected_by_2D_vel_vec), and -- in the
        "Joint-solver parameters" box -- the noise model (sigma_px, sigma_V_deg)
        and every "joint constrained" knob: the shape/ratio/size/alpha bounds,
        the robust loss and f_scale, and the rejection thresholds and gates.
        The form opens pre-filled with the current parameters
        (``self.algo_params``), so it always shows the last choice.

        The viewer already owns matplotlib's Tk root, so this opens a Toplevel
        over it rather than a second ``tk.Tk()`` -- two live Tk interpreters
        make the widgets ignore their initial values, which is why the form
        used to open on the defaults no matter what was stored.
        """
        try:
            import tkinter as tk
            from tkinter import ttk
            from tkinter import messagebox
        except Exception:
            return None

        parent = getattr(tk, "_default_root", None)
        try:
            win = tk.Toplevel(parent) if parent is not None else tk.Tk()
        except Exception:
            return None

        cur = self.algo_params
        win.title("Algorithm parameters")
        win.resizable(False, False)
        frm = ttk.Frame(win, padding=12)
        frm.grid()

        noisy = tk.BooleanVar(win)
        noisy.set(bool(cur["input_noisy"]))
        ttk.Checkbutton(frm, text="Input Type: Noisy", variable=noisy) \
            .grid(row=0, column=0, sticky="w", pady=(0, 8))

        # Filter in a gimbal-stabilized world frame (undo a re-pointing camera).
        stabilize = tk.BooleanVar(win)
        stabilize.set(bool(cur.get("use_stabilizer_filter", False)))
        ttk.Checkbutton(frm, text="Use Stabilizer Filter", variable=stabilize) \
            .grid(row=0, column=1, sticky="w", pady=(0, 8))

        ttk.Label(frm, text="Head/Tail solution:") \
            .grid(row=1, column=0, sticky="w")
        combo = ttk.Combobox(frm, state="readonly",
                             values=[o for o in algo.HEAD_TAIL_OPTIONS
                                     if o != "Average"], width=20)
        combo.grid(row=1, column=1, sticky="w", padx=(8, 0))
        combo.set(cur["head_tail_solution"])     # open on the last choice

        ttk.Label(frm, text="Velocity:") \
            .grid(row=2, column=0, sticky="w", pady=(8, 0))
        vel = ttk.Combobox(frm, state="readonly",
                           values=algo.VELOCITY_OPTIONS, width=20)
        vel.grid(row=2, column=1, sticky="w", padx=(8, 0), pady=(8, 0))
        vel.set(cur["velocity_source"])          # open on the last choice

        # What the measured range refers to ("auto" = the document's own
        # Range_reference, e.g. the wing midpoint for TEST4-style scenarios).
        ttk.Label(frm, text="Range reference:") \
            .grid(row=3, column=0, sticky="w", pady=(8, 0))
        rref = ttk.Combobox(frm, state="readonly",
                            values=algo.RANGE_REFERENCE_OPTIONS, width=20)
        rref.grid(row=3, column=1, sticky="w", padx=(8, 0), pady=(8, 0))
        rref.set(cur.get("range_reference", "auto"))

        # Joint-solver parameters (every algorithm parameter lives on this one
        # form; the bounds/robustness/gates apply to "joint constrained" only,
        # sigma_px/sigma_V_deg to both joint methods). A blank L1/L2/ratio bound
        # disables it. Defaults are the DEFAULT_ALGO_PARAMS defaults.
        jf = ttk.LabelFrame(frm, text="Joint-solver parameters", padding=8)
        jf.grid(row=4, column=0, columnspan=2, sticky="we", pady=(10, 0))

        def _fmt(x):
            return "" if x is None else f"{x:g}"

        entries = {}
        fields = [
            ("sigma_px", "Keypoint noise sigma_px [px]"),
            ("sigma_V_deg", "Velocity noise sigma_V [deg]"),
            ("ratio_max", "Max L1/L2 ratio k (blank=off)"),
            ("f_scale", "Robust loss f_scale [sigma]"),
            ("outlier_sigma", "Outlier drop sigma"),
            ("temporal_outlier_sigma", "Temporal outlier sigma"),
            ("alpha_min", "alpha min"),
            ("alpha_max", "alpha max"),
            ("L1_min", "L1 min [m] (blank=off)"),
            ("L1_max", "L1 max [m] (blank=off)"),
            ("L2_min", "L2 min [m] (blank=off)"),
            ("L2_max", "L2 max [m] (blank=off)"),
            ("p_value", "Reject chi2 p-value"),
            ("cond_max", "Reject cond(J) max"),
            ("gate_px", "Gate min body/wing [px]"),
            ("gate_angle_min_deg", "Gate nose-on angle [deg]"),
            ("gate_angle_max_deg", "Gate broadside angle [deg]"),
            ("gate_sigma_alpha", "Gate sigma_alpha max"),
            ("plausible_L_min", "Plausible L min [m]"),
            ("plausible_L_max", "Plausible L max [m]"),
        ]
        for i, (key, label) in enumerate(fields):
            r, c = divmod(i, 2)
            cell = ttk.Frame(jf)
            cell.grid(row=r, column=c, sticky="w", padx=(0, 12), pady=2)
            ttk.Label(cell, text=label, width=26, anchor="w") \
                .grid(row=0, column=0)
            var = tk.StringVar(win, _fmt(cur[key]))
            ttk.Entry(cell, textvariable=var, width=8).grid(row=0, column=1)
            entries[key] = var

        rloss = len(fields) // 2 + 1
        ttk.Label(jf, text="Robust loss") \
            .grid(row=rloss, column=0, sticky="w", pady=(4, 0))
        loss = ttk.Combobox(jf, state="readonly", values=algo.LOSS_OPTIONS,
                           width=10)
        loss.grid(row=rloss, column=1, sticky="w", pady=(4, 0))
        loss.set(cur["loss"])

        # How a single gross-outlier keypoint is handled once a frame is rejected
        # as inconsistent: off / flag (report + keep rejected) / robust / drop
        # (experimental single-frame salvage). See joint_solver.OUTLIER_MODES.
        ttk.Label(jf, text="Outlier mode") \
            .grid(row=rloss + 1, column=0, sticky="w", pady=(4, 0))
        omode = ttk.Combobox(jf, state="readonly",
                             values=algo.OUTLIER_MODE_OPTIONS, width=10)
        omode.grid(row=rloss + 1, column=1, sticky="w", pady=(4, 0))
        omode.set(cur.get("outlier_mode", "flag"))

        # Causal multi-frame 2D outlier detection (Solve Full): drops a keypoint
        # that jumps for one frame. The reliable detector (~99% recall on TEST4).
        temporal = tk.BooleanVar(win, bool(cur.get("temporal_outliers", False)))
        ttk.Checkbutton(jf, text="Temporal outlier detection (multi-frame)",
                        variable=temporal) \
            .grid(row=rloss + 2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        result = {}

        def _ok():
            params = {"input_noisy": bool(noisy.get()),
                      "use_stabilizer_filter": bool(stabilize.get()),
                      "outlier_mode": omode.get(),
                      "temporal_outliers": bool(temporal.get()),
                      "head_tail_solution": combo.get(),
                      "velocity_source": vel.get(),
                      "range_reference": rref.get(),
                      "loss": loss.get()}
            for key, var in entries.items():
                params[key] = var.get().strip()
            try:
                algo.algo_params(override=params)      # validate before closing
            except ValueError as exc:
                messagebox.showerror("Invalid parameter", str(exc), parent=win)
                return
            result["params"] = params
            win.destroy()

        def _reset():
            # Restore every widget to the built-in DEFAULT_ALGO_PARAMS (does not
            # close the form or persist -- the user still confirms with OK).
            d = algo.DEFAULT_ALGO_PARAMS
            noisy.set(bool(d["input_noisy"]))
            stabilize.set(bool(d["use_stabilizer_filter"]))
            temporal.set(bool(d["temporal_outliers"]))
            combo.set(d["head_tail_solution"])
            vel.set(d["velocity_source"])
            rref.set(d["range_reference"])
            loss.set(d["loss"])
            omode.set(d["outlier_mode"])
            for key, var in entries.items():
                var.set(_fmt(d[key]))

        bar = ttk.Frame(frm)
        bar.grid(row=5, column=0, columnspan=2, sticky="we", pady=(12, 0))
        ttk.Button(bar, text="OK", command=_ok).pack(side="left")
        ttk.Button(bar, text="Cancel", command=win.destroy) \
            .pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Defaults", command=_reset).pack(side="right")

        try:
            if parent is not None:
                win.transient(parent)
            win.grab_set()
            if parent is not None:
                win.wait_window()        # modal over the running mainloop
            else:
                win.mainloop()           # we own the only root
        except Exception:
            try:
                win.destroy()
            except Exception:
                pass
            return None
        return result.get("params")

    def _on_save(self, _event):
        path = self._ask_save()
        if not path:
            return
        try:
            aio.save_json(path, self.doc)
            self.path = path
            self._status.set_text(self._status_text() + "  [saved]")
        except Exception as exc:  # pragma: no cover - surfaced in the GUI
            self._status.set_text(f"save failed: {exc}")
        self.fig.canvas.draw_idle()

    def _on_noise_target(self, label):
        self.noise_target = label
        p = NOISE_PARAMS[label]
        self._status.set_text(
            self._status_text()
            + f"  [noise {label} σ={self.noise_sigma[label]:.3g}{p['unit']}]")
        self.fig.canvas.draw_idle()

    def _build_outlier_combobox(self):
        """Place the Outliers-prob dropdown on the canvas, under the noise buttons.

        Uses a real ttk.Combobox (the app's Tk backend). Positioned from the figure
        rectangle in ``self._outlier_combo_rect`` (the Tk canvas fills the figure,
        so figure fractions map to place() with the y axis flipped). Under a
        headless/Agg backend there is no Tk widget, so this is a no-op and the
        probability stays at its default 0.
        """
        self._outlier_combo = None
        try:
            import tkinter as tk
            from tkinter import ttk
            canvas_w = self.fig.canvas.get_tk_widget()
        except Exception:
            return
        x, y, w, h = self._outlier_combo_rect
        var = tk.StringVar(canvas_w, value=OUTLIER_PROB_LABELS[
            OUTLIER_PROB_OPTIONS.index(self.outlier_prob)])
        combo = ttk.Combobox(canvas_w, textvariable=var, state="readonly",
                             values=OUTLIER_PROB_LABELS)
        combo.place(in_=canvas_w, relx=x, rely=1.0 - (y + h),
                    relwidth=w, relheight=h)
        combo.bind("<<ComboboxSelected>>",
                   lambda _e: self._on_outlier_prob(var.get()))
        self._outlier_combo = combo
        self._outlier_var = var

    def _on_outlier_prob(self, label):
        """Outliers-prob dropdown: set the per-keypoint 2D outlier rate and re-sample
        the 2D Noisy_GT (outliers live only in the keypoints). Scenario-wide, like
        the noise level."""
        self.outlier_prob = OUTLIER_PROB_OPTIONS[OUTLIER_PROB_LABELS.index(label)]
        s = self.noise_sigma["2D"]
        docs = self._scenario["docs"] if self._scenario else [self.doc]
        for i, d in enumerate(docs):
            self._sample_noisy_doc(d, "2D", s, frame=i)
        self._set_save_all_enabled(False)      # re-sampled inputs invalidate solves
        scope = " (all frames)" if self._scenario else ""
        self._status.set_text(
            self._status_text() + f"  [outliers p={label}{scope}]")
        self._grid.draw()
        self.render()
        self.fig.canvas.draw_idle()

    def _noise_rng(self, target, s, frame):
        """Deterministic RNG for one (frame, target, sigma) noise sample.

        Seeding from these inputs makes the Noisy_GT reproducible: the same
        noise level on the same frame/component yields the same values every
        time (across Up/Down presses that return to the level, and across runs).
        Sigma is quantized to 1e-6 (levels differ by a factor 1.5, so this never
        collides) to be robust to float round-trips. ``target`` may be a real
        NOISE_PARAMS key or a derived stream name (e.g. "2D-outlier"); the latter
        gets its own index so it never collides with the Gaussian streams.
        """
        keys = list(NOISE_PARAMS)
        target_idx = keys.index(target) if target in keys else 100 + len(target)
        ss = np.random.SeedSequence(
            [self._noise_seed, int(frame), target_idx, int(round(s * 1e6))])
        return np.random.default_rng(ss)

    def _sample_noisy_doc(self, doc, target, s, frame=0):
        """Re-sample one ``target``'s Noisy_GT = GT + N(0, s) on ``doc``.

        Reads GT straight from ``doc`` so it works on any frame's stored
        document, not only the live one. ``frame`` seeds the deterministic RNG
        (see _noise_rng), so each frame gets its own reproducible noise.
        """
        rng = self._noise_rng(target, s, frame)
        if target == "2D":
            for el in KEYPOINTS:
                e = doc["Coordinates_2D"][ELEMENT_2D[el]]["GT"]
                if e is None:
                    continue    # cannot re-derive noise without a GT reference
                gt = np.array([e["u"], e["v"]])
                doc["Coordinates_2D"][ELEMENT_2D[el]]["Noisy_GT"] = \
                    aio.vec2(gt + rng.normal(0.0, s, size=2))
            # Fin tip: drawn after the four keypoints so their noise is
            # unchanged whether or not the dataset has a tail_top.
            e = (doc.get("Tail_top_2D") or {}).get("GT")
            if e is not None:
                doc["Tail_top_2D"]["Noisy_GT"] = aio.vec2(
                    np.array([e["u"], e["v"]]) + rng.normal(0.0, s, size=2))
            # Gross outliers: a SECOND, independent pass (own RNG stream) so the
            # Gaussian noise above is identical whether or not outliers are on.
            # With probability outlier_prob a keypoint is moved to GT +
            # U(OUTLIER_SIGMA_RANGE)*s in a random direction -- a true outlier. The
            # injected keypoints are recorded in doc["Outlier_2D"] (2D element
            # names) so the 2D views can mark them with a red X; the list is reset
            # every re-sample, so dropping the probability to 0 clears the marks.
            outliers = []
            if self.outlier_prob > 0.0 and s > 0.0:
                orng = self._noise_rng("2D-outlier", s, frame)
                for el in KEYPOINTS:
                    e = doc["Coordinates_2D"][ELEMENT_2D[el]]["GT"]
                    if e is None:
                        continue
                    if orng.random() < self.outlier_prob:
                        mag = orng.uniform(*OUTLIER_SIGMA_RANGE) * s
                        ang = orng.uniform(0.0, 2 * np.pi)
                        off = mag * np.array([np.cos(ang), np.sin(ang)])
                        doc["Coordinates_2D"][ELEMENT_2D[el]]["Noisy_GT"] = \
                            aio.vec2(np.array([e["u"], e["v"]]) + off)
                        outliers.append(ELEMENT_2D[el])
            doc["Outlier_2D"] = outliers
        elif target == "Velocity":
            e = doc["Velocity_vector_3D"]["GT"]
            if e is not None:
                V = np.array([e["V_x"], e["V_y"], e["V_z"]])
                mag = np.linalg.norm(V)
                noisy = V
                if mag > 1e-12 and s > 0:
                    u = V / mag
                    # Rotate the GT direction by N(0, s deg) about a random axis
                    # perpendicular to it (an isotropic, magnitude-independent
                    # direction error); the magnitude is kept, like GT.
                    r = rng.normal(0.0, 1.0, size=3)
                    axis = np.cross(u, r)
                    na = np.linalg.norm(axis)
                    if na > 1e-12:
                        angle = np.deg2rad(rng.normal(0.0, s))
                        u = _rotation_about(axis / na, angle) @ u
                    noisy = u * mag
                doc["Velocity_vector_3D"]["Noisy_GT"] = aio.vel(noisy)
        else:                   # "Range"
            D = doc["Range_meters"]["GT"]
            if D is not None:
                noisy = max(1.0, D + rng.normal(0.0, s))
                doc["Range_meters"]["Noisy_GT"] = aio.scalar(noisy)

    def _on_noise(self, up):
        """Noise Up/Down: adjust the selected sigma and re-sample Noisy_GT.

        In scenario mode the re-sample applies to EVERY frame's stored document
        (the noise level is a scenario-wide setting), not just the live frame.
        """
        target = self.noise_target
        p = NOISE_PARAMS[target]
        s = self.noise_sigma[target]
        if up:
            s = p["min"] if s <= 0 else min(s * NOISE_FACTOR, p["max"])
        else:
            s = s / NOISE_FACTOR
            if s < p["min"]:
                s = 0.0
        self.noise_sigma[target] = s

        docs = self._scenario["docs"] if self._scenario else [self.doc]
        for i, d in enumerate(docs):
            self._sample_noisy_doc(d, target, s, frame=i)
        # Re-sampling the inputs invalidates any existing solutions.
        self._set_save_all_enabled(False)

        scope = " (all frames)" if self._scenario else ""
        self._status.set_text(
            self._status_text()
            + f"  [noise {target} σ={s:.3g}{p['unit']}{scope}]")
        self._grid.draw()       # Noisy_GT cells may have become enabled
        self.render()
        self.fig.canvas.draw_idle()

    @staticmethod
    def _ask_open():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            path = filedialog.askopenfilename(
                title="Open reconstruction JSON", initialdir=_ROOT,
                filetypes=[("JSON", "*.json"), ("All files", "*.*")])
            root.destroy()
            return path
        except Exception:
            return None

    @staticmethod
    def _ask_folder():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            path = filedialog.askdirectory(
                title="Open scenario folder", initialdir=_ROOT)
            root.destroy()
            return path
        except Exception:
            return None

    @staticmethod
    def _show_info(title, message):
        """Modal info box (OK button only); no-op if Tk is unavailable."""
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showinfo(title, message, parent=root)
            root.destroy()
        except Exception:
            pass

    # ------------------------------------------------------ prototypes #
    @staticmethod
    def _load_prototypes(path):
        """Parse a strict prototypes JSON into table rows.

        Expects ``{"prototypes": [{"path": <model json>, "icon": <png>}, ...]}``.
        For each entry the referenced model's ``Aircraft_Schema[0]`` supplies
        ``bodyLength`` / ``wingSpan`` / ``wingsToBodyRatio`` (the solver's
        "alpha"); the display name is the model file's stem. Only the first 8
        entries are kept and a trailing UNKNOWN row is always appended. Raises
        ``ValueError`` (with a human-readable message) on malformed input.
        """
        try:
            with open(path, "r") as fh:
                doc = json.load(fh)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not read JSON:\n{exc}")
        protos = doc.get("prototypes") if isinstance(doc, dict) else None
        if not isinstance(protos, list):
            raise ValueError('Missing or invalid "prototypes" array.')

        rows = []
        for i, entry in enumerate(protos[:8]):
            if not isinstance(entry, dict) or "path" not in entry:
                raise ValueError(f"Prototype #{i} has no \"path\".")
            mpath = entry["path"]
            try:
                with open(mpath, "r") as fh:
                    text = fh.read()
                # Model files are hand-edited and often carry trailing commas;
                # strip them so the schema still loads.
                text = re.sub(r",(\s*[}\]])", r"\1", text)
                model = json.loads(text)
                schema = model["Aircraft_Schema"][0]
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"Bad model JSON for {mpath}:\n{exc}")
            rows.append({
                "name": os.path.splitext(os.path.basename(mpath))[0],
                "icon": entry.get("icon"),
                "path": mpath,   # model JSON (holds Aircraft_Mesh for replay export)
                "body_length": schema.get("bodyLength"),
                "wing_span": schema.get("wingSpan"),
                "alpha": schema.get("wingsToBodyRatio"),
                "use": True,
            })
        rows.append({"name": "UNKNOWN", "icon": None, "body_length": None,
                     "wing_span": None, "alpha": None, "use": True})
        return rows

    def _on_prototype_dialog(self, _event):
        """Open the Prototype Dialog: Load + Enable, and a table of prototypes.

        UI only for now -- the ``use`` checkboxes and the Enable toggle are
        stored on ``self`` but not yet consumed by the solver. No-op when Tk is
        unavailable (headless/Agg backend), mirroring the other dialogs.
        """
        try:
            import tkinter as tk
            from tkinter import ttk
            from tkinter import filedialog, messagebox
        except Exception:
            return

        parent = getattr(tk, "_default_root", None)
        try:
            win = tk.Toplevel(parent) if parent is not None else tk.Tk()
        except Exception:
            return

        win.title("Prototype Dialog")
        win.resizable(False, False)
        frm = ttk.Frame(win, padding=12)
        frm.grid()

        enabled = tk.BooleanVar(win, bool(self._prototypes_enabled))
        images = []   # keep PhotoImage refs alive against Tk's GC
        use_vars = []

        # Matching knobs (upper row); pre-filled from the live _match_params.
        mp = self._match_params
        v_mode = tk.StringVar(win, mp["error_mode"])
        v_window = tk.StringVar(win, str(int(mp["window"])))
        v_agg = tk.StringVar(win, mp["aggregation"])
        v_k = tk.StringVar(win, str(int(mp["k"])))
        v_thr = tk.StringVar(win, f"{mp['unknown_threshold']:g}")

        # Table lives in its own frame so Load can rebuild it in place.
        table = ttk.Frame(frm)
        table.grid(row=1, column=0, columnspan=3, sticky="we", pady=(10, 0))

        def _populate():
            for child in table.winfo_children():
                child.destroy()
            images.clear()
            use_vars.clear()
            headers = ["use", "icon", "name", "BodyLength", "WingSpan", "Alpha"]
            for c, text in enumerate(headers):
                ttk.Label(table, text=text, font=("TkDefaultFont", 9, "bold")) \
                    .grid(row=0, column=c, sticky="w", padx=6, pady=(0, 4))

            def _fmt(v):
                return "" if v is None else f"{v:g}"

            for r, row in enumerate(self._prototypes, start=1):
                uv = tk.BooleanVar(win, bool(row.get("use")))
                use_vars.append((uv, row))
                ttk.Checkbutton(table, variable=uv) \
                    .grid(row=r, column=0, padx=6, pady=2)
                icon = row.get("icon")

                def _placeholder_icon():
                    # No image (e.g. the UNKNOWN row): show a "?" glyph instead.
                    ttk.Label(table, text="?",
                              font=("TkDefaultFont", 22, "bold")) \
                        .grid(row=r, column=1, padx=6, pady=2)

                if icon and os.path.exists(icon):
                    try:
                        img = tk.PhotoImage(file=icon)
                        # 20% larger thumbnail cap (was 48px) -> taller rows.
                        while img.width() > 58 or img.height() > 58:
                            img = img.subsample(2, 2)
                        images.append(img)
                        ttk.Label(table, image=img) \
                            .grid(row=r, column=1, padx=6, pady=2)
                    except Exception:
                        _placeholder_icon()
                else:
                    _placeholder_icon()
                ttk.Label(table, text=row.get("name", "")) \
                    .grid(row=r, column=2, sticky="w", padx=6)
                ttk.Label(table, text=_fmt(row.get("body_length"))) \
                    .grid(row=r, column=3, sticky="w", padx=6)
                ttk.Label(table, text=_fmt(row.get("wing_span"))) \
                    .grid(row=r, column=4, sticky="w", padx=6)
                ttk.Label(table, text=_fmt(row.get("alpha"))) \
                    .grid(row=r, column=5, sticky="w", padx=6)

        def _load():
            path = filedialog.askopenfilename(
                title="Open prototypes JSON",
                initialdir=os.path.join(_ROOT, "inputs"),
                filetypes=[("JSON", "*.json"), ("All files", "*.*")],
                parent=win)
            if not path:
                return
            try:
                rows = self._load_prototypes(path)
            except ValueError as exc:
                messagebox.showerror("Invalid prototypes", str(exc), parent=win)
                return
            self._prototypes = rows
            self._prototypes_path = path
            _populate()

        def _close():
            # Persist the use flags + Enable toggle back onto the viewer.
            for uv, row in use_vars:
                row["use"] = bool(uv.get())
            self._prototypes_enabled = bool(enabled.get())
            # Parse the matching knobs; keep the previous value on a bad entry.
            self._match_params["error_mode"] = v_mode.get()
            self._match_params["aggregation"] = v_agg.get()
            try:
                self._match_params["window"] = max(1, int(float(v_window.get())))
            except ValueError:
                pass
            try:
                self._match_params["k"] = max(1, int(float(v_k.get())))
            except ValueError:
                pass
            try:
                self._match_params["unknown_threshold"] = \
                    float(np.clip(float(v_thr.get()), 0.0, 1.0))
            except ValueError:
                pass
            win.destroy()
            # Recompute/refresh the chart so dialog changes take effect at once.
            if self.fig is not None:
                self.render()
                self.fig.canvas.draw_idle()

        def _cancel():
            # Exit without persisting anything (use flags, Enable, knobs).
            win.destroy()

        top = ttk.Frame(frm)
        top.grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Button(top, text="Load", command=_load).pack(side="left")
        ttk.Checkbutton(top, text="Enable", variable=enabled) \
            .pack(side="left", padx=(12, 0))
        # Matching knobs, inline on the same upper row.
        ttk.Label(top, text="error").pack(side="left", padx=(16, 2))
        ttk.Combobox(top, textvariable=v_mode, state="readonly", width=12,
                     values=["ignore_scale", "regular"]).pack(side="left")
        ttk.Label(top, text="window").pack(side="left", padx=(12, 2))
        ttk.Entry(top, textvariable=v_window, width=4).pack(side="left")
        ttk.Label(top, text="agg").pack(side="left", padx=(12, 2))
        ttk.Combobox(top, textvariable=v_agg, state="readonly", width=9,
                     values=["median", "kmax", "voting", "kvoting"]) \
            .pack(side="left")
        ttk.Label(top, text="K").pack(side="left", padx=(12, 2))
        ttk.Entry(top, textvariable=v_k, width=3).pack(side="left")
        ttk.Label(top, text="UNKNOWN T").pack(side="left", padx=(12, 2))
        ttk.Entry(top, textvariable=v_thr, width=5).pack(side="left")

        bar = ttk.Frame(frm)
        bar.grid(row=2, column=0, columnspan=3, sticky="we", pady=(12, 0))
        ttk.Button(bar, text="OK", command=_close).pack(side="left")
        ttk.Button(bar, text="Cancel", command=_cancel) \
            .pack(side="left", padx=(6, 0))

        if self._prototypes:
            _populate()

        try:
            if parent is not None:
                win.transient(parent)
            win.grab_set()
            win.protocol("WM_DELETE_WINDOW", _close)
            if parent is not None:
                win.wait_window()
            else:
                win.mainloop()
        except Exception:
            try:
                win.destroy()
            except Exception:
                pass

    def _ask_save(self):
        """Save dialog, pre-filled with the currently loaded JSON path."""
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            path = filedialog.asksaveasfilename(
                title="Save reconstruction JSON",
                initialdir=os.path.dirname(os.path.abspath(self.path)),
                initialfile=os.path.basename(self.path),
                defaultextension=".json",
                filetypes=[("JSON", "*.json"), ("All files", "*.*")])
            root.destroy()
            return path
        except Exception:
            return None

    # ------------------------------------------------------------- render #
    def _refresh_corrected_velocity(self):
        """Keep the Computed velocity slot = the live 2D-corrected velocity.

        The Computed velocity is the source velocity with its azimuth about
        the line of sight fused with the 2D tail->nose axis, weighted by the
        sigma_px / sigma_V_deg noise model (see algo.corrected_velocity).
        Recomputing it every render -- from the source
        the algorithm parameters select (Noisy_GT or GT) -- means noise presses
        and GT edits update it immediately, without pressing Solve. A full Solve
        stores the same value, so this stays consistent with the solution.
        """
        source = "Noisy_GT" if self.algo_params.get("input_noisy") else "GT"
        V_corr = algo.corrected_velocity(self.doc, source, self.algo_params)
        self.doc["Velocity_vector_3D"]["Computed"] = \
            None if V_corr is None else aio.vel(V_corr)

    def render(self):
        self._refresh_corrected_velocity()
        self._update_reject_banner()
        # The scenario-results view owns its own stacked axes; keep them hidden
        # for every other view.
        for a in (self._ax_sc2d, self._ax_sc3d, self._ax_scang,
                  self._ax_scroll, *self._ax_traj):
            a.set_visible(False)
        if self.view == "scenario_results":
            self.ax.set_visible(False)
            self.ax3d.set_visible(False)
            self._render_scenario_results()
            return
        if self.view == "scenario_dims":
            self.ax.set_visible(False)
            self.ax3d.set_visible(False)
            self._render_scenario_dims()
            return
        if self.view == "scenario_report":
            self.ax3d.set_visible(False)
            self.ax.set_visible(True)
            self.ax.clear()
            self._render_scenario_report()
            return
        if self.view == "trajectory":
            self.ax.set_visible(False)
            self.ax3d.set_visible(False)
            self._render_trajectory()
            return
        if self.view == "prototype_match":
            self.ax.set_visible(False)
            self.ax3d.set_visible(False)
            self._render_prototype_match()
            return
        if self.view in ("3d", "edit", "results"):
            self.ax.set_visible(False)
            self.ax3d.set_visible(True)
            if self.view == "results":
                self._render_results_3d()
            else:
                self._render_pinhole_3d()
            return
        self.ax3d.set_visible(False)
        self.ax.set_visible(True)
        self.ax.clear()
        if self.view == "2D":
            self._render_2d()
        elif self.view == "results2d":
            self._render_results_2d()
        else:
            self._render_pinhole()

    def _render_placeholder(self, text):
        self.ax.set_axis_off()
        self.ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=12,
                     color="#555555", transform=self.ax.transAxes)

    def _render_2d(self):
        ax = self.ax
        ax.set_axis_on()
        cam = self.doc["Camera_parameters"]
        W, H = cam["W_pixels"], cam["H_pixels"]

        ax.add_patch(Rectangle((0, 0), W, H, fill=False,
                               edgecolor="gray", linewidth=1.0))
        ax.set_xlim(-0.05 * W, 1.05 * W)
        ax.set_ylim(1.05 * H, -0.05 * H)     # image convention: v points down
        ax.set_aspect("equal")
        ax.set_xlabel("u (px)")
        ax.set_ylabel("v (px)")
        ax.set_title("2D image plane")
        ax.grid(True, linestyle=":", alpha=0.4)

        for el in KEYPOINTS:
            color = POINT_COLORS[el]
            for v in DISPLAY_VARIANTS:
                if not self._is_visible(el, "2D", v):
                    continue
                p = self.point2d(el, v)
                if p is None:
                    continue
                style = VARIANT_MARKERS[v]
                ax.plot(p[0], p[1], linestyle="none", marker=style["marker"],
                        markersize=10, markeredgecolor=color,
                        markerfacecolor=(color if style["filled"] else "none"),
                        markeredgewidth=1.6, zorder=3)

        # Red X over the keypoint the SOLVER flagged as an outlier. This is a
        # RESULT of the solve, so it is tied to the Computed variant: it shows only
        # when that keypoint's Computed is visible and toggles with it.
        self._draw_detected_outlier_2d(self.ax)

        self._draw_segment_arrow(["P1_tail", "P2_nose"], BODY_ARROW)
        self._draw_segment_arrow(["P3_left_wing", "P4_right_wing"], WING_ARROW)
        self._draw_fin_2d()
        self._draw_velocity_arrow()
        self._draw_weights_2d(self.ax)
        if self.show_legends:
            self._draw_legends()

    def _detected_outlier_els(self):
        """Keypoints flagged as outliers this frame (a solve result, not the
        injected truth): the causal temporal detections (Temporal_outliers_2D) plus
        the single-frame solver's best guess (Rejection.outlier_idx)."""
        rev = {v: k for k, v in ELEMENT_2D.items()}
        els = [rev[n] for n in (self.doc.get("Temporal_outliers_2D") or [])
               if n in rev]
        rej = self.doc.get("Rejection")
        oi = None if not rej else rej.get("outlier_idx")
        if oi is not None and 0 <= oi < len(KEYPOINTS) and KEYPOINTS[oi] not in els:
            els.append(KEYPOINTS[oi])
        return els

    def _draw_detected_outlier_2d(self, ax, source="Noisy_GT"):
        """Red X over each flagged outlier keypoint, on its measured pixel. Gated on
        the keypoint's Computed visibility so it toggles with Computed."""
        for el in self._detected_outlier_els():
            if not self._is_visible(el, "2D", "Computed"):
                continue
            p = self.point2d(el, source)
            if p is None:
                p = self.point2d(el, "GT")
            if p is not None:
                self._draw_outlier_x(ax, p)

    @staticmethod
    def _draw_outlier_x(ax, p):
        """A bold red X marking an outlier keypoint at pixel ``p``."""
        ax.plot(p[0], p[1], linestyle="none", marker="x", markersize=16,
                markeredgecolor="#d62728", markeredgewidth=2.6, zorder=6)

    def _draw_segment_arrow(self, elements, color):
        v = self._priority_variant_2d(elements)
        if v is None:
            return
        p_from = self.point2d(elements[0], v)
        p_to = self.point2d(elements[1], v)
        self.ax.annotate("", xy=tuple(p_to), xytext=tuple(p_from),
                         arrowprops=dict(arrowstyle="-|>", color=color, lw=2.0,
                                         shrinkA=6, shrinkB=6), zorder=2)

    def _draw_fin_2d(self):
        """Projected tail fin in the 2D view (same variant as the body arrow).

        Derived from 3D data, so it is skipped for 2D-only variants
        (e.g. Noisy_GT, which has no 3D keypoints).
        """
        v = self._priority_variant_2d(["P1_tail", "P2_nose"])
        if v is None:
            return
        seg = self._fin_segment(v)
        if seg is None:
            return
        fx, fy, cx, cy = aio.camera_intrinsics(self.doc["Camera_parameters"])
        a = aio.project_pixel(seg[0], fx, fy, cx, cy)
        b = aio.project_pixel(seg[1], fx, fy, cx, cy)
        self.ax.plot([a[0], b[0]], [a[1], b[1]], color=BODY_ARROW, lw=2.0,
                     solid_capstyle="round", zorder=2)

    # ---------------------------------------------- 2D results view (f) #
    def _projected_computed_2d(self):
        """{el: pixel} — the Computed 3D points reprojected to the image."""
        fx, fy, cx, cy = aio.camera_intrinsics(self.doc["Camera_parameters"])
        out = {}
        for el in KEYPOINTS:
            P = self.point3d(el, "Computed")
            if P is None or P[2] <= 1e-9:
                continue
            out[el] = aio.project_pixel(P, fx, fy, cx, cy)
        return out

    def _results2d_error_text(self):
        """Pixel |err| vs GT table, or None (no solve this session).

        Always references ground truth: err_computed is the reprojected
        Computed point against GT. When the solve ran on Noisy_GT, err_noisy
        (the noisy input pixel vs GT) is shown alongside so you can see whether
        the reconstruction beat its noisy input (computed < noisy). Recomputed
        live, so later noise presses move the noisy column.
        """
        src = self._last_solve_source
        if src is None:
            return None
        err_c = algo.reprojection_errors_px(self.doc, "GT")
        if err_c is None:
            return None
        if src == "Noisy_GT":
            err_n = algo.pixel_errors_2d(self.doc, "Noisy_GT", "GT") or {}
            lines = [f"|err| (px) vs GT{'noisy':>9s}{'comp':>8s}"]
            for name in err_c:                   # keypoints + "mean"
                n = err_n.get(name)
                ns = f"{n:9.2f}" if n is not None else f"{'-':>9s}"
                lines.append(f"  {name:<13s}{ns}{err_c[name]:8.2f}")
        else:
            lines = ["|err| (px) vs GT (computed)"]
            lines += [f"  {name:<14s}{e:8.2f}" for name, e in err_c.items()]
        rej = self.doc.get("Rejection")
        if rej:
            lines.append(self._rejection_lines(rej))
        return "\n".join(lines)

    def _render_results_2d(self):
        """2D results: GT + Noisy_GT pixels vs the reprojected Computed
        points, with the pixel error norm against the solve's source."""
        ax = self.ax
        ax.set_axis_on()
        cam = self.doc["Camera_parameters"]
        W, H = cam["W_pixels"], cam["H_pixels"]
        fx, fy, cx, cy = aio.camera_intrinsics(cam)

        ax.add_patch(Rectangle((0, 0), W, H, fill=False,
                               edgecolor="gray", linewidth=1.0))
        ax.set_xlim(-0.05 * W, 1.05 * W)
        ax.set_ylim(1.05 * H, -0.05 * H)     # image convention: v points down
        ax.set_aspect("equal")
        ax.set_xlabel("u (px)")
        ax.set_ylabel("v (px)")
        ax.set_title("2D results — GT / Noisy vs projected Computed (pixels)")
        ax.grid(True, linestyle=":", alpha=0.4)

        def marker(p, el, v, alpha=1.0):
            style = VARIANT_MARKERS[v]
            color = POINT_COLORS[el]
            ax.plot(p[0], p[1], linestyle="none", marker=style["marker"],
                    markersize=10, markeredgecolor=color,
                    markerfacecolor=(color if style["filled"] else "none"),
                    markeredgewidth=1.6, alpha=alpha, zorder=3)

        def arrow(a, b, color, lw, alpha=1.0):
            ax.annotate("", xy=tuple(b), xytext=tuple(a),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                        shrinkA=6, shrinkB=6, alpha=alpha),
                        zorder=2)

        def fin_px(variant, alpha=1.0):
            seg = self._fin_segment(variant)
            if seg is None:
                return
            a = aio.project_pixel(seg[0], fx, fy, cx, cy)
            b = aio.project_pixel(seg[1], fx, fy, cx, cy)
            ax.plot([a[0], b[0]], [a[1], b[1]], color=BODY_ARROW, lw=2.0,
                    solid_capstyle="round", alpha=alpha, zorder=2)

        # Each variant obeys its visibility-grid row (kind "2D").
        def vis(el, v):
            return self._is_visible(el, "2D", v)

        # Measured pixels: GT (filled) and Noisy_GT (open).
        for v in ("GT", "Noisy_GT"):
            for el in KEYPOINTS:
                p = self.point2d(el, v)
                if p is not None and vis(el, v):
                    marker(p, el, v)
        pg = {el: self.point2d(el, "GT") for el in KEYPOINTS}
        if vis("P1_tail", "GT") and vis("P2_nose", "GT") \
                and pg["P1_tail"] is not None and pg["P2_nose"] is not None:
            arrow(pg["P1_tail"], pg["P2_nose"], BODY_ARROW, 2.0)
        if vis("P3_left_wing", "GT") and vis("P4_right_wing", "GT") \
                and pg["P3_left_wing"] is not None \
                and pg["P4_right_wing"] is not None:
            arrow(pg["P3_left_wing"], pg["P4_right_wing"], WING_ARROW, 1.6)
        if all(vis(el, "GT") for el in KEYPOINTS):
            fin_px("GT")

        # Reprojected Computed points + overlay at reduced alpha.
        proj = {el: p for el, p in self._projected_computed_2d().items()
                if vis(el, "Computed")}
        for el, p in proj.items():
            marker(p, el, "Computed", alpha=RESULTS_PT_ALPHA)
        if "P1_tail" in proj and "P2_nose" in proj:
            arrow(proj["P1_tail"], proj["P2_nose"], BODY_ARROW, 2.0,
                  alpha=RESULTS_SEG_ALPHA)
        if "P3_left_wing" in proj and "P4_right_wing" in proj:
            arrow(proj["P3_left_wing"], proj["P4_right_wing"],
                  WING_ARROW, 1.6, alpha=RESULTS_SEG_ALPHA)
        if all(vis(el, "Computed") for el in KEYPOINTS):
            fin_px("Computed", alpha=RESULTS_SEG_ALPHA)

        # Filtered keypoints (FiltCmp) when its grid row is checked.
        fpts = {el: self.point2d(el, FILT) for el in KEYPOINTS
                if self._is_visible(el, "2D", FILT)
                and self.point2d(el, FILT) is not None}
        for el, p in fpts.items():
            marker(p, el, FILT)
        if "P1_tail" in fpts and "P2_nose" in fpts:
            arrow(fpts["P1_tail"], fpts["P2_nose"], BODY_ARROW, 2.0,
                  alpha=RESULTS_SEG_ALPHA)
        if "P3_left_wing" in fpts and "P4_right_wing" in fpts:
            arrow(fpts["P3_left_wing"], fpts["P4_right_wing"], WING_ARROW, 1.6,
                  alpha=RESULTS_SEG_ALPHA)

        # Dotted reference -> reprojection connectors (reference = the solve
        # source when known, else GT).
        src = self._last_solve_source or "GT"
        for el, p in proj.items():
            ref = self.point2d(el, src)
            if ref is not None:
                ax.plot([ref[0], p[0]], [ref[1], p[1]], color=SCN_COMPUTED,
                        lw=0.8, linestyle=":", zorder=1)

        # Red X over each keypoint flagged as an outlier (temporal detections +
        # the single-frame solver's guess), on its measured pixel. This is the
        # Computed result; the results view always shows Computed, so no gate here.
        for el in self._detected_outlier_els():
            q = self.point2d(el, src)
            if q is None:
                q = self.point2d(el, "GT")
            if q is not None:
                self._draw_outlier_x(ax, q)
                ax.annotate("outlier", xy=(q[0], q[1]),
                            xytext=(8, -8), textcoords="offset points",
                            color="#d62728", fontsize=8, fontweight="bold",
                            zorder=6)

        err = self._results2d_error_text()
        if err is not None:
            ax.text(0.01, 0.02, err, transform=ax.transAxes, va="bottom",
                    fontsize=8, family="monospace", color="#222222",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f8f2",
                              edgecolor="#888888", alpha=0.9))
        if not proj:
            ax.text(0.99, 0.02, "no Computed data — press Solve",
                    transform=ax.transAxes, ha="right", fontsize=9,
                    color="#aa3333")
        self._draw_weights_2d(ax)
        if self.show_legends:
            self._draw_legends()

    # ------------------------------------------ Scenario results view (g) #
    def _scenario_error_series(self):
        """Per-frame mean errors across the loaded scenario, or None.

        Returns a dict of aligned arrays over every frame carrying a Computed
        solution: ``frames``, ``e2d_c`` / ``e2d_n`` (px, Computed-vs-GT and the
        Noisy-vs-GT baseline), ``e3d`` (m), the geometric attitude errors
        ``body_angle`` / ``roll`` (deg), and -- for "joint constrained" --
        ``reject`` (bool, the per-frame verdict) plus ``has_verdict`` (True if
        any frame carries a Rejection block at all). Reuses the main.py error
        helpers. None when no scenario is loaded or no frame has been solved yet.
        """
        if self._scenario is None:
            return None
        cols = {k: [] for k in
                ("frames", "e2d_c", "e2d_n", "e3d", "body_angle", "roll",
                 "reject")}
        has_verdict = False
        for i, d in enumerate(self._scenario["docs"]):
            ec = algo.reprojection_errors_px(d, "GT")
            if ec is None:                       # frame not solved -> skip
                continue
            en = algo.pixel_errors_2d(d, "Noisy_GT", "GT")
            e3 = algo.keypoint_errors_3d(d)
            ang = algo.orientation_errors_deg(d)
            rej = d.get("Rejection")
            has_verdict = has_verdict or (rej is not None)
            cols["frames"].append(i)
            cols["e2d_c"].append(ec["mean"])
            cols["e2d_n"].append(en["mean"] if en else np.nan)
            cols["e3d"].append(e3["mean"] if e3 else np.nan)
            cols["body_angle"].append(ang["body_angle"] if ang else np.nan)
            cols["roll"].append(ang["roll"] if ang else np.nan)
            cols["reject"].append(bool(rej.get("reject")) if rej else False)
        if not cols["frames"]:
            return None
        out = {k: np.array(v) for k, v in cols.items()}
        out["has_verdict"] = has_verdict
        # Filtered trajectory errors (after Filter All): computed over EVERY frame
        # carrying a Filtered block -- including the rejected frames the filter
        # fills -- so the overlay shows both the smoothing and the gap-filling.
        if self._scenario.get("filtered"):
            fcol = {k: [] for k in
                    ("frames", "e2d", "e3d", "body_angle", "roll", "pred")}
            for i, d in enumerate(self._scenario["docs"]):
                fb = d.get("Filtered")
                fd = self._filtered_doc(d)
                if fd is None:
                    continue
                e2 = algo.reprojection_errors_px(fd, "GT")
                e3 = algo.keypoint_errors_3d(fd)
                ang = algo.orientation_errors_deg(fd)
                fcol["frames"].append(i)
                fcol["e2d"].append(e2["mean"] if e2 else np.nan)
                fcol["e3d"].append(e3["mean"] if e3 else np.nan)
                fcol["body_angle"].append(ang["body_angle"] if ang else np.nan)
                fcol["roll"].append(ang["roll"] if ang else np.nan)
                fcol["pred"].append(fb["source"] == "predicted")
            if fcol["frames"]:
                out["filtered"] = {k: np.array(v) for k, v in fcol.items()}
        return out

    def _filtered_doc(self, d):
        """A lightweight doc whose Computed is the frame's Filtered solution.

        Lets the shared main.py error helpers (reprojection_errors_px,
        keypoint_errors_3d, orientation_errors_deg) score the filtered keypoints
        against the same GT without touching the real document. None when the
        frame has no Filtered block.
        """
        fb = d.get("Filtered")
        if fb is None:
            return None
        c3, c2 = d["Coordinates_3D"], d["Coordinates_2D"]
        t3, t2 = {}, {}
        for k in aio.KEYPOINTS_3D:
            P = fb["coords_3d"].get(k)
            t3[k] = {"GT": c3[k].get("GT"),
                     "Computed": None if P is None else aio.vec3(P)}
        for k in aio.KEYPOINTS_2D:
            px = fb["coords_2d"].get(k)
            t2[k] = {"GT": c2[k].get("GT"),
                     "Computed": None if px is None else aio.vec2(px)}
        # Carry the gimbal pose so the filtered keypoints can be mapped to the
        # world frame (the 3D-trajectory view's _world_pose); harmless to the
        # error helpers, which ignore it.
        return {"Camera_parameters": d["Camera_parameters"],
                "Coordinates_3D": t3, "Coordinates_2D": t2,
                "Gimbal_pose": d.get("Gimbal_pose")}

    # ----------------------------------- scenario-results interaction #
    def _scn_axes(self):
        return (self._ax_sc2d, self._ax_sc3d, self._ax_scang, self._ax_scroll)

    def _scn_zoom_axes(self):
        """Axes that accept the frame zoom/click for the current view: the
        stacked panels for the scenario views, the single main axes for the
        Prototype Matching view."""
        if self.view == "prototype_match":
            return (self._ax_sc2d,)       # the upper score-vs-frame chart
        if self.view == "trajectory":
            return tuple(self._ax_traj)
        return self._scn_axes()

    def _on_scn_press(self, event):
        """Scenario-results: start a drag/click, or reset on double-click."""
        if self.view not in ("scenario_results", "scenario_dims",
                              "prototype_match", "trajectory") \
                or self._scenario is None:
            return
        if event.inaxes not in self._scn_zoom_axes():
            return
        if event.dblclick:                       # reset to the full default view
            self._scn_xlim = None
            self._scn_press = None
            self.render()
            self.fig.canvas.draw_idle()
            return
        self._scn_press = (event.x, event.xdata, event.inaxes)

    def _on_scn_release(self, event):
        """Scenario-results: short move = go to nearest frame; drag = zoom X."""
        if self._scn_press is None:
            return
        px0, x0, ax0 = self._scn_press
        self._scn_press = None
        if self.view not in ("scenario_results", "scenario_dims",
                             "prototype_match", "trajectory") \
                or self._scenario is None or x0 is None:
            return
        n = self._scenario["n"]
        if abs(event.x - px0) < 5:               # a click: go to nearest frame
            self._frame_idx = int(min(max(round(x0), 0), n - 1))
            self._apply_scenario_frame()
            return
        # a drag: zoom into the swept X (frame) range
        if event.xdata is not None and event.inaxes in self._scn_zoom_axes():
            x1 = event.xdata
        else:                                    # released off-axis: invert pixel
            x1 = ax0.transData.inverted().transform((event.x, event.y))[0]
        lo, hi = sorted((x0, x1))
        if hi - lo < 1.0:                        # too small to be a zoom
            return
        self._scn_xlim = (lo, hi)
        self.render()
        self.fig.canvas.draw_idle()

    def _mark_rejected_frames(self, ax, frames, reject, yvals, label=False):
        """Overlay "joint constrained" rejected frames on a scenario subplot.

        A translucent red vertical band marks each rejected frame (so an error
        peak sitting under a band is a peak that was rejected), with red X
        markers on the plotted series at those frames for a precise read.
        """
        idx = np.where(reject)[0] if reject is not None else np.array([], int)
        if idx.size == 0:
            return
        for f in frames[idx]:
            ax.axvspan(f - 0.5, f + 0.5, color="#d62728", alpha=0.12, zorder=0)
        ax.plot(frames[idx], np.asarray(yvals, float)[idx], linestyle="none",
                marker="x", markersize=7, markeredgewidth=1.6, color="#d62728",
                zorder=5, label=("rejected" if label else None))

    @staticmethod
    def _scn_fit_ylim(ax, series, xlim=None):
        """Y-limits of a scenario error panel that keep the bulk readable.

        ``series`` is a list of ``(frames, values, colour)`` for the curves
        drawn on ``ax``; ``xlim`` restricts the fit to the visible frame range.
        Plain min/max autoscaling lets a few spikes (typically the Kalman
        filter's start-up transient: TEST4 Filtered 3D error 2.7 m vs a bulk
        <= 0.4 m) flatten every curve into a line. Here values above
        ``SCN_YCLIP_RATIO`` x the ``SCN_YCLIP_PCT``-th percentile are left out
        of the range and drawn as ▲ markers on the top edge, with a note giving
        their count and maximum. A short window (e.g. a drag-zoom onto a spike)
        has its spike at the percentile, so nothing is clipped there.
        """
        prepared = []
        for x, y, colour in series:
            x = np.asarray(x, float)
            y = np.asarray(y, float)
            m = np.isfinite(y)
            if xlim is not None:
                m &= (x >= xlim[0]) & (x <= xlim[1])
            prepared.append((x[m], y[m], colour))
        vals = np.concatenate([y for _x, y, _c in prepared]) if prepared \
            else np.array([])
        if vals.size == 0:
            return
        ref = float(np.percentile(vals, SCN_YCLIP_PCT))
        cap = SCN_YCLIP_RATIO * ref if ref > 0.0 else np.inf
        lo, hi = float(vals.min()), float(vals[vals <= cap].max())
        pad = 0.05 * ((hi - lo) or abs(hi) or 1.0)
        top = hi + pad
        ax.set_ylim(lo - pad, top)
        off = vals > top
        if not off.any():
            return
        for x, y, colour in prepared:
            k = y > top
            if k.any():
                ax.plot(x[k], np.full(int(k.sum()), top), linestyle="none",
                        marker="^", markersize=6, color=colour, clip_on=False,
                        zorder=6)
        ax.text(0.005, 0.96, f"▲ {int(off.sum())} off-scale "
                f"(max {float(vals.max()):.3g})", transform=ax.transAxes,
                ha="left", va="top", fontsize=8, color="#555555", zorder=7,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none",
                          alpha=0.7))

    def _render_scenario_results(self):
        """Error over the whole scenario in four stacked panels: 2D (Computed-vs-
        GT and the Noisy-vs-GT baseline, px), 3D (Computed-vs-GT, m), body-axis
        angle (yaw+pitch, deg) and roll (deg). Every panel uses the same
        variant colours (Noisy orange, Computed blue, Filtered dashed cyan).
        "joint constrained" rejected frames are shaded red across all panels.
        Each panel's Y-range fits the bulk of its curves; isolated spikes far
        above it are drawn as off-scale markers (``_scn_fit_ylim``)."""
        ax2d, ax3d = self._ax_sc2d, self._ax_sc3d
        axang, axroll = self._ax_scang, self._ax_scroll
        x, _, w, _ = AXES_RECT                      # four-panel stack
        ax2d.set_position([x, 0.71, w, 0.20])
        ax3d.set_position([x, 0.50, w, 0.17])
        axang.set_position([x, 0.29, w, 0.17])
        axroll.set_position([x, 0.08, w, 0.17])
        for a in (ax2d, ax3d, axang, axroll):
            a.clear()
            a.set_visible(True)

        s = self._scenario_error_series()
        if s is None:
            ax3d.set_visible(False)
            axang.set_visible(False)
            axroll.set_visible(False)
            ax2d.set_axis_off()
            msg = ("Load a scenario (Load Scenario)" if self._scenario is None
                   else "Press Solve Full to compute the scenario")
            ax2d.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12,
                      color="#555555", transform=ax2d.transAxes)
            return

        # Without 3D GT the 3D / body-angle / roll panels cannot be scored, so
        # only the 2D reprojection panel is shown. It keeps its normal top-slot
        # 1/4 height (set above) -- identical to the with-GT panel, so the two can
        # be compared visually -- with the lower three-quarters left empty.
        has_gt = self._scenario.get("has_3d_gt", True)
        if not has_gt:
            for a in (ax3d, axang, axroll):
                a.set_visible(False)
        axes_on = [ax2d] + ([ax3d, axang, axroll] if has_gt else [])

        frames = s["frames"]
        # The N_GT / Cmp / Filt grid rows gate their aggregate curves; toggling a
        # row shows/hides it.
        show_n = self._variant_curve_visible("Noisy_GT")
        show_c = self._variant_curve_visible("Computed")
        show_f = self._variant_curve_visible(FILT)

        if show_n:
            ax2d.plot(frames, s["e2d_n"], color=SCN_NOISY, lw=1.4,
                      label="Noisy_GT → GT (baseline)")
        if show_c:
            ax2d.plot(frames, s["e2d_c"], color=SCN_COMPUTED, lw=1.6,
                      label="Computed → GT")
            self._mark_rejected_frames(ax2d, frames, s["reject"], s["e2d_c"],
                                       label=True)
        if show_f:
            self._plot_filtered_series(ax2d, s, "e2d")
        ax2d.set_ylabel("2D error (px)")
        ax2d.set_title("Scenario results — mean error per frame   "
                       "(drag: zoom · click: go to frame · double-click: reset)",
                       fontsize=10)
        ax2d.grid(True, linestyle=":", alpha=0.4)
        self._legend_if_labeled(ax2d)
        ax2d.tick_params(labelbottom=False)     # matches the with-GT 2D panel

        if has_gt:
            if show_c:
                ax3d.plot(frames, s["e3d"], color=SCN_COMPUTED, lw=1.6,
                          label="Computed → GT")
                self._mark_rejected_frames(ax3d, frames, s["reject"], s["e3d"],
                                           label=True)
            if show_f:
                self._plot_filtered_series(ax3d, s, "e3d")
            ax3d.set_ylabel("3D error (m)")
            ax3d.grid(True, linestyle=":", alpha=0.4)
            self._legend_if_labeled(ax3d)
            ax3d.tick_params(labelbottom=False)

            # Body-axis angle (yaw+pitch) panel.
            if show_c:
                axang.plot(frames, s["body_angle"], color=SCN_COMPUTED, lw=1.6,
                           label="Computed → GT")
                self._mark_rejected_frames(axang, frames, s["reject"],
                                           s["body_angle"], label=True)
            if show_f:
                self._plot_filtered_series(axang, s, "body_angle")
            axang.set_ylabel("body angle err (°)")
            axang.grid(True, linestyle=":", alpha=0.4)
            self._legend_if_labeled(axang)
            axang.tick_params(labelbottom=False)

            # Roll panel (separate, since roll and body-pointing errors differ in
            # scale and in how the filter behaves on each).
            if show_c:
                axroll.plot(frames, s["roll"], color=SCN_COMPUTED, lw=1.6,
                            label="Computed → GT")
                self._mark_rejected_frames(axroll, frames, s["reject"], s["roll"],
                                           label=True)
            if show_f:
                self._plot_filtered_series(axroll, s, "roll")
            axroll.set_ylabel("roll err (°)")
            axroll.set_xlabel("frame")
            axroll.grid(True, linestyle=":", alpha=0.4)
            self._legend_if_labeled(axroll)

        # (All aggregate statistics -- means, beats-noise and the who-wins
        # tallies -- now live in the dedicated "Scenario: Report" view, which
        # keeps these plots uncluttered.)

        # Current-frame marker (click selects it) across the shown panels.
        for a in axes_on:
            a.axvline(self._frame_idx, color="black", lw=1.0, ls="--",
                      alpha=0.6, zorder=4)

        # Fit each panel's Y to the shown curves (robust to a few spikes; see
        # _scn_fit_ylim), within the drag-zoom X range when one is set.
        xlim = self._scn_xlim
        if xlim is not None:
            for a in axes_on:
                a.set_xlim(*xlim)
        f = s.get("filtered") if show_f else None
        for a, kc, kf, extra in (
                (ax2d, "e2d_c", "e2d",
                 [(frames, s["e2d_n"], SCN_NOISY)] if show_n else []),
                (ax3d, "e3d", "e3d", []),
                (axang, "body_angle", "body_angle", []),
                (axroll, "roll", "roll", [])):
            if a not in axes_on:
                continue
            series = list(extra)
            if show_c:
                series.append((frames, s[kc], SCN_COMPUTED))
            if f:
                series.append((f["frames"], f[kf], SCN_FILTERED))
            self._scn_fit_ylim(a, series, xlim)

    def _plot_filtered_series(self, ax, s, key):
        """Overlay the Filtered-vs-GT error for ``key`` on a scenario subplot.

        Plotted on the filter's own frame axis (which includes the filled
        rejected frames) as a dashed ``SCN_FILTERED`` line -- the same in every
        panel -- with hollow markers on the predicted frames, so the
        gap-filling is visible against the Computed line.
        """
        f = s.get("filtered")
        if not f:
            return
        ff, fy = f["frames"], f[key]
        ax.plot(ff, fy, color=SCN_FILTERED, lw=1.6, ls="--",
                label="Filtered → GT")
        pred = f["pred"]
        if pred.any():
            ax.plot(ff[pred], fy[pred], linestyle="none", marker="o",
                    markersize=5, markerfacecolor="none",
                    markeredgecolor=SCN_FILTERED, markeredgewidth=1.4,
                    label="filtered (predicted)")

    # ----------------------------------- scenario dimensions results #
    def _scenario_dims_series(self):
        """Per-frame dimension *values* (BodyLength, WingsSpan, Alpha/cross) of
        the Computed and Filtered reconstructions plus the GT reference, or None.

        Reuses ``main.aircraft_stats`` for the geometry of each variant; the
        filtered geometry comes from the ``doc["Filtered"]`` keypoints (via
        ``_filtered_doc``). ``bl_*`` = body length (m), ``ws_*`` = wing span (m),
        ``al_*`` = cross/alpha (0..1, tail..nose), with ``_c`` = Computed, ``_f``
        = Filtered and ``_gt`` = GT. NaN where a variant has no geometry for that
        frame (e.g. a rejected frame has no Computed). Per-frame errors are
        derived from these values by the report (abs value - GT).
        """
        if self._scenario is None:
            return None
        filtered = bool(self._scenario.get("filtered"))
        cols = {k: [] for k in ("frames", "bl_c", "bl_f", "bl_gt",
                                "ws_c", "ws_f", "ws_gt",
                                "al_c", "al_f", "al_gt", "reject")}

        has_gt = self._scenario.get("has_3d_gt", True)
        dims_ref = self._scenario.get("dims_ref")

        def _val(stat, key):
            return stat[key] if (stat is not None and key in stat) else np.nan

        def _gtval(stat, key):
            """GT dimension from the 3D-GT aircraft, else the external dims_ref."""
            if stat is not None and key in stat:
                return stat[key]
            if dims_ref is not None and key in dims_ref:
                return float(dims_ref[key])
            return np.nan

        for i, d in enumerate(self._scenario["docs"]):
            gt = algo.aircraft_stats(d, "GT")
            co = algo.aircraft_stats(d, "Computed")
            if has_gt:
                if gt is None or "wing_span" not in gt:   # need the full GT aircraft
                    continue
            elif co is None:                              # no 3D GT: gate on Computed
                continue
            fo = None
            if filtered:
                fd = self._filtered_doc(d)
                fo = algo.aircraft_stats(fd, "Computed") if fd else None
            cols["frames"].append(i)
            cols["bl_c"].append(_val(co, "body_len"))
            cols["bl_f"].append(_val(fo, "body_len"))
            cols["bl_gt"].append(_gtval(gt, "body_len"))
            cols["ws_c"].append(_val(co, "wing_span"))
            cols["ws_f"].append(_val(fo, "wing_span"))
            cols["ws_gt"].append(_gtval(gt, "wing_span"))
            cols["al_c"].append(_val(co, "cross"))
            cols["al_f"].append(_val(fo, "cross"))
            cols["al_gt"].append(_gtval(gt, "cross"))
            rej = d.get("Rejection")
            cols["reject"].append(bool(rej.get("reject")) if rej else False)
        if not cols["frames"]:
            return None
        out = {k: np.array(v) for k, v in cols.items()}
        out["filtered"] = filtered
        return out

    def _render_scenario_dims(self):
        """Dimension *values* over the scenario: BodyLength (m), WingsSpan (m)
        and Alpha/cross (0..1) per frame. Each panel shows the Computed and
        Filtered predictions scattered around a horizontal GT reference line, so
        the spread (and how the filter tightens it) is read directly rather than
        as an error. Mean-error statistics live in "Scenario: Report"."""
        axbl, axws, axal = self._ax_sc2d, self._ax_sc3d, self._ax_scang
        x, _, w, _ = AXES_RECT                      # three-panel stack
        axbl.set_position([x, 0.67, w, 0.26])
        axws.set_position([x, 0.37, w, 0.20])
        axal.set_position([x, 0.07, w, 0.20])
        for a in (axbl, axws, axal):
            a.clear()
            a.set_visible(True)

        s = self._scenario_dims_series()
        if s is None:
            axws.set_visible(False)
            axal.set_visible(False)
            axbl.set_axis_off()
            msg = ("Load a scenario (Load Scenario)" if self._scenario is None
                   else "Press Solve Full to compute the scenario")
            axbl.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12,
                      color="#555555", transform=axbl.transAxes)
            return

        frames = s["frames"]
        # Cmp / Filt grid rows gate their predicted-value curves here too.
        show_c = self._variant_curve_visible("Computed")
        show_f = self._variant_curve_visible(FILT)
        panels = [(axbl, "bl_c", "bl_f", "bl_gt", "BodyLength (m)", "{:.2f}"),
                  (axws, "ws_c", "ws_f", "ws_gt", "WingsSpan (m)", "{:.2f}"),
                  (axal, "al_c", "al_f", "al_gt", "Alpha/cross", "{:.3f}")]
        for ax, kc, kf, kg, ylabel, fmt in panels:
            gt_mean = np.nanmean(s[kg]) if np.any(np.isfinite(s[kg])) else np.nan
            if show_c:
                ax.plot(frames, s[kc], color=SCN_COMPUTED, lw=1.2,
                        label="Computed")
                self._mark_rejected_frames(ax, frames, s["reject"], s[kc])
            if s["filtered"] and show_f:
                ax.plot(frames, s[kf], color=SCN_FILTERED, lw=1.2, ls="--",
                        label="Filtered")
            if np.isfinite(gt_mean):                 # horizontal GT reference
                ax.axhline(gt_mean, color=SCN_GT, lw=1.6,
                           label="GT " + fmt.format(gt_mean))
            ax.set_ylabel(ylabel)
            ax.grid(True, linestyle=":", alpha=0.4)
            self._legend_if_labeled(ax)
        axbl.set_title("Scenario dimensions — predicted value per frame vs GT   "
                       "(drag: zoom · click: go to frame · double-click: reset)",
                       fontsize=10)
        axbl.tick_params(labelbottom=False)
        axws.tick_params(labelbottom=False)
        axal.set_xlabel("frame")

        # Current-frame marker + shared x-zoom (reuses the scenario-results zoom).
        for a in (axbl, axws, axal):
            a.axvline(self._frame_idx, color="black", lw=1.0, ls="--",
                      alpha=0.6, zorder=4)
        if self._scn_xlim is not None:
            lo, hi = self._scn_xlim
            m = (frames >= lo) & (frames <= hi)
            for ax, kc, kf, kg, _ylabel, _fmt in panels:
                ax.set_xlim(lo, hi)
                series = [s[kc], s[kg]] + ([s[kf]] if s["filtered"] else [])
                vals = np.concatenate([np.asarray(sr, float)[m] for sr in series]) \
                    if m.any() else np.array([])
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    pad = 0.05 * (float(vals.max() - vals.min()) or 1.0)
                    ax.set_ylim(vals.min() - pad, vals.max() + pad)

    # ----------------------------------- 3D-trajectory values over frames #
    def _world_pose(self, doc, variant):
        """(centre xyz, ypr deg) of a variant's aircraft in the world ENU frame,
        or None.

        The reconstruction lives in the *camera* frame, which re-points every
        frame to track the aircraft at ``centre + lock-delta`` (see
        [[gimbal-stabilizer-filter]]). Reading the raw camera-frame centre
        therefore shows the lock-delta as X/Y jitter, not the true flight path.
        Left-multiplying the camera-frame pose by the frame's gimbal
        camera->world rotation (``ru.stabilizer_rotation`` from ``Gimbal_pose``)
        removes the re-pointing and yields the true world position; the body
        rotation is mapped the same way and decoded to yaw/pitch/roll. Yaw is
        negated to match the dataset's clockwise-from-North convention (pitch and
        roll already agree -- validated against the generator's trajectory).

        When the frame carries no ``Gimbal_pose`` (e.g. a scenario without the
        gimbal file) the raw camera-frame values are returned unchanged.
        """
        st = algo.aircraft_stats(doc, variant)
        if st is None or "ypr" not in st:          # need the full aircraft
            return None
        gp = doc.get("Gimbal_pose")
        if gp is None:
            return np.asarray(st["xyz"], float), np.asarray(st["ypr"], float)
        R = ru.stabilizer_rotation(gp["azimute"], gp["altitude"],
                                   gp.get("roll", 0.0))
        centre = R @ st["xyz"]
        yaw, pitch, roll = ru.ypr_from_rotation(R @ st["R"])
        return centre, np.degrees([-yaw, pitch, roll])

    def _trajectory_series(self):
        """Per-frame absolute trajectory *values* across the loaded scenario, or
        None.

        Aligned arrays over every frame carrying a full GT aircraft: position
        ``x_*`` / ``y_*`` / ``z_*`` (m, aircraft centre in the world ENU frame:
        X=East, Y=North, Z=Up), attitude ``yaw_*`` / ``pitch_*`` / ``roll_*``
        (deg) and ``rng_*`` (m), with ``_c`` = Computed, ``_gt`` = GT and ``_f``
        = Filtered. NaN where a variant has no geometry for that frame.
        ``reject`` is the per-frame "joint constrained" verdict. Positions and
        attitudes are mapped to the world frame by ``_world_pose`` (the raw
        camera frame re-points every frame, so it does not show a flight path);
        range is each variant's camera-to-aircraft distance ``|centre|`` (so
        Computed/Filtered carry a real error, unlike the Range_meters anchor).
        The filtered geometry comes from ``_filtered_doc``. None when no scenario
        is loaded or no frame has a full GT aircraft.
        """
        if self._scenario is None:
            return None
        filtered = bool(self._scenario.get("filtered"))
        keys = ("frames",
                "x_c", "y_c", "z_c", "x_gt", "y_gt", "z_gt", "x_f", "y_f", "z_f",
                "yaw_c", "pitch_c", "roll_c", "yaw_gt", "pitch_gt", "roll_gt",
                "yaw_f", "pitch_f", "roll_f", "rng_c", "rng_gt", "rng_f",
                "reject")
        cols = {k: [] for k in keys}

        def _put(name, pose):
            centre, ypr = pose if pose is not None else (None, None)
            cols[f"x_{name}"].append(float(centre[0]) if pose else np.nan)
            cols[f"y_{name}"].append(float(centre[1]) if pose else np.nan)
            cols[f"z_{name}"].append(float(centre[2]) if pose else np.nan)
            cols[f"yaw_{name}"].append(float(ypr[0]) if pose else np.nan)
            cols[f"pitch_{name}"].append(float(ypr[1]) if pose else np.nan)
            cols[f"roll_{name}"].append(float(ypr[2]) if pose else np.nan)
            # Range = camera-to-aircraft distance = |centre| (the camera sits at
            # the world-frame origin). Each variant's own reconstructed centre, so
            # Computed/Filtered carry a real range error -- unlike the
            # Range_meters block, whose Computed slot is the solver's unestimated
            # input anchor (== GT, 0 error).
            cols[f"rng_{name}"].append(
                float(np.linalg.norm(centre)) if pose else np.nan)

        has_gt = self._scenario.get("has_3d_gt", True)
        for i, d in enumerate(self._scenario["docs"]):
            gt = self._world_pose(d, "GT")
            co = self._world_pose(d, "Computed")
            if has_gt:
                if gt is None:                     # need the full GT aircraft
                    continue
            elif co is None:                       # no 3D GT: gate on Computed
                continue
            cols["frames"].append(i)
            _put("gt", gt)                         # None -> all-NaN GT columns
            _put("c", co)
            fo = None
            if filtered:
                fd = self._filtered_doc(d)
                fo = self._world_pose(fd, "Computed") if fd else None
            _put("f", fo)
            rej = d.get("Rejection")
            cols["reject"].append(bool(rej.get("reject")) if rej else False)
        if not cols["frames"]:
            return None
        out = {k: np.array(v) for k, v in cols.items()}
        out["filtered"] = filtered
        return out

    @staticmethod
    def _ang_diff(a, b):
        """Signed (a - b) for angle series, wrapped to (-180, 180] degrees so the
        yaw heading wrap does not show as a spurious ±360° spike."""
        return (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 \
            - 180.0

    def _render_trajectory(self):
        """Trajectory over the scenario in seven stacked panels: X, Y, Z (m),
        Yaw, Pitch, Roll (deg) and Range (m) per frame, in the world ENU frame.

        Two modes, toggled with the Space key (``self._traj_diff``):

        * absolute (default) -- each panel overlays the GT reference (dark grey),
          the Computed reconstruction (blue) and -- after Filter All -- the
          Filtered trajectory (dashed cyan), so the flight path is read directly
          against ground truth.
        * difference -- each panel plots the GT-relative errors ``GT − Computed``
          (blue) and ``GT − Filtered`` (dashed cyan) about a zero GT line, so the
          residuals are read directly (angle panels wrap to ±180°).

        Rejected frames are shaded red; shares the scenario zoom / click-to-frame
        interaction."""
        axes = self._ax_traj
        x, _, w, _ = AXES_RECT
        top, bot, gap = 0.93, 0.07, 0.008        # seven-panel stack
        h = (top - bot - gap * (len(axes) - 1)) / len(axes)
        for k, a in enumerate(axes):
            a.set_position([x, top - h - k * (h + gap), w, h])
            a.clear()
            a.set_visible(True)

        s = self._trajectory_series()
        if s is None:
            for a in axes[1:]:
                a.set_visible(False)
            axes[0].set_axis_off()
            msg = ("Load a scenario (Load Scenario)" if self._scenario is None
                   else "Press Solve Full to compute the scenario")
            axes[0].text(0.5, 0.5, msg, ha="center", va="center", fontsize=12,
                         color="#555555", transform=axes[0].transAxes)
            return

        frames = s["frames"]
        diff = self._traj_diff
        show_c = self._variant_curve_visible("Computed")
        show_f = self._variant_curve_visible(FILT)
        has_f = s["filtered"] and show_f
        # (computed key, filtered key, GT key, ylabel, is_angle)
        panels = [
            ("x_c", "x_f", "x_gt", "X East (m)", False),
            ("y_c", "y_f", "y_gt", "Y North (m)", False),
            ("z_c", "z_f", "z_gt", "Z Up (m)", False),
            ("yaw_c", "yaw_f", "yaw_gt", "Yaw (°)", True),
            ("pitch_c", "pitch_f", "pitch_gt", "Pitch (°)", True),
            ("roll_c", "roll_f", "roll_gt", "Roll (°)", True),
            ("rng_c", "rng_f", "rng_gt", "Range (m)", False),
        ]
        xlim = self._scn_xlim
        for ax, (kc, kf, kg, ylabel, is_angle) in zip(axes, panels):
            fit = []                              # series driving the Y-fit
            if diff:
                sub = self._ang_diff if is_angle else \
                    (lambda a, b: np.asarray(a, float) - np.asarray(b, float))
                ax.axhline(0.0, color=SCN_GT, lw=1.2, label="GT")
                if show_c:
                    dc = sub(s[kg], s[kc])
                    ax.plot(frames, dc, color=SCN_COMPUTED, lw=1.2,
                            label="GT − Computed")
                    self._mark_rejected_frames(ax, frames, s["reject"], dc)
                    fit.append(dc)
                if has_f:
                    df = sub(s[kg], s[kf])
                    ax.plot(frames, df, color=SCN_FILTERED, lw=1.2, ls="--",
                            label="GT − Filtered")
                    fit.append(df)
                fit.append(np.zeros_like(frames, float))
                ax.set_ylabel("Δ " + ylabel)
            else:
                ax.plot(frames, s[kg], color=SCN_GT, lw=1.6, label="GT")
                fit.append(s[kg])
                if show_c:
                    ax.plot(frames, s[kc], color=SCN_COMPUTED, lw=1.2,
                            label="Computed")
                    self._mark_rejected_frames(ax, frames, s["reject"], s[kc])
                    fit.append(s[kc])
                if has_f:
                    ax.plot(frames, s[kf], color=SCN_FILTERED, lw=1.2, ls="--",
                            label="Filtered")
                    fit.append(s[kf])
                ax.set_ylabel(ylabel)
            ax.grid(True, linestyle=":", alpha=0.4)
            self._legend_if_labeled(ax)
            ax.axvline(self._frame_idx, color="black", lw=1.0, ls="--",
                       alpha=0.6, zorder=4)
            ax._traj_fit = fit                    # stash for the x-zoom refit
        mode = "GT − Computed / GT − Filtered" if diff else "value per frame vs GT"
        axes[0].set_title(
            f"3D trajectory (world ENU) — {mode}   "
            "(Space: toggle diff · drag: zoom · click: frame · dbl-click: reset)",
            fontsize=10)
        for a in axes[:-1]:
            a.tick_params(labelbottom=False)
        axes[-1].set_xlabel("frame")

        # Honor the shared x-zoom and refit each panel's Y over the visible range.
        if xlim is not None:
            lo, hi = xlim
            m = (frames >= lo) & (frames <= hi)
            for ax in axes:
                ax.set_xlim(lo, hi)
                vals = np.concatenate([np.asarray(sr, float)[m]
                                       for sr in ax._traj_fit]) if m.any() \
                    else np.array([])
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    pad = 0.05 * (float(vals.max() - vals.min()) or 1.0)
                    ax.set_ylim(vals.min() - pad, vals.max() + pad)

    def _scenario_report_lines(self):
        """Build the Scenario: Report text (list of lines), or None.

        Gathers every aggregate statistic that used to be boxed on the Scenario
        results / Dimensions plots: per-frame error means (2D/3D/attitude), the
        noisy baseline and beats-noise tallies, the filtered-trajectory means,
        the two "who wins" tallies (2D closest-to-GT among noisy/filt/comp, and
        3D comp-vs-filt), and the per-dimension mean errors.
        """
        s = self._scenario_error_series()
        if s is None:
            return None
        has_gt = self._scenario.get("has_3d_gt", True)
        dims_ref = self._scenario.get("dims_ref")
        frames = s["frames"]
        n = len(frames)
        beat = int(np.sum(s["e2d_c"] < s["e2d_n"]))     # computed beats noise
        rows = [
            "RECONSTRUCTION ERROR  (Computed vs GT)",
            f"  frames solved : {n}",
            f"  2D computed   : {np.nanmean(s['e2d_c']):7.2f} px (mean)",
            f"  2D noisy base : {np.nanmean(s['e2d_n']):7.2f} px (mean)",
            f"  2D beats noise: {beat}/{n} frames",
        ]
        if has_gt:   # the 3D-scored metrics need 3D ground truth
            rows += [
                f"  3D computed   : {np.nanmean(s['e3d']):7.3f} m  (mean)",
                f"  body angle    : {np.nanmean(s['body_angle']):7.2f} °  (mean)",
                f"  roll          : {np.nanmean(s['roll']):7.2f} °  (mean)",
            ]
        if s.get("has_verdict"):
            rej_n = int(np.sum(s["reject"]))
            rows.append(f"  rejected      : {rej_n}/{n} frames")

        f = s.get("filtered")
        if f is not None:
            fmap2 = dict(zip(f["frames"], f["e2d"]))
            fmap3 = dict(zip(f["frames"], f["e3d"]))
            fe2 = np.array([fmap2.get(int(fr), np.nan) for fr in frames])
            fe3 = np.array([fmap3.get(int(fr), np.nan) for fr in frames])
            beat_fn = int(np.sum(fe2 < s["e2d_n"]))     # filtered beats noise
            beat_fc = int(np.sum(fe2 < s["e2d_c"]))     # filtered beats Computed
            rows += [
                "",
                "FILTERED TRAJECTORY  (Filtered vs GT)",
                f"  2D filtered   : {np.nanmean(f['e2d']):7.2f} px (mean)",
            ]
            if has_gt:
                rows.append(f"  3D filtered   : {np.nanmean(f['e3d']):7.3f} m  (mean)")
            rows += [
                f"  2D filt<noise : {beat_fn}/{n} frames",
                f"  2D filt<comp  : {beat_fc}/{n} frames",
            ]
            if has_gt:
                beat_fc3 = int(np.sum(fe3 < s["e3d"]))  # filtered beats Computed 3D
                rows.append(f"  3D filt<comp  : {beat_fc3}/{n} frames")
            # Who wins 2D: smallest 2D error among noisy / filtered / computed
            # (percentages over frames where all three are defined, sum 100%).
            stack = np.vstack([s["e2d_n"], fe2, s["e2d_c"]])
            valid = np.all(np.isfinite(stack), axis=0)
            nv = int(valid.sum())
            if nv:
                win = np.argmin(stack[:, valid], axis=0)
                pct = [100.0 * int(np.sum(win == i)) / nv for i in range(3)]
                rows += [
                    "",
                    f"WHO WINS 2D  (closest to GT, n={nv})",
                    f"  noisy wins    : {pct[0]:5.1f}%",
                    f"  filt  wins    : {pct[1]:5.1f}%",
                    f"  comp  wins    : {pct[2]:5.1f}%",
                ]
            # Who wins 3D: comp vs filt (Noisy_GT carries no 3D keypoints, so
            # there is no noisy 3D baseline -- a two-way tally, sums 100%).
            stack3 = np.vstack([s["e3d"], fe3])
            valid3 = np.all(np.isfinite(stack3), axis=0)
            nv3 = int(valid3.sum())
            if nv3:
                win3 = np.argmin(stack3[:, valid3], axis=0)
                pc = 100.0 * int(np.sum(win3 == 0)) / nv3
                pf = 100.0 * int(np.sum(win3 == 1)) / nv3
                rows += [
                    "",
                    f"WHO WINS 3D  (closest to GT, n={nv3})",
                    f"  comp  wins    : {pc:5.1f}%",
                    f"  filt  wins    : {pf:5.1f}%",
                ]

        sd = self._scenario_dims_series()
        if sd is not None and (has_gt or dims_ref is not None):
            def _derr(vk, gk):
                e = np.abs(sd[vk] - sd[gk])
                return np.nanmean(e) if np.any(np.isfinite(e)) else np.nan
            rows += [
                "",
                "DIMENSION ERROR  (mean |value - GT|)",
                "             Computed  Filtered",
            ]
            dims = [("BodyLength", "bl_c", "bl_f", "bl_gt", "m"),
                    ("WingsSpan ", "ws_c", "ws_f", "ws_gt", "m"),
                    ("Alpha     ", "al_c", "al_f", "al_gt", "")]
            for name, kc, kf, kg, unit in dims:
                fv = f"{_derr(kf, kg):8.3f}" if sd["filtered"] else "     —  "
                rows.append(f"  {name}: {_derr(kc, kg):8.3f}  {fv}  {unit}")

        pm, _ = self._prototype_match_data()
        if pm is not None:
            labels = pm["out"]["labels"]
            nlab = len(labels)
            src = "Filtered" if pm["show_f"] else "Computed"
            rows += ["", f"PROTOTYPE MATCH  ({src}, {pm['params']['error_mode']}, "
                     f"{pm['params']['aggregation']}, n={nlab})"]
            order = [p["name"] for p in pm["protos"]]
            if "UNKNOWN" in labels:
                order.append("UNKNOWN")
            for name in order:
                c = labels.count(name)
                rows.append(f"  {name:<12s}: {100.0 * c / nlab:5.1f}%  "
                            f"({c}/{nlab})")
            none_c = labels.count(None)
            if none_c:
                rows.append(f"  {'(no match)':<12s}: "
                            f"{100.0 * none_c / nlab:5.1f}%  ({none_c}/{nlab})")

        rows += self._outlier_report_lines()
        return rows

    def _outlier_report_lines(self):
        """Report lines tallying injected vs detected 2D outliers, or [].

        Injected counts come from doc["Outlier_2D"] (we generate them, so they are
        known ground truth). Detection comes from the solver's per-frame best-guess
        Rejection["outlier_idx"] (one keypoint per frame, set by any outlier_mode
        but 'off' once a frame is inconsistent). A flagged keypoint that was really
        injected is a correct detection; any other flag is a false positive.
        """
        docs = (self._scenario or {}).get("docs")
        if not docs:
            return []
        # Detections: the causal temporal detector when it flagged anything
        # (reliable, per keypoint), else the single-frame solver's best guess
        # (Rejection.outlier_idx). Test for a NON-EMPTY flag, not just the key's
        # presence: the pipeline now always writes Temporal_outliers_2D (as [] when
        # multi-frame detection is off), so keying on presence would always pick the
        # temporal branch and hide the single-frame outlier_mode results.
        temporal = any(d.get("Temporal_outliers_2D") for d in docs)
        inj_kpts = inj_frames = 0
        detected = correct = false_pos = 0
        have_verdict = False
        for d in docs:
            injected = set(d.get("Outlier_2D") or [])
            inj_kpts += len(injected)
            inj_frames += 1 if injected else 0
            if temporal:
                have_verdict = True
                det = set(d.get("Temporal_outliers_2D") or [])
            else:
                rej = d.get("Rejection")
                if rej is None:
                    continue
                have_verdict = True
                oi = rej.get("outlier_idx")
                det = ({ELEMENT_2D[KEYPOINTS[oi]]} if oi is not None
                       and 0 <= oi < len(KEYPOINTS) else set())
            detected += len(det)
            correct += len(det & injected)
            false_pos += len(det - injected)
        if inj_kpts == 0 and not have_verdict:
            return []
        how = "temporal" if temporal else "single-frame"
        lines = ["", f"OUTLIERS  (injected vs detected, {how})",
                 f"  injected      : {inj_kpts} kpts in {inj_frames} frames"]
        if have_verdict:
            rec = 100.0 * correct / inj_kpts if inj_kpts else 0.0
            lines += [
                f"  detected      : {detected} kpts flagged",
                f"  correct       : {correct}  (recall {rec:.0f}%)",
                f"  false detect  : {false_pos}  (flagged a good keypoint)",
                f"  missed        : {inj_kpts - correct}  (injected, not caught)",
            ]
        else:
            lines.append("  (solve the scenario for detection stats)")
        return lines

    def _render_scenario_report(self):
        """Text-only summary view: all scenario aggregate statistics in one
        place (moved off the Scenario results / Dimensions plots)."""
        ax = self.ax
        ax.clear()
        ax.set_axis_off()
        rows = self._scenario_report_lines()
        if rows is None:
            msg = ("Load a scenario (Load Scenario)" if self._scenario is None
                   else "Press Solve Full to compute the scenario")
            ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12,
                    color="#555555", transform=ax.transAxes)
            return
        ax.text(0.02, 0.98, "\n".join(rows), transform=ax.transAxes,
                va="top", ha="left", fontsize=11, family="monospace",
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f8f2",
                          edgecolor="#888888", alpha=0.95))

    def _prototype_colors(self):
        """Stable colour per prototype, keyed by its order in the Prototype dialog.

        The colour index follows each prototype's position in ``self._prototypes``
        (not whether it is currently checked), so unchecking some prototypes leaves
        the rest on their original colours across the charts. UNKNOWN is always a
        fixed grey.
        """
        palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
        colors, idx = {}, 0
        for r in self._prototypes:
            name = r.get("name")
            if name == "UNKNOWN":
                continue
            colors[name] = palette[idx % len(palette)] if palette else "#1f77b4"
            idx += 1
        colors["UNKNOWN"] = "#777777"
        return colors

    def _prototype_match_data(self):
        """Compute the prototype-match result for the current scenario.

        Shared by the Prototype Matching view and the Scenario: Report tally.
        Returns ``(data, None)`` on success -- ``data`` holds ``results`` (per-frame
        geometry), ``protos`` (the use-enabled prototypes), ``out``
        (``pbm.match_sequence`` output), ``show_f`` and the effective ``params`` --
        or ``(None, message)`` when there is nothing to classify yet.
        """
        if self._scenario is None:
            return None, "Load a scenario (Load Scenario)"
        protos = [{"name": r["name"], "L1": r["body_length"],
                   "L2": r["wing_span"], "alpha": r["alpha"]}
                  for r in self._prototypes
                  if r.get("use") and r.get("name") != "UNKNOWN"
                  and r.get("body_length") is not None]
        if not self._prototypes_enabled or not protos:
            return None, "Enable prototypes in the Prototype Dialog"
        s = self._scenario_dims_series()
        if s is None or not np.any(np.isfinite(s["bl_c"])):
            return None, "Press Solve Full to compute the scenario"

        # Per frame choose Filtered geometry when available+shown, else Computed.
        show_f = s["filtered"] and self._variant_curve_visible(FILT)
        results = []
        for i in range(len(s["frames"])):
            bl, ws, al = s["bl_c"][i], s["ws_c"][i], s["al_c"][i]
            if show_f:
                bf, wf, af = s["bl_f"][i], s["ws_f"][i], s["al_f"][i]
                if np.isfinite(bf) and np.isfinite(wf) and np.isfinite(af):
                    bl, ws, al = bf, wf, af
            results.append(None if not (np.isfinite(bl) and np.isfinite(ws)
                                        and np.isfinite(al))
                           else {"L1": bl, "L2": ws, "alpha": al})

        # UNKNOWN is a prototype-like row; its "use" checkbox toggles the whole
        # UNKNOWN class (line + decision floor) on the charts.
        use_unknown = any(r.get("name") == "UNKNOWN" and r.get("use")
                          for r in self._prototypes)
        params = dict(self._match_params)
        params["use_unknown"] = use_unknown
        out = pbm.match_sequence(results, protos, params)
        return {"results": results, "protos": protos, "out": out,
                "show_f": show_f, "params": params}, None

    def _render_prototype_match(self):
        """Prototype Matching view: per-frame match score, one line per prototype.

        Compares each solved frame's reconstructed geometry (body length, wing
        span, alpha/cross) against the use-enabled prototypes via
        ``prototype_based_matching``, draws the sliding-window score per prototype
        plus a flat UNKNOWN line, and labels each frame by whichever line is on
        top. The source geometry is the Filtered reconstruction when the scenario
        is filtered and the Filt row is shown, else Computed -- so the chart tracks
        the pipeline (Solve Full / Fix Flip / Rigid Refit / Filter All) and the
        grid toggle, like the other scenario charts.
        """
        # Two stacked panels reusing the scenario axes: upper = score vs frame,
        # lower = the current frame's 2-D shape schematic.
        x, _, w, _ = AXES_RECT
        ax = self._ax_sc2d
        ax2 = self._ax_sc3d
        ax.set_position([x, 0.56, w, 0.38])
        ax.set_visible(True)
        ax.clear()
        ax.set_aspect("auto")           # time-series: free aspect
        ax2.set_position([x, 0.07, w, 0.40])
        ax2.set_visible(True)
        ax2.clear()
        ax2.set_aspect("equal")         # schematic: keep aircraft proportions

        def _msg(text):
            ax.set_axis_off()
            ax2.set_visible(False)
            ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=12,
                    color="#555555", transform=ax.transAxes)

        data, msg = self._prototype_match_data()
        if data is None:
            _msg(msg)
            return
        results, protos = data["results"], data["protos"]
        out, show_f = data["out"], data["show_f"]
        params = data["params"]
        ax.set_axis_on()
        color = self._prototype_colors()
        for name in (p["name"] for p in protos):
            ax.plot(out["frames"], out["scores"][name], lw=1.4,
                    label=name, color=color[name], zorder=3)
        if out["unknown"] is not None:
            # For voting the UNKNOWN line is its vote fraction; otherwise it is the
            # flat decision threshold T.
            u_label = ("UNKNOWN"
                       if params["aggregation"] in ("voting", "kvoting")
                       else "UNKNOWN (T)")
            ax.plot(out["frames"], out["unknown"], color=color["UNKNOWN"],
                    lw=1.2, ls="--", label=u_label, zorder=3)

        # Per-frame winner shown as half-transparent background bands (one span
        # per contiguous run of the same declared label), coloured to match each
        # prototype's curve (grey = UNKNOWN; None = no winner -> no band).
        labels = out["labels"]
        fr = out["frames"]
        i = 0
        while i < len(labels):
            j = i
            while j + 1 < len(labels) and labels[j + 1] == labels[i]:
                j += 1
            if labels[i] is not None:
                ax.axvspan(fr[i] - 0.5, fr[j] + 0.5,
                           color=color.get(labels[i], "#777777"),
                           alpha=0.18, lw=0, zorder=0)
            i = j + 1

        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("frame")
        ax.set_ylabel("match score")
        src = "Filtered" if show_f else "Computed"
        p = self._match_params
        ax.set_title(
            f"Prototype Matching — {src}  "
            f"[{p['error_mode']}, window {int(p['window'])}, "
            f"{p['aggregation']}"
            + (f" k={int(p['k'])}"
               if p["aggregation"] in ("kmax", "kvoting") else "")
            + "]   (drag: zoom · click: go to frame · double-click: reset)",
            fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.4)
        self._legend_if_labeled(ax, loc="center right")
        ax.axvline(self._frame_idx, color="black", lw=1.0, ls="--",
                   alpha=0.6, zorder=4)
        # Current-frame label banner (what the classifier declares here).
        idx = int(self._frame_idx)
        if 0 <= idx < len(out["labels"]):
            lab = out["labels"][idx]
            ax.text(0.01, 0.98, f"frame {idx}: {lab if lab is not None else '—'}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=10,
                    fontweight="bold", color="#b00020")
        if self._scn_xlim is not None:
            ax.set_xlim(*self._scn_xlim)

        self._render_prototype_schematic(ax2, results, protos, color, idx)

    def _render_prototype_schematic(self, ax2, results, protos, color, idx):
        """Lower panel: the current frame's reconstructed shape (body-normalized)
        with every prototype Procrustes-fitted onto it, plus the per-prototype
        normalized errors.

        The result is drawn as a black cross -- nose at (0, 1), tail at (0, -1),
        wings at (+/-L2/L1, 2*alpha-1) -- so the body maps to length 2 and the
        aircraft's proportions are preserved. Each prototype shape is fitted by a
        scale-free similarity transform (``pbm.fit_prototype``) and overlaid in its
        curve colour; its error is the mean residual / max(2, wing span).
        """
        result = results[idx] if 0 <= idx < len(results) else None
        if result is None:
            ax2.set_axis_off()
            ax2.text(0.5, 0.5, f"frame {idx}: no solution",
                     ha="center", va="center", fontsize=11, color="#555555",
                     transform=ax2.transAxes)
            return

        def _cross(ax2, pts, col, lw, ls="-", alpha=1.0, z=3, marker="o"):
            tail, nose, lw_, rw = pts
            ax2.plot([tail[0], nose[0]], [tail[1], nose[1]], color=col, lw=lw,
                     ls=ls, alpha=alpha, zorder=z)
            ax2.plot([lw_[0], rw[0]], [lw_[1], rw[1]], color=col, lw=lw,
                     ls=ls, alpha=alpha, zorder=z)
            ax2.plot(pts[:, 0], pts[:, 1], linestyle="none", marker=marker,
                     ms=5, color=col, alpha=alpha, zorder=z + 1)

        try:
            rp = pbm.normalized_points(result["L1"], result["L2"],
                                       result["alpha"])
        except (ValueError, KeyError, TypeError):
            ax2.set_axis_off()
            ax2.text(0.5, 0.5, f"frame {idx}: degenerate result",
                     ha="center", va="center", fontsize=11, color="#555555",
                     transform=ax2.transAxes)
            return

        mode = self._match_params["error_mode"]
        all_pts = [rp]
        err_lines = [f"frame {idx}  (body L1={result['L1']:.1f}m, "
                     f"wing L2={result['L2']:.1f}m, alpha={result['alpha']:.3f})"]
        for p in protos:
            try:
                fit = pbm.fit_prototype(result, p, mode)
            except (ValueError, KeyError, TypeError):
                continue
            _cross(ax2, fit["fitted"], color.get(p["name"], "#888888"),
                   lw=1.6, ls="--", alpha=0.85, z=3)
            all_pts.append(fit["fitted"])
            err_lines.append(f"{p['name']:<10s} err={fit['error']:.3f}")
        # Result drawn last / on top, in black.
        _cross(ax2, rp, "black", lw=2.6, alpha=1.0, z=5, marker="s")

        pts = np.vstack(all_pts)
        m = float(np.max(np.abs(pts))) * 1.15 or 1.0
        ax2.set_xlim(-m, m)
        ax2.set_ylim(-m, m)
        ax2.axhline(0, color="#cccccc", lw=0.6, zorder=0)
        ax2.axvline(0, color="#cccccc", lw=0.6, zorder=0)
        ax2.grid(True, linestyle=":", alpha=0.3)
        ax2.set_title("Current-frame shape (black) vs Procrustes-fitted "
                      f"prototypes — {mode} error", fontsize=9)
        ax2.text(0.01, 0.99, "\n".join(err_lines), transform=ax2.transAxes,
                 va="top", ha="left", fontsize=8, family="monospace",
                 color="#222222",
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f8f2",
                           edgecolor="#999999", alpha=0.9))

    def _velocity_anchor_3d(self, variant):
        """Body midpoint to hang ``variant``'s velocity arrow on (3D, metres).

        The variant's own 0.5*(P1+P2) when it has 3D keypoints (GT, Computed);
        otherwise the GT midpoint. Noisy_GT carries no 3D keypoints -- only a
        noisy velocity direction about the GT position -- so it anchors on GT.
        Returns None when no variant provides a body.
        """
        for v in (variant, "GT"):
            P1, P2 = self.point3d("P1_tail", v), self.point3d("P2_nose", v)
            if P1 is not None and P2 is not None:
                return 0.5 * (P1 + P2)
        return None

    def _draw_velocity_arrow(self):
        """Velocity DIRECTION as a fixed-length arrow in the upper-left corner.

        The true projected velocity vector is enormous at this range/narrow FOV
        (its tip lands thousands of pixels off the image) and overlaps the body
        arrow, so it was effectively invisible. Only the direction is
        meaningful, so each checked variant is drawn as a constant-length arrow
        (1/10 of the larger image axis) from a common corner anchor -- GT solid,
        Noisy_GT fainter, Computed dotted -- which also makes the GT-vs-noisy
        direction error easy to compare.
        """
        cam = self.doc["Camera_parameters"]
        W, H = cam["W_pixels"], cam["H_pixels"]
        fx, fy, cx, cy = aio.camera_intrinsics(cam)
        L = 0.1 * max(W, H)                        # fixed arrow length (px)
        origin = np.array([0.12 * W, 0.12 * H])    # upper-left (v points down)
        drawn = False
        for v in self._visible_velocity_variants():
            Vel = self.velocity(v)
            mid = self._velocity_anchor_3d(v)
            if Vel is None or mid is None:
                continue
            X, Y, Z = mid
            if Z <= 1e-9:
                continue
            u = Vel / np.linalg.norm(Vel)
            # Image-plane direction of the 3D velocity at the anchor: the
            # derivative of the pinhole projection along the velocity.
            d = np.array([fx * (u[0] / Z - X * u[2] / Z**2),
                          fy * (u[1] / Z - Y * u[2] / Z**2)])
            n = np.linalg.norm(d)
            if n < 1e-12:                          # velocity along optical axis
                continue
            d = d / n * L
            alpha = 1.0 if v == "GT" else 0.65
            ls = ":" if v == "Computed" else "-"   # Computed = 2D-corrected
            self.ax.annotate("", xy=tuple(origin + d), xytext=tuple(origin),
                             arrowprops=dict(arrowstyle="-|>", color=VEL_ARROW,
                                             lw=2.0, alpha=alpha, linestyle=ls),
                             zorder=4)
            drawn = True
        if drawn:
            self.ax.text(origin[0], origin[1] - 0.04 * H, "V", color=VEL_ARROW,
                         fontsize=9, fontweight="bold", ha="center",
                         va="bottom", zorder=4)

    # ------------------------------------------------- pinhole scheme (b) #
    def _scheme_ref_variant(self):
        """Variant whose data anchors the virtual geometry (priority order)."""
        for v in VARIANTS:
            if all(self.point3d(el, v) is not None for el in KEYPOINTS):
                return v
        return None

    def _scheme_anchor(self):
        """(C3, Qc, s_air) anchoring the virtual scene to the ref variant.

        Centre ray: map the centre's pixel offset linearly into the plane,
        then put the virtual aircraft centre at twice that point (so the
        camera->plane and plane->aircraft distances are equal along the ray).
        """
        ref = self._scheme_ref_variant()
        if ref is None:
            return None
        cam = self.doc["Camera_parameters"]
        W, H = cam["W_pixels"], cam["H_pixels"]
        fv = SCHEME_FV
        a = fv * np.tan(SCHEME_HALF_FOV)
        b = a * H / W
        P = {el: self.point3d(el, ref) for el in KEYPOINTS}
        C3 = 0.5 * (P["P1_tail"] + P["P2_nose"])
        span = np.linalg.norm(P["P4_right_wing"] - P["P3_left_wing"])
        s_air = SCHEME_SPAN * fv / span
        fx, fy, cx, cy = aio.camera_intrinsics(cam)
        c_px = aio.project_pixel(C3, fx, fy, cx, cy)
        hit = np.array([(c_px[0] - cx) / (W / 2.0) * a,
                        (c_px[1] - cy) / (H / 2.0) * b, fv])
        return {"C3": C3, "Qc": 2.0 * hit, "s_air": s_air}

    def _scheme_geometry(self):
        """Virtual-space constructs for the scheme (see SCHEME_* constants).

        Returns (plane_corners 4x3, centre 3, map3d, map2d) where
        map3d(P) -> virtual 3D point (on the camera ray through its own pixel
        projection) and map2d(el, variant) -> point on the virtual plane
        (stored pixels mapped linearly; ray ∩ plane fallback), or None.
        Consequence: the camera -> P_i ray crosses the plane exactly at the
        drawn p_i whenever the stored pixels match the 3D point's projection
        (guaranteed for GT by the on-load consistency check).

        Normally the mapping re-anchors to the current ref variant each render.
        In the Change-GT view the anchor is FROZEN at entry, so moving the GT
        moves only the aircraft (and its plane projections) in the virtual
        scene -- the pinhole, plane and framing stay put.
        """
        cam = self.doc["Camera_parameters"]
        W, H = cam["W_pixels"], cam["H_pixels"]
        fv = SCHEME_FV
        a = fv * np.tan(SCHEME_HALF_FOV)          # plane half-width
        b = a * H / W                             # plane half-height
        plane = np.array([[-a, -b, fv], [a, -b, fv], [a, b, fv], [-a, b, fv]])

        ref = self._scheme_ref_variant()
        anchor = (self._edit_anchor
                  if self.view == "edit" and self._edit_anchor is not None
                  else self._scheme_anchor())
        if ref is None or anchor is None:
            return plane, None, None, None
        C3, Qc, s_air = anchor["C3"], anchor["Qc"], anchor["s_air"]

        fx, fy, cx, cy = aio.camera_intrinsics(cam)

        def map3d(Pt):
            """Virtual 3D point, placed ON the camera ray through its own
            pixel projection.

            The affine map (Qc + s_air*(P - C3)) sets the virtual depth, but
            its x/y would miss the pixel-mapped plane point: the scheme uses
            an exaggerated FOV, so scale+shift and true projection disagree.
            Re-basing the point onto the ray through the linear pixel map of
            its real projection makes camera -> P_i rays cross the plane
            exactly at p_i.
            """
            Pt = np.asarray(Pt, dtype=float)
            Q_aff = Qc + s_air * (Pt - C3)
            if Pt[2] > 1e-9 and Q_aff[2] > 1e-9:
                px = aio.project_pixel(Pt, fx, fy, cx, cy)
                hit = np.array([(px[0] - cx) / (W / 2.0) * a,
                                (px[1] - cy) / (H / 2.0) * b, fv])
                return hit * (Q_aff[2] / fv)
            return Q_aff                      # degenerate: affine fallback

        def map2d(el, variant):
            px = self.point2d(el, variant)        # stored pixels: 2D data (and
            if px is not None:                    # its noise) shows as-is
                return np.array([(px[0] - cx) / (W / 2.0) * a,
                                 (px[1] - cy) / (H / 2.0) * b, fv])
            Pt = self.point3d(el, variant)        # 3D-only fallback: ray ∩ plane
            if Pt is None:
                return None
            Q = map3d(Pt)
            if Q[2] > 1e-9:
                return Q * (fv / Q[2])
            return None

        # Current aircraft centre in virtual space (range-line endpoint).
        # Equals Qc outside the edit view; follows the moved GT inside it.
        cur_C3 = 0.5 * (self.point3d("P1_tail", ref) +
                        self.point3d("P2_nose", ref))
        return plane, map3d(cur_C3), map3d, map2d

    @staticmethod
    def _scr(p):
        """Oblique orthographic projection to the drawing plane."""
        return SCHEME_M @ np.asarray(p, dtype=float)

    def _local_axes_virtual(self, map3d):
        """GT-anchored local aircraft triad in virtual scheme space, or None.

        Returns (origin_v, {"X"|"Y"|"Z": tip_v}). The local [0,0,0] is the
        aircraft centre (body midpoint). map3d is a uniform scale + shift, so
        axis directions carry over unchanged and the drawn length is fixed in
        virtual units (LOCAL_AXIS_LEN), like the velocity arrow.
        """
        if not self.show_local_axes or map3d is None:
            return None
        if any(self.point3d(el, "GT") is None for el in KEYPOINTS):
            return None                 # frame is defined by the GT points only
        frame = AircraftFrame.from_doc(self.doc, variant="GT")
        origin_v = map3d(frame.origin)
        tips = {name: origin_v + LOCAL_AXIS_LEN * frame.R[:, i]
                for i, name in enumerate(("X", "Y", "Z"))}
        return origin_v, tips

    def _visible_velocity_variants(self):
        """All checked velocity variants with data, in priority order."""
        return [v for v in VARIANTS
                if self._is_visible("velocity", "3D", v)
                and self.velocity(v) is not None]

    def _checked_range_variants(self):
        """All checked Range variants with data, in priority order."""
        c = self._col_index("range", "scalar")
        return [v for v in VARIANTS
                if self._cell_checked(c, v)
                and self.doc["Range_meters"][v] is not None]

    def _range_label_text(self):
        """Range label listing every checked variant's value, or None."""
        parts = [f"{VARIANT_SHORT[v]}={self.doc['Range_meters'][v]:.0f}m"
                 for v in self._checked_range_variants()]
        return ("Range D: " + "  ".join(parts)) if parts else None

    def _priority_visible(self, kind, elements):
        """Highest-priority variant checked (and present) for all elements."""
        for v in VARIANTS:
            ok = True
            for el in elements:
                if not self._is_visible(el, kind, v):
                    ok = False
                    break
                has = (self.point2d(el, v) if kind == "2D"
                       else self.point3d(el, v))
                if has is None:
                    ok = False
                    break
            if ok:
                return v
        return None

    def _render_pinhole(self):
        ax = self.ax
        ax.set_axis_on()
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_title("Pinhole camera scheme (virtual, not to scale)")

        plane, Qc, map3d, map2d = self._scheme_geometry()

        # Image plane (translucent, like the document figures).
        corners = np.array([self._scr(p) for p in plane])
        ax.fill(corners[:, 0], corners[:, 1], facecolor="#aec7e8",
                edgecolor="#333333", alpha=0.45, lw=1.0, zorder=1)

        # Camera centre.
        o = self._scr([0.0, 0.0, 0.0])
        ax.plot(*o, marker="o", markersize=9, markerfacecolor="#9ecae1",
                markeredgecolor="#333333", zorder=5)
        ax.annotate("[0,0,0]", o, textcoords="offset points", xytext=(-8, -14),
                    ha="right", fontsize=9)

        if Qc is None:
            ax.text(0.5, 0.02, "no complete 3D keypoint set in the document",
                    transform=ax.transAxes, ha="center", fontsize=9,
                    color="#aa3333")
            self._finish_scheme_axes(corners, extra=[o])
            return

        pts_scr = [o]

        # Range line camera -> aircraft centre (Rng checkbox). The label lists
        # every checked variant so e.g. Range noise is visible immediately.
        c_scr = self._scr(Qc)
        rng_label = self._range_label_text()
        if rng_label is not None:
            ax.plot([o[0], c_scr[0]], [o[1], c_scr[1]], color="#444444",
                    lw=0.8, zorder=2)
            mid = 0.72 * o + 0.28 * c_scr
            ax.annotate(rng_label, mid,
                        textcoords="offset points", xytext=(2, -11),
                        ha="left", fontsize=8, rotation=0)
            pts_scr.append(c_scr)

        # 3D keypoints (visibility grid, kind "3D") + rays through the plane.
        ray_colors = {"P1_tail": BODY_ARROW, "P2_nose": BODY_ARROW,
                      "P3_left_wing": WING_ARROW, "P4_right_wing": WING_ARROW}
        for el in KEYPOINTS:
            color = POINT_COLORS[el]
            ray_done = False
            for v in DISPLAY_VARIANTS:
                if not self._is_visible(el, "3D", v):
                    continue
                Pt = self.point3d(el, v)
                if Pt is None:
                    continue
                q = self._scr(map3d(Pt))
                pts_scr.append(q)
                style = VARIANT_MARKERS[v]
                ax.plot(*q, linestyle="none", marker=style["marker"],
                        markersize=9, markeredgecolor=color,
                        markerfacecolor=(color if style["filled"] else "none"),
                        markeredgewidth=1.5, zorder=4)
                if not ray_done:      # ray for the highest-priority variant
                    ls = "--" if ray_colors[el] == BODY_ARROW else ":"
                    ax.plot([o[0], q[0]], [o[1], q[1]], color=ray_colors[el],
                            lw=1.0, linestyle=ls, alpha=0.8, zorder=2)
                    ax.annotate(el.split("_")[0], q,
                                textcoords="offset points", xytext=(6, 6),
                                fontsize=9)
                    ray_done = True

        # 2D keypoints on the virtual plane (kind "2D").
        for el in KEYPOINTS:
            color = POINT_COLORS[el]
            for v in DISPLAY_VARIANTS:
                if not self._is_visible(el, "2D", v):
                    continue
                q3 = map2d(el, v)
                if q3 is None:
                    continue
                q = self._scr(q3)
                style = VARIANT_MARKERS[v]
                ax.plot(*q, linestyle="none", marker=style["marker"],
                        markersize=5, markeredgecolor=color,
                        markerfacecolor=(color if style["filled"] else "none"),
                        markeredgewidth=1.1, zorder=3)

        # Segment arrows: 3D (bold, like the figures) and on-plane (thin).
        def arrow(p_from, p_to, color, lw):
            ax.annotate("", xy=tuple(p_to), xytext=tuple(p_from),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                        shrinkA=3, shrinkB=3), zorder=4)

        v3 = self._priority_visible("3D", ["P1_tail", "P2_nose"])
        if v3 is not None:
            arrow(self._scr(map3d(self.point3d("P1_tail", v3))),
                  self._scr(map3d(self.point3d("P2_nose", v3))),
                  BODY_ARROW, 2.6)
        v3w = self._priority_visible("3D", ["P3_left_wing", "P4_right_wing"])
        if v3w is not None:
            arrow(self._scr(map3d(self.point3d("P3_left_wing", v3w))),
                  self._scr(map3d(self.point3d("P4_right_wing", v3w))),
                  WING_ARROW, 2.0)
        v2 = self._priority_visible("2D", ["P1_tail", "P2_nose"])
        if v2 is not None:
            arrow(self._scr(map2d("P1_tail", v2)),
                  self._scr(map2d("P2_nose", v2)), BODY_ARROW, 1.1)
        v2w = self._priority_visible("2D", ["P3_left_wing", "P4_right_wing"])
        if v2w is not None:
            arrow(self._scr(map2d("P3_left_wing", v2w)),
                  self._scr(map2d("P4_right_wing", v2w)), WING_ARROW, 1.1)

        # Tail fin (orientation cue): bold on the virtual aircraft, thin on
        # the plane. on_plane(): map3d points sit on their own pixel ray, so
        # the ray \cap plane point IS the projected fin.
        def on_plane(P):
            Q = map3d(P)
            return Q * (SCHEME_FV / Q[2])

        if v3 is not None:
            seg = self._fin_segment(v3)
            if seg is not None:
                fa, fb = self._scr(map3d(seg[0])), self._scr(map3d(seg[1]))
                ax.plot([fa[0], fb[0]], [fa[1], fb[1]], color=BODY_ARROW,
                        lw=2.0, solid_capstyle="round", zorder=4)
                pts_scr.append(fb)
                pa, pb = self._scr(on_plane(seg[0])), self._scr(on_plane(seg[1]))
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=BODY_ARROW,
                        lw=1.1, solid_capstyle="round", zorder=3)

        # Local aircraft axes (GT-anchored, origin at the aircraft centre).
        la = self._local_axes_virtual(map3d)
        if la is not None:
            o_v, tips = la
            oq = self._scr(o_v)
            pts_scr.append(oq)
            for name, tip in tips.items():
                tq = self._scr(tip)
                pts_scr.append(tq)
                ax.annotate("", xy=tuple(tq), xytext=tuple(oq),
                            arrowprops=dict(arrowstyle="-|>",
                                            color=LOCAL_AXIS_COLORS[name],
                                            lw=1.4), zorder=5)
                ax.annotate(f"${name}_{{loc}}$", tq,
                            textcoords="offset points", xytext=(3, 3),
                            fontsize=8, color=LOCAL_AXIS_COLORS[name])

        # Velocity (green dashed). Drawn from the camera centre, as in Figure 2
        # of the document -- V is parallel to the body, so drawing it at the
        # aircraft would hide it under the red body arrow. One arrow per
        # checked variant (non-GT fainter) so e.g. Velocity noise is visible.
        for v in self._visible_velocity_variants():
            Vel = self.velocity(v)
            alpha = 1.0 if v == "GT" else 0.65
            tip3 = Vel / np.linalg.norm(Vel) * SCHEME_VEL_LEN
            bq, tq = o, self._scr(tip3)
            # Computed = the 2D-corrected velocity: dotted instead of dashed.
            ls = ":" if v == "Computed" else "--"
            ax.annotate("", xy=tuple(tq), xytext=tuple(bq),
                        arrowprops=dict(arrowstyle="-|>", color=VEL_ARROW,
                                        lw=2.0, linestyle=ls, alpha=alpha),
                        zorder=4)
            ax.annotate(f"[Vx,Vy,Vz] {VARIANT_SHORT[v]}", tq,
                        textcoords="offset points",
                        xytext=(4, 4), fontsize=8, color=VEL_ARROW, alpha=alpha)
            pts_scr.append(tq)

        if self.show_legends:
            self._draw_legends()
        self._finish_scheme_axes(corners, extra=pts_scr)

    def _finish_scheme_axes(self, corners, extra):
        pts = np.vstack([corners] + [np.atleast_2d(p) for p in extra])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = 0.12 * (hi - lo).max()
        self.ax.set_xlim(lo[0] - pad, hi[0] + pad)
        self.ax.set_ylim(lo[1] - pad, hi[1] + pad)

    def _draw_legends(self, ax=None):
        ax = ax or self.ax
        color_handles = [
            Line2D([0], [0], marker="s", linestyle="none", markersize=9,
                   markerfacecolor=POINT_COLORS[el],
                   markeredgecolor=POINT_COLORS[el], label=el)
            for el in KEYPOINTS]
        leg1 = ax.legend(handles=color_handles, title="element (colour)",
                         loc="upper right", fontsize=7, title_fontsize=7)
        ax.add_artist(leg1)

        marker_handles = []
        for v in DISPLAY_VARIANTS:
            style = VARIANT_MARKERS[v]
            marker_handles.append(Line2D(
                [0], [0], marker=style["marker"], linestyle="none", markersize=9,
                markeredgecolor="#444444", markeredgewidth=1.4,
                markerfacecolor=("#444444" if style["filled"] else "none"),
                label=v))
        ax.legend(handles=marker_handles, title="variant (marker)",
                  loc="lower right", fontsize=7, title_fontsize=7)

    # ------------------------------------------- 3D interactive scheme (c) #
    @staticmethod
    def _to3d(p):
        """Scene (x, y, z) -> Axes3D data coords (z, x, -y)."""
        p = np.asarray(p, dtype=float)
        return np.array([p[2], p[0], -p[1]])

    def _render_pinhole_3d(self):
        ax = self.ax3d
        keep = None
        if self._scene3d_drawn and self._scene3d_kind == "scheme":
            if self._refit_3d:          # keep the angle, re-fit limits
                keep = (ax.elev, ax.azim, ax.roll, None, None, None)
            else:
                keep = (ax.elev, ax.azim, ax.roll, ax.get_xlim(),
                        ax.get_ylim(), ax.get_zlim())
        self._refit_3d = False
        self._scene3d_kind = "scheme"
        ax.clear()
        ax.set_proj_type("ortho")      # parallel projection, like view (b)
        ax.set_axis_off()
        if self.view == "edit":
            ax.set_title("Change GT — keys move the ground-truth aircraft "
                         "(virtual, not to scale)")
        else:
            ax.set_title("Pinhole camera scheme — 3D interactive "
                         "(virtual, not to scale)")

        plane, Qc, map3d, map2d = self._scheme_geometry()
        pts = []

        def P3(p):
            q = self._to3d(p)
            pts.append(q)
            return q

        # Image plane.
        poly = [self._to3d(c) for c in plane]
        ax.add_collection3d(Poly3DCollection(
            [poly], facecolor="#aec7e8", edgecolor="#333333", alpha=0.40,
            linewidths=1.0))
        for c in plane:
            pts.append(self._to3d(c))

        # Camera centre.
        o = P3([0.0, 0.0, 0.0])
        ax.scatter(*o, s=70, color="#9ecae1", edgecolor="#333333", depthshade=False)
        ax.text(o[0], o[1], o[2], "  [0,0,0]", fontsize=9)

        if Qc is None:
            self._finish_axes3d(pts, keep)
            return

        # Range line. The label lists every checked variant so e.g. Range
        # noise is visible immediately.
        rng_label = self._range_label_text()
        if rng_label is not None:
            c3 = P3(Qc)
            ax.plot([o[0], c3[0]], [o[1], c3[1]], [o[2], c3[2]],
                    color="#444444", lw=0.8)
            mid = 0.6 * o + 0.4 * c3
            ax.text(mid[0], mid[1], mid[2], "  " + rng_label, fontsize=8)

        ray_colors = {"P1_tail": BODY_ARROW, "P2_nose": BODY_ARROW,
                      "P3_left_wing": WING_ARROW, "P4_right_wing": WING_ARROW}
        for el in KEYPOINTS:
            color = POINT_COLORS[el]
            ray_done = False
            for v in DISPLAY_VARIANTS:
                if not self._is_visible(el, "3D", v):
                    continue
                Pt = self.point3d(el, v)
                if Pt is None:
                    continue
                q = P3(map3d(Pt))
                st = VARIANT_MARKERS[v]
                ax.scatter(*q, s=55, marker=st["marker"], edgecolor=color,
                           facecolor=(color if st["filled"] else "none"),
                           depthshade=False, linewidths=1.5)
                if not ray_done:
                    ls = "--" if ray_colors[el] == BODY_ARROW else ":"
                    ax.plot([o[0], q[0]], [o[1], q[1]], [o[2], q[2]],
                            color=ray_colors[el], lw=1.0, linestyle=ls, alpha=0.8)
                    ax.text(q[0], q[1], q[2], "  " + el.split("_")[0], fontsize=9)
                    ray_done = True

        # 2D plane points.
        for el in KEYPOINTS:
            color = POINT_COLORS[el]
            for v in DISPLAY_VARIANTS:
                if not self._is_visible(el, "2D", v):
                    continue
                q3 = map2d(el, v)
                if q3 is None:
                    continue
                q = P3(q3)
                st = VARIANT_MARKERS[v]
                ax.scatter(*q, s=22, marker=st["marker"], edgecolor=color,
                           facecolor=(color if st["filled"] else "none"),
                           depthshade=False, linewidths=1.0)

        # Segment arrows (3D keypoints + on-plane) via quiver.
        def quiver(a, b, color, lw):
            d = b - a
            ax.quiver(a[0], a[1], a[2], d[0], d[1], d[2], color=color,
                      linewidth=lw, arrow_length_ratio=0.18)

        for (els, col, lw, kind) in [
                (["P1_tail", "P2_nose"], BODY_ARROW, 2.6, "3D"),
                (["P3_left_wing", "P4_right_wing"], WING_ARROW, 2.0, "3D"),
                (["P1_tail", "P2_nose"], BODY_ARROW, 1.1, "2D"),
                (["P3_left_wing", "P4_right_wing"], WING_ARROW, 1.1, "2D")]:
            vv = self._priority_visible(kind, els)
            if vv is None:
                continue
            if kind == "3D":
                a = self._to3d(map3d(self.point3d(els[0], vv)))
                b = self._to3d(map3d(self.point3d(els[1], vv)))
            else:
                a = self._to3d(map2d(els[0], vv))
                b = self._to3d(map2d(els[1], vv))
            quiver(a, b, col, lw)

        # Tail fin (orientation cue): bold on the virtual aircraft, thin on
        # the plane (map3d points sit on their own pixel ray, so the
        # ray \cap plane point IS the projected fin).
        vfin = self._priority_visible("3D", ["P1_tail", "P2_nose"])
        if vfin is not None:
            seg = self._fin_segment(vfin)
            if seg is not None:
                fa, fb = P3(map3d(seg[0])), P3(map3d(seg[1]))
                ax.plot([fa[0], fb[0]], [fa[1], fb[1]], [fa[2], fb[2]],
                        color=BODY_ARROW, lw=2.0, solid_capstyle="round")
                Qa, Qb = map3d(seg[0]), map3d(seg[1])
                pa = P3(Qa * (SCHEME_FV / Qa[2]))
                pb = P3(Qb * (SCHEME_FV / Qb[2]))
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]],
                        color=BODY_ARROW, lw=1.1, solid_capstyle="round")

        # Local aircraft axes (GT-anchored, origin at the aircraft centre).
        la = self._local_axes_virtual(map3d)
        if la is not None:
            o_v, tips = la
            oq = P3(o_v)
            for name, tip in tips.items():
                tq = P3(tip)
                quiver_color = LOCAL_AXIS_COLORS[name]
                d = tq - oq
                ax.quiver(oq[0], oq[1], oq[2], d[0], d[1], d[2],
                          color=quiver_color, linewidth=1.4,
                          arrow_length_ratio=0.2)
                ax.text(tq[0], tq[1], tq[2], f" ${name}_{{loc}}$",
                        fontsize=8, color=quiver_color)

        # Velocity (from camera centre, as in Figure 2). One arrow per checked
        # variant (non-GT fainter) so e.g. Velocity noise is visible.
        for v in self._visible_velocity_variants():
            Vel = self.velocity(v)
            alpha = 1.0 if v == "GT" else 0.65
            tip = P3(Vel / np.linalg.norm(Vel) * SCHEME_VEL_LEN)
            d = tip - o
            # Computed = the 2D-corrected velocity: dotted instead of dashed.
            ls = ":" if v == "Computed" else "--"
            ax.quiver(o[0], o[1], o[2], d[0], d[1], d[2], color=VEL_ARROW,
                      linewidth=2.0, arrow_length_ratio=0.15, linestyle=ls,
                      alpha=alpha)
            ax.text(tip[0], tip[1], tip[2],
                    f"  [Vx,Vy,Vz] {VARIANT_SHORT[v]}", fontsize=8,
                    color=VEL_ARROW, alpha=alpha)

        if self.show_legends:
            self._draw_legends(ax)
        help_text = EDIT_HELP if self.view == "edit" else VIEW3D_HELP
        ax.text2D(0.01, 0.99, help_text, transform=ax.transAxes, va="top",
                  fontsize=7, family="monospace", color="#555555")
        if self.view == "edit" and self.show_legends:
            ax.text2D(0.01, 0.01, EDIT_CONTROLS_BOX, transform=ax.transAxes,
                      va="bottom", ha="left", fontsize=8, family="monospace",
                      color="#222222",
                      bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8f8f2",
                                edgecolor="#888888", alpha=0.92))
        self._finish_axes3d(pts, keep)

    def _finish_axes3d(self, pts, keep):
        ax = self.ax3d
        pts = np.array(pts)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = (hi - lo)
        pad = 0.12 * span.max()
        xlim = (lo[0] - pad, hi[0] + pad)
        ylim = (lo[1] - pad, hi[1] + pad)
        zlim = (lo[2] - pad, hi[2] + pad)
        ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0],
                           zlim[1] - zlim[0]))
        self._home3d = {"angles": VIEW3D_HOME,
                        "xlim": xlim, "ylim": ylim, "zlim": zlim}
        if keep is not None:
            ax.view_init(elev=keep[0], azim=keep[1], roll=keep[2])
            # keep[3] is None when only the angle is kept (re-fit the limits to
            # the freshly computed framing -- used when a scenario frame moves).
            if keep[3] is None:
                ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
            else:
                ax.set_xlim(keep[3]); ax.set_ylim(keep[4]); ax.set_zlim(keep[5])
        else:
            ax.view_init(**VIEW3D_HOME)
            ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
        self._scene3d_drawn = True

    # ---------------------------------------------- 3D results view (e) #
    def _aircraft_stats(self, variant):
        """Summary metrics of one variant's aircraft (see main.aircraft_stats).

        Shared with the solver so the on-screen table and the Results block
        saved in the JSON agree.
        """
        return algo.aircraft_stats(self.doc, variant)

    RESULTS_TABLE_COLS = [("GT", "GT"), ("Calc", "Computed")]

    def _results_table_text(self):
        """Monospace GT/Calc results table for the 3D results view."""
        stats = {lbl: self._aircraft_stats(v)
                 for lbl, v in self.RESULTS_TABLE_COLS}
        wid = 21

        def fmt_xyz(s):
            return "-" if s is None else \
                "{:.1f}, {:.1f}, {:.1f}".format(*s["xyz"])

        def fmt_ypr(s):
            return "-" if s is None or "ypr" not in s else \
                "{:.1f}, {:.1f}, {:.1f}".format(*s["ypr"])

        def fmt_val(s, key, nd):
            return "-" if s is None or key not in s else f"{s[key]:.{nd}f}"

        rows = [
            ("", [lbl for lbl, _ in self.RESULTS_TABLE_COLS]),
            ("XYZ (m)", [fmt_xyz(stats[l]) for l, _ in self.RESULTS_TABLE_COLS]),
            ("YPR (deg)", [fmt_ypr(stats[l]) for l, _ in self.RESULTS_TABLE_COLS]),
            ("BodyLength", [fmt_val(stats[l], "body_len", 2)
                            for l, _ in self.RESULTS_TABLE_COLS]),
            ("WingsSpan", [fmt_val(stats[l], "wing_span", 2)
                           for l, _ in self.RESULTS_TABLE_COLS]),
            ("CrossPoint", [fmt_val(stats[l], "cross", 3)
                            for l, _ in self.RESULTS_TABLE_COLS]),
        ]
        table = "\n".join(name.ljust(11) + "".join(v.rjust(wid) for v in vals)
                          for name, vals in rows)
        # Single reconstruction-error number: mean |GT - Computed| over the 3D
        # keypoints, in metres (or "-" before a solve).
        err = algo.keypoint_errors_3d(self.doc)
        mean = "-" if err is None else f"{err['mean']:.3f}"
        table += "\n" + "MeanErr (m)".ljust(11) + mean.rjust(wid)
        # Attitude error (geometric): body-axis pointing error (yaw+pitch) and
        # roll about the body axis, both in degrees (or "-" before a solve).
        ang = algo.orientation_errors_deg(self.doc)
        ba = "-" if ang is None else f"{ang['body_angle']:.2f}"
        rl = "-" if ang is None else f"{ang['roll']:.2f}"
        table += "\n" + "BodyAngErr(°)".ljust(11) + ba.rjust(wid)
        table += "\n" + "RollErr (°)".ljust(11) + rl.rjust(wid)
        rej = self.doc.get("Rejection")
        if rej:
            table += "\n" + self._rejection_lines(rej)
        return table

    def _render_results_3d(self):
        ax = self.ax3d
        keep = None
        if self._scene3d_drawn and self._scene3d_kind == "results":
            if self._refit_3d:          # keep the angle, re-fit limits
                keep = (ax.elev, ax.azim, ax.roll, None, None, None)
            else:
                keep = (ax.elev, ax.azim, ax.roll, ax.get_xlim(),
                        ax.get_ylim(), ax.get_zlim())
        self._refit_3d = False
        self._scene3d_kind = "results"
        ax.clear()
        ax.set_proj_type("ortho")
        ax.set_title("3D results — GT vs Computed "
                     "(camera coordinates, metres)")
        # Data axes are the _to3d permutation of camera coordinates.
        ax.set_xlabel("Z (m)")
        ax.set_ylabel("X (m)")
        ax.set_zlabel("-Y (m)")

        pts = []

        def P3(p):
            q = self._to3d(p)
            pts.append(q)
            return q

        def arrow(a, b, color, lw, alpha):
            d = b - a
            ax.quiver(a[0], a[1], a[2], d[0], d[1], d[2], color=color,
                      linewidth=lw, arrow_length_ratio=0.18, alpha=alpha)

        def draw(points, alpha_pt, alpha_seg):
            """points: {el: (P, variant)} -> {el: data-coords point}."""
            q3 = {}
            for el, (P, v) in points.items():
                q = P3(P)
                q3[el] = q
                st = VARIANT_MARKERS[v]
                color = POINT_COLORS[el]
                ax.scatter(*q, s=55, marker=st["marker"], edgecolor=color,
                           facecolor=(color if st["filled"] else "none"),
                           depthshade=False, linewidths=1.5, alpha=alpha_pt)
            if "P1_tail" in q3 and "P2_nose" in q3:
                arrow(q3["P1_tail"], q3["P2_nose"], BODY_ARROW, 2.6, alpha_seg)
            if "P3_left_wing" in q3 and "P4_right_wing" in q3:
                arrow(q3["P3_left_wing"], q3["P4_right_wing"], WING_ARROW,
                      2.0, alpha_seg)
            fin = self._fin_from_points(
                *(points[el][0] if el in points else None
                  for el in ("P1_tail", "P2_nose",
                             "P3_left_wing", "P4_right_wing")))
            if fin is not None:
                fa, fb = P3(fin[0]), P3(fin[1])
                ax.plot([fa[0], fb[0]], [fa[1], fb[1]], [fa[2], fb[2]],
                        color=BODY_ARROW, lw=2.0, solid_capstyle="round",
                        alpha=alpha_seg)
            return q3

        # Each variant obeys its visibility-grid row (kind "3D").
        gt = {el: (self.point3d(el, "GT"), "GT") for el in KEYPOINTS
              if self._is_visible(el, "3D", "GT")
              and self.point3d(el, "GT") is not None}
        comp = {el: (self.point3d(el, "Computed"), "Computed")
                for el in KEYPOINTS
                if self._is_visible(el, "3D", "Computed")
                and self.point3d(el, "Computed") is not None}
        filt = {el: (self.point3d(el, FILT), FILT) for el in KEYPOINTS
                if self._is_visible(el, "3D", FILT)
                and self.point3d(el, FILT) is not None}

        gt_q = draw(gt, 1.0, 1.0)
        for el, q in gt_q.items():
            ax.text(q[0], q[1], q[2], "  " + el.split("_")[0], fontsize=9)
        comp_q = draw(comp, RESULTS_PT_ALPHA, RESULTS_SEG_ALPHA)
        filt_q = draw(filt, RESULTS_PT_ALPHA, RESULTS_SEG_ALPHA) if filt else {}

        # Dotted GT -> computed / GT -> filtered connectors.
        for el in KEYPOINTS:
            if el in gt_q and el in comp_q:
                a, b = gt_q[el], comp_q[el]
                ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]],
                        color=SCN_COMPUTED, lw=0.8, linestyle=":")
            if el in gt_q and el in filt_q:
                a, b = gt_q[el], filt_q[el]
                ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]],
                        color=SCN_FILTERED, lw=0.8, linestyle=":")

        # Velocity arrows (checked variants) from the body midpoint, drawn
        # 0.8 body-lengths long so they stay near the aircraft. Noisy_GT (no 3D
        # keypoints) hangs on the GT midpoint; see _velocity_anchor_3d.
        vstats = self._aircraft_stats("GT") or self._aircraft_stats("Computed")
        if vstats is not None:
            vel_len = 0.8 * vstats["body_len"]
            for v in self._visible_velocity_variants():
                Vel = self.velocity(v)
                anchor = self._velocity_anchor_3d(v)
                if Vel is None or anchor is None:
                    continue
                tip = anchor + Vel / np.linalg.norm(Vel) * vel_len
                arrow(P3(anchor), P3(tip), VEL_ARROW, 2.2,
                      1.0 if v == "GT" else 0.65)

        # Results table (rows XYZ/YPR/BodyLength/WingsSpan/CrossPoint,
        # columns GT / Calc).
        ax.text2D(0.01, 0.01, self._results_table_text(),
                  transform=ax.transAxes, va="bottom", fontsize=8,
                  family="monospace", color="#222222",
                  bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f8f2",
                            edgecolor="#888888", alpha=0.9))
        if not comp:
            ax.text2D(0.99, 0.30, "no Computed data — press Solve",
                      transform=ax.transAxes, ha="right", fontsize=9,
                      color="#aa3333")

        if self.show_legends:
            self._draw_legends(ax)
        ax.text2D(0.01, 0.99, VIEW3D_HELP, transform=ax.transAxes, va="top",
                  fontsize=7, family="monospace", color="#555555")

        if not pts:
            ax.set_axis_off()
            ax.text2D(0.5, 0.5, "no 3D keypoints in the document",
                      transform=ax.transAxes, ha="center", fontsize=12,
                      color="#555555")
            return
        self._finish_axes3d(pts, keep)
        if keep is None:               # start from the aircraft-centric view
            view = self._view3d_aircraft45()
            if view is not None:
                self._home3d["angles"] = view
                ax.view_init(**view)

    # 3D camera controls (no re-render; they only move the camera).
    def _zoom3d(self, factor):
        ax = self.ax3d
        for get, setr in [(ax.get_xlim, ax.set_xlim), (ax.get_ylim, ax.set_ylim),
                          (ax.get_zlim, ax.set_zlim)]:
            lo, hi = get()
            c, h = 0.5 * (lo + hi), 0.5 * (hi - lo) * factor
            setr(c - h, c + h)

    def _pan3d(self, dx, dy):
        ax = self.ax3d
        e, a = np.deg2rad(ax.elev), np.deg2rad(ax.azim)
        view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(up, view)
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        sup = np.cross(view, right)
        xl, yl, zl = ax.get_xlim(), ax.get_ylim(), ax.get_zlim()
        rng = max(xl[1] - xl[0], yl[1] - yl[0], zl[1] - zl[0])
        s = (dx * right + dy * sup) * VIEW3D_PAN_STEP * rng
        ax.set_xlim(xl[0] + s[0], xl[1] + s[0])
        ax.set_ylim(yl[0] + s[1], yl[1] + s[1])
        ax.set_zlim(zl[0] + s[2], zl[1] + s[2])

    def _reset3d(self):
        ax, h = self.ax3d, self._home3d
        ax.view_init(**h["angles"])
        ax.set_xlim(h["xlim"]); ax.set_ylim(h["ylim"]); ax.set_zlim(h["zlim"])

    def _view3d_aircraft45(self):
        """Preset "4": aircraft-centric camera angles, or None without GT.

        The camera direction is set in the GT local frame (VIEW3D_AIRCRAFT_AZ
        off the tail, VIEW3D_AIRCRAFT_ELEV above the aircraft's horizontal
        plane, so the image plane behind the aircraft stays in view) and the
        screen-up is aligned with local Z. Local Z is generally not the Axes3D z axis, so
        this needs a roll angle: with matplotlib's convention, roll is *minus*
        the geometric angle from the roll-0 up vector to the desired up,
        measured about the viewing axis.
        """
        if any(self.point3d(el, "GT") is None for el in KEYPOINTS):
            return None
        frame = AircraftFrame.from_doc(self.doc, variant="GT")
        az = np.deg2rad(VIEW3D_AIRCRAFT_AZ)
        el = np.deg2rad(VIEW3D_AIRCRAFT_ELEV)
        w_local = np.array([np.cos(el) * np.sin(az),
                            -np.cos(el) * np.cos(az),
                            np.sin(el)])
        w = self._to3d(frame.R @ w_local)    # centre -> camera, data coords
        up = self._to3d(frame.R[:, 2])       # local Z in data coords
        e = np.arcsin(np.clip(w[2], -1.0, 1.0))
        a = np.arctan2(w[1], w[0])
        u0 = np.array([-np.sin(e) * np.cos(a),   # roll-0 screen up
                       -np.sin(e) * np.sin(a),
                       np.cos(e)])
        dp = up - np.dot(up, w) * w
        dp /= np.linalg.norm(dp)
        roll = -np.arctan2(np.dot(np.cross(u0, dp), w), np.dot(u0, dp))
        return {"elev": float(np.degrees(e)), "azim": float(np.degrees(a)),
                "roll": float(np.degrees(roll))}

    # ------------------------------------------- Change-GT editing (view d) #
    def _gt_snapshot(self):
        return copy.deepcopy({
            "p3": {el: self.doc["Coordinates_3D"][el]["GT"]
                   for el in KEYPOINTS},
            "p2": {el: self.doc["Coordinates_2D"][ELEMENT_2D[el]]["GT"]
                   for el in KEYPOINTS},
            "vel": self.doc["Velocity_vector_3D"]["GT"],
            "rng": self.doc["Range_meters"]["GT"],
        })

    def _push_undo(self):
        self._undo_stack.append(self._gt_snapshot())
        if len(self._undo_stack) > GT_UNDO_MAX:
            self._undo_stack.pop(0)

    def _undo_gt(self):
        if not self._undo_stack:
            return
        snap = self._undo_stack.pop()
        for el in KEYPOINTS:
            self.doc["Coordinates_3D"][el]["GT"] = snap["p3"][el]
            self.doc["Coordinates_2D"][ELEMENT_2D[el]]["GT"] = snap["p2"][el]
        self.doc["Velocity_vector_3D"]["GT"] = snap["vel"]
        self.doc["Range_meters"]["GT"] = snap["rng"]
        self.render()
        self.fig.canvas.draw_idle()

    def _refresh_gt_derived(self):
        """Re-derive GT 2D projections and GT range from the GT 3D points."""
        fx, fy, cx, cy = aio.camera_intrinsics(self.doc["Camera_parameters"])
        for el in KEYPOINTS:
            P = self.point3d(el, "GT")
            if P is not None and P[2] > 1e-9:
                self.doc["Coordinates_2D"][ELEMENT_2D[el]]["GT"] = \
                    aio.vec2(aio.project_pixel(P, fx, fy, cx, cy))
        P1 = self.point3d("P1_tail", "GT")
        P2 = self.point3d("P2_nose", "GT")
        if P1 is not None and P2 is not None:
            self.doc["Range_meters"]["GT"] = \
                aio.scalar(np.linalg.norm(0.5 * (P1 + P2)))

    def _move_gt(self, t_local=None, axis_local=None, angle_deg=0.0):
        """Rigid motion of the GT aircraft, expressed in its LOCAL frame.

        Either translate by ``t_local`` metres or rotate ``angle_deg`` about
        ``axis_local`` through the aircraft centre. GT velocity rotates with
        the body; GT 2D projections and range are re-derived.
        """
        if any(self.point3d(el, "GT") is None for el in KEYPOINTS):
            return
        self._push_undo()
        frame = AircraftFrame.from_doc(self.doc)
        c3d = self.doc["Coordinates_3D"]
        if t_local is not None:
            d = frame.R @ np.asarray(t_local, dtype=float)
            for el in KEYPOINTS:
                c3d[el]["GT"] = aio.vec3(self.point3d(el, "GT") + d)
        else:
            Rot = _rotation_about(frame.R @ np.asarray(axis_local, dtype=float),
                                  np.deg2rad(angle_deg))
            C = frame.origin
            for el in KEYPOINTS:
                c3d[el]["GT"] = aio.vec3(C + Rot @ (self.point3d(el, "GT") - C))
            V = self.velocity("GT")
            if V is not None:
                self.doc["Velocity_vector_3D"]["GT"] = aio.vel(Rot @ V)
        self._refresh_gt_derived()
        self.render()
        self.fig.canvas.draw_idle()

    def _shift_wings_gt(self, d_cross):
        """Slide the GT wing pair along the body axis (changes CrossPoint).

        ``d_cross`` is in CrossPoint units (0 = tail, 1 = nose); the result
        is clamped to [0, 1]. A non-rigid GT edit: only P3/P4 move; the body,
        velocity and range stay put, and the wings' GT 2D projections are
        re-derived.
        """
        P1 = self.point3d("P1_tail", "GT")
        P2 = self.point3d("P2_nose", "GT")
        P3w = self.point3d("P3_left_wing", "GT")
        P4w = self.point3d("P4_right_wing", "GT")
        if any(p is None for p in (P1, P2, P3w, P4w)):
            return
        body = P2 - P1
        L2 = float(np.dot(body, body))
        if L2 < 1e-12:
            return
        Wm = 0.5 * (P3w + P4w)
        cur = float(np.dot(Wm - P1, body) / L2)
        new = float(np.clip(cur + d_cross, 0.0, 1.0))
        if abs(new - cur) < 1e-12:
            return                      # already at the clamp limit
        self._push_undo()
        shift = (new - cur) * body
        for el in ("P3_left_wing", "P4_right_wing"):
            self.doc["Coordinates_3D"][el]["GT"] = \
                aio.vec3(self.point3d(el, "GT") + shift)
        self._refresh_gt_derived()
        self.render()
        self.fig.canvas.draw_idle()

    def _scale_wings_gt(self, factor):
        """Scale the GT wingspan about the wings midpoint.

        Span changes by ``factor``; the wings midpoint (and so CrossPoint),
        the body, velocity and range stay put. Clamped at GT_SIZE_MIN.
        """
        P3w = self.point3d("P3_left_wing", "GT")
        P4w = self.point3d("P4_right_wing", "GT")
        if P3w is None or P4w is None:
            return
        span = float(np.linalg.norm(P4w - P3w))
        if span < 1e-12 or factor * span < GT_SIZE_MIN:
            return
        self._push_undo()
        Wm = 0.5 * (P3w + P4w)
        for el, P in (("P3_left_wing", P3w), ("P4_right_wing", P4w)):
            self.doc["Coordinates_3D"][el]["GT"] = \
                aio.vec3(Wm + factor * (P - Wm))
        self._refresh_gt_derived()
        self.render()
        self.fig.canvas.draw_idle()

    def _scale_body_gt(self, factor):
        """Scale the GT body about its midpoint, keeping the wings' station.

        Body length changes by ``factor`` around the (fixed) centre, so the
        range is untouched. The wing pair is shifted so its CrossPoint
        parameter is preserved -- changing the length does not change where
        the wings sit on the fuselage. Clamped at GT_SIZE_MIN.
        """
        P1 = self.point3d("P1_tail", "GT")
        P2 = self.point3d("P2_nose", "GT")
        P3w = self.point3d("P3_left_wing", "GT")
        P4w = self.point3d("P4_right_wing", "GT")
        if any(p is None for p in (P1, P2, P3w, P4w)):
            return
        body = P2 - P1
        L2 = float(np.dot(body, body))
        if L2 < 1e-12 or factor * np.sqrt(L2) < GT_SIZE_MIN:
            return
        self._push_undo()
        C = 0.5 * (P1 + P2)
        t = float(np.dot(0.5 * (P3w + P4w) - P1, body) / L2)   # wings station
        P1n, P2n = C + factor * (P1 - C), C + factor * (P2 - C)
        self.doc["Coordinates_3D"]["P1_tail"]["GT"] = aio.vec3(P1n)
        self.doc["Coordinates_3D"]["P2_nose"]["GT"] = aio.vec3(P2n)
        shift = (P1n + t * (P2n - P1n)) - 0.5 * (P3w + P4w)
        for el, P in (("P3_left_wing", P3w), ("P4_right_wing", P4w)):
            self.doc["Coordinates_3D"][el]["GT"] = aio.vec3(P + shift)
        self._refresh_gt_derived()
        self.render()
        self.fig.canvas.draw_idle()

    def _on_key_edit(self, k):
        s, r = GT_MOVE_STEP, GT_ROT_STEP
        if k == "ctrl+z":
            self._undo_gt()
            return
        if k in ("w", "s"):               # wings slide along the body
            self._shift_wings_gt(GT_CROSS_STEP if k == "w" else -GT_CROSS_STEP)
            return
        if k in ("a", "d"):               # wingspan
            self._scale_wings_gt(GT_SCALE_STEP if k == "d"
                                 else 1.0 / GT_SCALE_STEP)
            return
        if k in ("q", "e"):               # body length
            self._scale_body_gt(GT_SCALE_STEP if k == "e"
                                else 1.0 / GT_SCALE_STEP)
            return
        if k in ("0", "home"):            # reset camera to the entry view
            view = self._view3d_aircraft45()
            if view is not None:
                h = self._home3d
                self.ax3d.view_init(**view)
                self.ax3d.set_xlim(h["xlim"])
                self.ax3d.set_ylim(h["ylim"])
                self.ax3d.set_zlim(h["zlim"])
                self.fig.canvas.draw_idle()
            return
        trans = {"left": [-s, 0, 0], "right": [s, 0, 0],
                 "up": [0, 0, s], "down": [0, 0, -s],
                 "+": [0, s, 0], "=": [0, s, 0],
                 "-": [0, -s, 0], "_": [0, -s, 0]}
        rots = {"shift+left": ([0, 0, 1], +r),    # yaw: nose to the left
                "shift+right": ([0, 0, 1], -r),
                "shift+up": ([1, 0, 0], +r),      # pitch: nose up
                "shift+down": ([1, 0, 0], -r),
                "ctrl+right": ([0, 1, 0], +r),    # roll: right wing down
                "ctrl+left": ([0, 1, 0], -r)}
        if k in trans:
            self._move_gt(t_local=trans[k])
        elif k in rots:
            axis, ang = rots[k]
            self._move_gt(axis_local=axis, angle_deg=ang)

    def _on_key(self, event):
        if event.key is None:
            return
        if self.view == "edit":
            self._on_key_edit(event.key)
            return
        if self.view == "trajectory":
            if event.key == " ":                 # toggle absolute / GT-diff mode
                self._traj_diff = not self._traj_diff
                self.render()
                self.fig.canvas.draw_idle()
            return
        if self.view not in ("3d", "results"):
            return
        k, ax = event.key, self.ax3d
        if k in ("0", "home"):
            self._reset3d()
        elif k in VIEW3D_PRESETS:
            ax.view_init(**VIEW3D_PRESETS[k])
        elif k == "4":
            view = self._view3d_aircraft45()
            if view is None:
                return
            ax.view_init(**view)
        elif k == "left":
            self._pan3d(-1, 0)
        elif k == "right":
            self._pan3d(1, 0)
        elif k == "up":
            self._pan3d(0, 1)
        elif k == "down":
            self._pan3d(0, -1)
        elif k == "shift+left":
            ax.view_init(ax.elev, ax.azim - VIEW3D_ROT_STEP, ax.roll)
        elif k == "shift+right":
            ax.view_init(ax.elev, ax.azim + VIEW3D_ROT_STEP, ax.roll)
        elif k == "shift+up":
            ax.view_init(ax.elev + VIEW3D_ROT_STEP, ax.azim, ax.roll)
        elif k == "shift+down":
            ax.view_init(ax.elev - VIEW3D_ROT_STEP, ax.azim, ax.roll)
        elif k in ("+", "="):
            self._zoom3d(VIEW3D_ZOOM_STEP)
        elif k in ("-", "_"):
            self._zoom3d(1.0 / VIEW3D_ZOOM_STEP)
        else:
            return
        self.fig.canvas.draw_idle()

    def _on_scroll(self, event):
        if self.view not in ("3d", "edit", "results") \
                or event.inaxes is not self.ax3d:
            return
        self._zoom3d(VIEW3D_ZOOM_STEP if event.button == "up"
                     else 1.0 / VIEW3D_ZOOM_STEP)
        self.fig.canvas.draw_idle()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    viewer = AircraftViewer(path)
    viewer.build_figure()
    plt.show()


if __name__ == "__main__":
    main()
