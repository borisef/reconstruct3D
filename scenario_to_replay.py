#!/usr/bin/env python3
"""Convert a reconstruct3D "Save All" scenario JSON into replayScenario CSVs.

Reads the combined scenario document written by the GUI's Save All button
(``GUI/viewer.py`` ``_build_scenario_output``) and emits ``primitives.csv`` +
``poses.csv`` for the rerun-based ``replayScenario`` project. Each frame draws:

  * the camera as a small pyramid at the origin,
  * the optical axis as a segment from the camera to the aircraft centre,
  * the ground-truth aircraft as a schematic skeleton (one colour),
  * the 3D solution (filtered if present, else computed) as a skeleton (another
    colour),
  * optionally the matched prototype as a skeleton (skipped on UNKNOWN frames).

By default the scene is drawn with reconstruct3D's pinhole-scheme normalization
(mirrors ``GUI/viewer.py`` ``_scheme_anchor`` / ``map3d``, see SCHEME_* there):
the real geometry (aircraft kilometres down +Z, metres-wide skeleton) is not
viewable to scale. ``--metric`` keeps true metres instead.

Standalone CLI; no GUI/matplotlib import. Run, e.g.::

    python3 scenario_to_replay.py outputs/TEST4_scenario_reconstruct.json \
        --outdir ../replayScenario/data/scene --stride 10
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aircraft_io as aio                      # noqa: E402
from aircraft_frame import AircraftFrame       # noqa: E402
import prototype_based_matching as pbm         # noqa: E402

# Pinhole-scheme constants (match GUI/viewer.py:175-177).
SCHEME_FV = 1.0
SCHEME_HALF_FOV = math.radians(45.0 / 2)
SCHEME_SPAN = 0.85

# Keypoint order used for the solution/prototype skeletons.
SOL_KP = ["tail", "nose", "left_wing", "right_wing"]

# Colours (r, g, b in 0..1).
COL_CAMERA = (0.60, 0.60, 0.62)
COL_AXIS = (0.45, 0.45, 0.55)
COL_GT = (0.15, 0.70, 0.20)     # green
COL_SOL = (0.90, 0.30, 0.15)    # orange-red
COL_SOL2 = (0.95, 0.75, 0.10)   # yellow (filtered, only in --source both)
COL_PROTO = (0.25, 0.50, 0.95)  # blue

# Primitive ids.
ID_CAMERA, ID_AXIS, ID_GT, ID_SOL, ID_SOL2, ID_PROTO = 1, 2, 3, 4, 5, 6


def _vec(entry):
    """A keypoint list -> np.array(3), or None when the entry is missing/null."""
    if entry is None:
        return None
    return np.asarray(entry, dtype=float)


def _intrinsics(cam):
    """(fx, fy, cx, cy, W, H) from a Save All ``camera`` block {H, W, FOV_H, FOV_V}.

    FOV_H/FOV_V are in degrees (see GUI/viewer.py:323,427).
    """
    W, H = float(cam["W"]), float(cam["H"])
    cx, cy = W / 2.0, H / 2.0
    fx = (W / 2.0) / math.tan(math.radians(float(cam["FOV_H"])) / 2.0)
    fy = (H / 2.0) / math.tan(math.radians(float(cam["FOV_V"])) / 2.0)
    return fx, fy, cx, cy, W, H


def _make_anchor(gt, intr):
    """Per-frame pinhole-scheme anchor from the GT keypoints (or None in metric mode).

    Mirrors GUI/viewer.py ``_scheme_anchor``: aircraft centre at ``Qc = 2*(ray hit)``,
    uniform ``s_air`` so the drawn wingspan is ~SCHEME_SPAN.
    """
    fx, fy, cx, cy, W, H = intr
    a = SCHEME_FV * math.tan(SCHEME_HALF_FOV)
    b = a * H / W
    C3 = 0.5 * (gt["tail"] + gt["nose"])
    span = float(np.linalg.norm(gt["right_wing"] - gt["left_wing"]))
    s_air = SCHEME_SPAN * SCHEME_FV / span if span > 1e-9 else 1.0
    c_px = aio.project_pixel(C3, fx, fy, cx, cy)
    hit = np.array([(c_px[0] - cx) / (W / 2.0) * a,
                    (c_px[1] - cy) / (H / 2.0) * b, SCHEME_FV])
    return {"a": a, "b": b, "C3": C3, "s_air": s_air, "Qc": 2.0 * hit}


def _map_point(P, anchor, intr):
    """Camera-frame point -> virtual scene point (mirrors GUI/viewer.py ``map3d``)."""
    if anchor is None:                       # --metric: true metres, drawn as-is
        return np.asarray(P, dtype=float)
    fx, fy, cx, cy, W, H = intr
    P = np.asarray(P, dtype=float)
    Q_aff = anchor["Qc"] + anchor["s_air"] * (P - anchor["C3"])
    if P[2] > 1e-9 and Q_aff[2] > 1e-9:
        px = aio.project_pixel(P, fx, fy, cx, cy)
        hit = np.array([(px[0] - cx) / (W / 2.0) * anchor["a"],
                        (px[1] - cy) / (H / 2.0) * anchor["b"], SCHEME_FV])
        return hit * (Q_aff[2] / SCHEME_FV)
    return Q_aff


def _camera_pyramid(intr, metric, ref_depth):
    """Static (apex + 4 image-plane corners) pyramid vertices in the drawn frame."""
    fx, fy, cx, cy, W, H = intr
    if metric:
        # Image-plane extents at the chosen depth, from the real intrinsics.
        d = ref_depth
        a = d * (W / 2.0) / fx
        b = d * (H / 2.0) / fy
        z = d
    else:
        a = SCHEME_FV * math.tan(SCHEME_HALF_FOV)
        b = a * H / W
        z = SCHEME_FV
    apex = np.array([0.0, 0.0, 0.0])
    corners = [np.array([-a, -b, z]), np.array([a, -b, z]),
               np.array([a, b, z]), np.array([-a, b, z])]
    return [apex] + corners


def _pack(points):
    """Pack an iterable of 3-vectors into 'x y z|x y z|...' for poses.csv."""
    return "|".join(" ".join(f"{c:.6f}" for c in p) for p in points)


def _prototype_points(sol_pts, L1, L2, alpha):
    """Prototype keypoints in the camera frame, posed to the solution's frame.

    Builds the canonical planar template (``pbm.real_points``) centred at the
    aircraft centre, then maps it to camera coordinates with an ``AircraftFrame``
    fitted to the solution keypoints. Returns [tail, nose, left_wing, right_wing].
    """
    frame = AircraftFrame.from_points(sol_pts["tail"], sol_pts["nose"],
                                      sol_pts["left_wing"], sol_pts["right_wing"])
    rp = pbm.real_points(L1, L2, alpha)       # [tail, nose, left, right] in 2D
    cy = 0.5 * (rp[0, 1] + rp[1, 1])          # body-centre y (centre at origin)
    local = np.zeros((4, 3))
    local[:, 0] = -rp[:, 0]                   # frame +X = left->right; real_points +x = left
    local[:, 1] = rp[:, 1] - cy               # frame +Y = tail->nose
    world = frame.to_world(local)
    return {k: world[j] for j, k in enumerate(SOL_KP)}


def rigid_fit(src, dst):
    """Proper rigid transform (R, t) mapping ``src`` onto ``dst`` (Kabsch).

    ``src``/``dst`` are (N, 3) arrays of corresponding points. Returns (R, t) with
    ``dst ~= src @ R.T + t`` and ``det(R) = +1``. Used to recover the camera's
    world pose from the GT keypoints (camera frame) vs their world coordinates.
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    U, _S, Vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    t = mu_d - R @ mu_s
    return R, t


def similarity_fit(src, dst):
    """Similarity transform (s, R, t) mapping ``src`` onto ``dst`` (Umeyama, 3D).

    Returns scale ``s``, proper rotation ``R`` and translation ``t`` with
    ``dst ~= s*(src @ R.T) + t``. Used to pose a prototype mesh (its own local
    keypoints) onto the detected aircraft keypoints.
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    n = len(src)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    Xs, Xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd((Xd.T @ Xs) / n)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    var_s = (Xs ** 2).sum() / n
    s = float((S * np.array([1.0, 1.0, d])).sum() / var_s) if var_s > 0 else 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def _rotvec(R):
    """Rotation matrix -> Rodrigues rotation vector (axis * angle)."""
    R = np.asarray(R, float)
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if ang < 1e-8:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return axis / (2.0 * math.sin(ang)) * ang


def _align_rotation(a, b):
    """Smallest rotation taking direction ``a`` onto direction ``b`` (3x3)."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -1.0 + 1e-12:                       # opposite: half-turn about any normal
        n = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(n) < 1e-6:
            n = np.cross(a, [0.0, 1.0, 0.0])
        n /= np.linalg.norm(n)
        return 2.0 * np.outer(n, n) - np.eye(3)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


# Keypoints used for the world GT skeleton and its edges (fuselage, wing, fin).
WORLD_GT_KP = ["tail", "nose", "left_wing", "right_wing", "tail_top"]
# Keypoint order for fitting a prototype mesh onto the solution.
MESH_KP = ["nose", "tail", "left_wing", "right_wing"]
# First id for dynamically-added prototype mesh primitives.
ID_MESH_BASE = 10
# Poses-CSV columns (mesh rows use tx..rz; polyline rows use points).
WORLD_POSE_COLS = ["timestamp", "primitive_id", "points",
                   "tx", "ty", "tz", "rx", "ry", "rz"]


def _scale_about_center(pts, center, k):
    """Scale an iterable of world points about ``center`` by factor ``k``."""
    c = np.asarray(center, float)
    return [c + k * (np.asarray(p, float) - c) for p in pts]


def _fin_tip(pts, fin_len):
    """Synthetic vertical-stabilizer tip for a 4-keypoint skeleton.

    The solvers reconstruct only tail/nose/left_wing/right_wing (coplanar), so a
    bare skeleton reads the same upside-down. This adds a fin at the tail along the
    aircraft's own "up" axis (``up = (right-left) x (nose-tail)``, the
    AircraftFrame Z), which points *down* when the reconstruction is flipped --
    making the orientation legible. Returns the tip point (tail if degenerate).
    """
    tail = np.asarray(pts["tail"], float)
    body = np.asarray(pts["nose"], float) - tail
    wing = np.asarray(pts["right_wing"], float) - np.asarray(pts["left_wing"], float)
    up = np.cross(wing, body)
    nrm = np.linalg.norm(up)
    return tail if nrm < 1e-9 else tail + fin_len * (up / nrm)


def build_world_replay(frames, outdir, aircraft_scale=200.0, radius=0.0):
    """Write world-frame replay CSVs (primitives.csv + poses.csv) to ``outdir``.

    ``frames`` is a list of per-frame dicts, each with:
      ``t`` (float time), ``cam_pos`` (3,), ``cam_R`` (3x3 camera->world rotation),
      ``gt`` ({kp: world vec3}, must have tail/nose/left_wing/right_wing, optional
      tail_top/center), optional ``solution`` ({kp: world vec3} over SOL_KP),
      optional ``prototype`` (skeleton {kp: world vec3}), and optional ``mesh``
      ({name, mesh_path, local: {kp: mesh-local vec3}}) to draw the matched
      prototype as a 3D mesh posed onto the solution.

    The camera stays at its (fixed) ``cam_pos`` and only rotates via ``cam_R`` (the
    gimbal); the aircraft moves along its world trajectory. Skeletons are enlarged
    by ``aircraft_scale`` about their own centre for visibility (so is the mesh);
    the optical axis ends at the boresight's miss of the GT centre enlarged by the
    same factor, and the camera pyramid (half the plane's size) points along that
    drawn axis, so the two move together.

    Returns (n_primitives, n_pose_rows, n_frames).
    """
    have_sol = any(f.get("solution") for f in frames)
    have_proto = any(f.get("prototype") for f in frames)

    # Camera pyramid sized to half the drawn plane (schematic ~40 deg cone, not the
    # real, extremely narrow FOV which would collapse to a needle).
    first_gt = next((f["gt"] for f in frames if f.get("gt")), None)
    plane_len = 1.0
    if first_gt is not None:
        body = np.linalg.norm(np.asarray(first_gt["nose"], float) -
                              np.asarray(first_gt["tail"], float))
        span = np.linalg.norm(np.asarray(first_gt["right_wing"], float) -
                              np.asarray(first_gt["left_wing"], float))
        plane_len = aircraft_scale * max(float(body), float(span), 1e-6)
    pyr = 0.5 * plane_len                      # pyramid depth = half the plane
    hb = 0.4 * pyr                             # base half-extent (schematic)
    pyr_local = np.array([[0.0, 0.0, 0.0],
                          [-hb, -hb, pyr], [hb, -hb, pyr],
                          [hb, hb, pyr], [-hb, hb, pyr]])

    primitives = [
        {"id": ID_CAMERA, "type": "polyline", "color_r": COL_CAMERA[0],
         "color_g": COL_CAMERA[1], "color_b": COL_CAMERA[2], "label": "camera",
         "edges": "0-1|0-2|0-3|0-4|1-2|2-3|3-4|4-1", "radius": radius},
        {"id": ID_AXIS, "type": "polyline", "color_r": COL_AXIS[0],
         "color_g": COL_AXIS[1], "color_b": COL_AXIS[2], "label": "optical axis",
         "edges": "0-1", "radius": radius},
        {"id": ID_GT, "type": "polyline", "color_r": COL_GT[0],
         "color_g": COL_GT[1], "color_b": COL_GT[2], "label": "GT",
         "edges": "0-1|2-3|0-4", "radius": radius},
    ]
    if have_sol:
        primitives.append(
            {"id": ID_SOL, "type": "polyline", "color_r": COL_SOL[0],
             "color_g": COL_SOL[1], "color_b": COL_SOL[2], "label": "solution",
             "edges": "0-1|2-3|0-4", "radius": radius})   # + synthetic fin
    if have_proto:
        primitives.append(
            {"id": ID_PROTO, "type": "polyline", "color_r": COL_PROTO[0],
             "color_g": COL_PROTO[1], "color_b": COL_PROTO[2],
             "label": "prototype", "edges": "0-1|2-3|0-4", "radius": radius})

    poses = []

    def add_poly(t, pid, points):
        poses.append({"timestamp": f"{t:.6f}", "primitive_id": pid,
                      "points": _pack(points)})

    def add_mesh_pose(t, pid, trans, rotvec):
        poses.append({"timestamp": f"{t:.6f}", "primitive_id": pid, "points": "",
                      "tx": f"{trans[0]:.6f}", "ty": f"{trans[1]:.6f}",
                      "tz": f"{trans[2]:.6f}", "rx": f"{rotvec[0]:.6f}",
                      "ry": f"{rotvec[1]:.6f}", "rz": f"{rotvec[2]:.6f}"})

    # Prototype meshes: one primitive per distinct matched model; collect their
    # scales to set a single (static) mesh scale per model.
    mesh_ids, mesh_info, mesh_scales = {}, {}, {}

    for f in frames:
        t = float(f["t"])
        cam_pos = np.asarray(f["cam_pos"], float)
        R = np.asarray(f["cam_R"], float)
        gt = f["gt"]
        center = gt.get("center")
        if center is None:
            center = 0.5 * (gt["tail"] + gt["nose"])
        center = np.asarray(center, float)

        # Optical axis along the camera's true boresight (carries the noisy
        # lock-deltas, so it does not sit dead-centre on the aircraft). The tiny
        # miss is enlarged about the GT centre by the same factor as the aircraft
        # so the noisy lock is visible at the drawn scale.
        los = center - cam_pos
        rng = float(np.linalg.norm(los))
        boresight = R @ np.array([0.0, 0.0, 1.0])
        hit = cam_pos + rng * boresight
        hit_vis = center + aircraft_scale * (hit - center)
        # The pyramid points along the drawn (enlarged) axis, keeping the
        # gimbal's roll about it. Along the true boresight it would follow the
        # GT centre (TEST6 miss ~0.003 deg) and look static next to the axis.
        R_vis = R
        if np.linalg.norm(hit_vis - cam_pos) > 1e-9:
            R_vis = _align_rotation(boresight, hit_vis - cam_pos) @ R
        add_poly(t, ID_CAMERA, [cam_pos + R_vis @ v for v in pyr_local])
        add_poly(t, ID_AXIS, [cam_pos, hit_vis])
        # All aircraft skeletons/mesh are enlarged about the COMMON GT centre, so
        # the GT-vs-solution difference (dominated by the along-LOS range error)
        # is preserved and scaled -- matching the View: 3D results comparison --
        # instead of being cancelled by per-shape centring.
        gt_tip = gt.get("tail_top")
        gt_pts = [gt["tail"], gt["nose"], gt["left_wing"], gt["right_wing"],
                  gt_tip if gt_tip is not None else gt["tail"]]
        add_poly(t, ID_GT, _scale_about_center(gt_pts, center, aircraft_scale))
        # Fin length for the synthetic stabilizers: match GT's when available.
        fin_len = (float(np.linalg.norm(np.asarray(gt_tip, float) - gt["tail"]))
                   if gt_tip is not None
                   else 0.2 * float(np.linalg.norm(gt["nose"] - gt["tail"])))

        sol = f.get("solution")
        if have_sol and sol:
            sol_pts = [sol[k] for k in SOL_KP] + [_fin_tip(sol, fin_len)]
            add_poly(t, ID_SOL,
                     _scale_about_center(sol_pts, center, aircraft_scale))
        if have_proto and f.get("prototype"):
            p = f["prototype"]
            proto_pts = [p[k] for k in SOL_KP] + [_fin_tip(p, fin_len)]
            add_poly(t, ID_PROTO,
                     _scale_about_center(proto_pts, center, aircraft_scale))

        # Matched prototype mesh: fit its local keypoints onto the (enlarged)
        # solution keypoints, emit a rigid pose; the static scale comes later.
        mesh = f.get("mesh")
        if mesh and sol:
            name = mesh["name"]
            if name not in mesh_ids:
                mesh_ids[name] = ID_MESH_BASE + len(mesh_ids)
                mesh_info[name] = mesh
                mesh_scales[name] = []
            tgt = _scale_about_center([sol[k] for k in MESH_KP], center,
                                      aircraft_scale)
            src = [mesh["local"][k] for k in MESH_KP]
            s, Rm, tm = similarity_fit(src, tgt)
            mesh_scales[name].append(s)
            add_mesh_pose(t, mesh_ids[name], tm, _rotvec(Rm))

    for name, pid in mesh_ids.items():
        info = mesh_info[name]
        scale = float(np.mean(mesh_scales[name])) if mesh_scales[name] else 1.0
        primitives.append({
            "id": pid, "type": "mesh", "mesh_path": info["mesh_path"],
            "scale": f"{scale:.6f}", "color_r": COL_PROTO[0],
            "color_g": COL_PROTO[1], "color_b": COL_PROTO[2], "label": name})

    os.makedirs(outdir, exist_ok=True)
    prim_path = os.path.join(outdir, "primitives.csv")
    pose_path = os.path.join(outdir, "poses.csv")
    prim_cols = ["id", "type", "color_r", "color_g", "color_b", "label",
                 "edges", "radius", "mesh_path", "scale"]
    _write_csv(prim_path, primitives, prim_cols)
    _write_csv(pose_path, poses, WORLD_POSE_COLS)
    n_frames = len({r["timestamp"] for r in poses})
    return len(primitives), len(poses), n_frames


def _read_solution(doc, i, source):
    """Chosen solution keypoints for frame ``i`` as {kp: vec3}, or None if incomplete.

    ``source`` is one of the computed/filtered block keys; returns None when the
    block is absent or any of the four keypoints is null.
    """
    block = doc.get(source)
    if not block or i >= len(block):
        return None
    entry = block[i]
    pts = {}
    for k in SOL_KP:
        v = _vec(entry.get(k))
        if v is None:
            return None
        pts[k] = v
    return pts


def convert(doc, args):
    """Build (primitives rows, poses rows) from a loaded Save All document."""
    cam = doc.get("camera")
    if not cam:
        raise ValueError("Input JSON has no 'camera' block; not a Save All scenario.")
    intr = _intrinsics(cam)
    metric = args.metric

    gt_all = doc["coords_wrt_camera"]
    n = len(gt_all)

    # Solution source selection.
    have_filtered = bool(doc.get("filtered_coord_wrt_camera"))
    sources = []   # list of (block_key, primitive_id, colour, label)
    if args.source == "computed":
        sources = [("computed_coord_wrt_camera", ID_SOL, COL_SOL, "solution")]
    elif args.source == "filtered":
        sources = [("filtered_coord_wrt_camera", ID_SOL, COL_SOL, "solution (filtered)")]
    elif args.source == "both":
        sources = [("computed_coord_wrt_camera", ID_SOL, COL_SOL, "solution (computed)")]
        if have_filtered:
            sources.append(("filtered_coord_wrt_camera", ID_SOL2, COL_SOL2,
                            "solution (filtered)"))
    else:  # auto
        if have_filtered:
            sources = [("filtered_coord_wrt_camera", ID_SOL, COL_SOL,
                        "solution (filtered)")]
        else:
            sources = [("computed_coord_wrt_camera", ID_SOL, COL_SOL, "solution")]
    # The solution frame used for prototype posing (first listed).
    proto_source = sources[0][0]

    # Prototype availability.
    pm = None if args.no_prototype else doc.get("prototype_match")
    proto_dims = {}
    labels = []
    if pm:
        proto_dims = {p["name"]: p for p in pm.get("prototypes", [])}
        labels = [e["label"] for e in pm.get("labels", [])]

    # Timestamps.
    times = doc.get("frame_times_s")
    if not times or len(times) < n:
        times = [i / float(args.fps) for i in range(n)]

    # Reference depth for the metric-mode pyramid: a fraction of a typical range.
    ref_depth = SCHEME_FV
    if metric:
        zs = [c[2] for c in (_vec(g.get("center")) for g in gt_all)
              if c is not None and c[2] > 0]
        ref_depth = 0.1 * float(np.median(zs)) if zs else 100.0

    pyramid = _camera_pyramid(intr, metric, ref_depth)

    # ---- primitives.csv rows ----
    primitives = []

    def add_prim(pid, label, color, edges):
        primitives.append({
            "id": pid, "type": "polyline",
            "color_r": color[0], "color_g": color[1], "color_b": color[2],
            "label": label, "edges": edges, "radius": args.radius})

    add_prim(ID_CAMERA, "camera", COL_CAMERA,
             "0-1|0-2|0-3|0-4|1-2|2-3|3-4|4-1")
    add_prim(ID_AXIS, "optical axis", COL_AXIS, "0-1")
    add_prim(ID_GT, "GT", COL_GT, "0-1|2-3|0-4")       # fuselage, wing, fin
    for _key, pid, color, label in sources:
        add_prim(pid, label, color, "0-1|2-3")
    if pm:
        add_prim(ID_PROTO, "prototype", COL_PROTO, "0-1|2-3")

    # ---- poses.csv rows ----
    poses = []

    def add_pose(t, pid, points):
        poses.append({"timestamp": f"{t:.6f}", "primitive_id": pid,
                      "points": _pack(points)})

    for i in range(0, n, args.stride):
        t = float(times[i])
        g = gt_all[i]
        gt = {k: _vec(g.get(k)) for k in ("tail", "nose", "left_wing",
                                          "right_wing", "tail_top", "center")}
        if any(gt[k] is None for k in ("tail", "nose", "left_wing", "right_wing")):
            continue  # GT incomplete -> skip the whole frame
        anchor = None if metric else _make_anchor(gt, intr)

        def M(P):
            return _map_point(P, anchor, intr)

        # Camera pyramid (static vertices, logged every frame so it stays visible).
        add_pose(t, ID_CAMERA, pyramid)

        # GT skeleton: [tail, nose, left, right, tail_top]; fin only if tail_top.
        gt_verts = [M(gt["tail"]), M(gt["nose"]), M(gt["left_wing"]),
                    M(gt["right_wing"])]
        gt_verts.append(M(gt["tail_top"]) if gt["tail_top"] is not None
                        else M(gt["tail"]))
        add_pose(t, ID_GT, gt_verts)

        # Optical axis: camera apex -> aircraft centre.
        center = gt["center"] if gt["center"] is not None else \
            0.5 * (gt["tail"] + gt["nose"])
        add_pose(t, ID_AXIS, [np.array([0.0, 0.0, 0.0]), M(center)])

        # Solution skeleton(s).
        for key, pid, _color, _label in sources:
            sol = _read_solution(doc, i, key)
            if sol is None:
                continue
            add_pose(t, pid, [M(sol[k]) for k in SOL_KP])

        # Prototype skeleton (only on classified frames; vanishes otherwise).
        if pm:
            label = labels[i] if i < len(labels) else None
            sol = _read_solution(doc, i, proto_source)
            if label and label != "UNKNOWN" and label in proto_dims and sol:
                pdm = proto_dims[label]
                pp = _prototype_points(sol, pdm["L1"], pdm["L2"], pdm["alpha"])
                add_pose(t, ID_PROTO, [M(pp[k]) for k in SOL_KP])

    return primitives, poses


def _write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", help="Save All scenario JSON (input)")
    ap.add_argument("--outdir", default="../replayScenario/data/scene",
                    help="output directory for primitives.csv + poses.csv")
    ap.add_argument("--metric", action="store_true",
                    help="true metres instead of the pinhole-scheme normalization")
    ap.add_argument("--source", choices=["auto", "computed", "filtered", "both"],
                    default="auto",
                    help="which 3D solution to draw (auto = filtered if present)")
    ap.add_argument("--stride", type=int, default=1,
                    help="keep every Nth frame (default 1)")
    ap.add_argument("--no-prototype", action="store_true",
                    help="skip the matched-prototype overlay")
    ap.add_argument("--fps", type=float, default=20.0,
                    help="frame rate used only when the JSON lacks frame_times_s")
    ap.add_argument("--radius", type=float, default=0.0,
                    help="drawn line width (0 = thin default)")
    args = ap.parse_args(argv)

    doc = aio.load_json(args.json)
    primitives, poses = convert(doc, args)

    os.makedirs(args.outdir, exist_ok=True)
    prim_path = os.path.join(args.outdir, "primitives.csv")
    pose_path = os.path.join(args.outdir, "poses.csv")
    _write_csv(prim_path, primitives,
               ["id", "type", "color_r", "color_g", "color_b", "label",
                "edges", "radius"])
    _write_csv(pose_path, poses, ["timestamp", "primitive_id", "points"])

    n_frames = len({r["timestamp"] for r in poses})
    print(f"Wrote {prim_path}  ({len(primitives)} primitives)")
    print(f"Wrote {pose_path}  ({len(poses)} pose rows over {n_frames} frames)")
    print("Replay from the replayScenario project with:\n"
          f"  python3 main.py --primitives {os.path.abspath(prim_path)} "
          f"--poses {os.path.abspath(pose_path)}")


if __name__ == "__main__":
    main()
