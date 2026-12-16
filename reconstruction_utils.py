"""
reconstruction_utils.py

Implementation of every solution in the paper "3D-2D analysis of aircraft".

The aircraft is modeled as a 4-keypoint cross:
    P1 - tail   (body)
    P2 - nose   (body)
    P3 - wingtip (left)
    P4 - wingtip (right)

A calibrated pinhole camera sits at the origin [0, 0, 0]. Every 2D keypoint is
expressed in *normalized* image coordinates (u, v) and defines a ray

    P(lambda) = lambda * (u, v, 1)

The functions below recover the 3D keypoints (and the 6-DOF pose) from these
rays plus two extra pieces of information supplied by the paper's assumptions:
the body/velocity direction vector V and the range D to the target.

All functions are pure: they take and return plain numpy arrays and perform no
I/O. Section references in the docstrings point back to the paper.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


# Which point the measured range D refers to. The paper measures it to the body
# midpoint (P1+P2)/2; some datasets (e.g. inputs/TEST4) give the range to the
# wing midpoint (P3+P4)/2 instead. The two differ by |alpha - 0.5| * L1 along
# the body, which shifts the whole solution along the line of sight if mixed up.
RANGE_REFERENCES = ("body_center", "wing_center")

# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _ray(u, v):
    """Direction (u, v, 1) of the camera ray through a normalized pixel."""
    return np.array([float(u), float(v), 1.0])


def _lstsq(A, b):
    """Least-squares solution of A x = b via the normal equations.

    Mirrors the paper's x = (A^T A)^{-1} A^T b. numpy.linalg.lstsq would be
    numerically preferable, but the explicit normal-equation form is kept to
    match the derivation in the document.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.inv(A.T @ A) @ A.T @ b


# --------------------------------------------------------------------------- #
# Appendix: camera helpers
# --------------------------------------------------------------------------- #
def focal_length_from_fov(W_pixel, fov, S=1.0):
    """Focal length from field of view (Appendix).

    f = W * S / (2 * tan(FOV / 2))

    Parameters
    ----------
    W_pixel : float
        Image width in pixels.
    fov : float
        Horizontal field of view in radians.
    S : float
        Pixel size. The paper works in pixels, so S = 1 and f comes out in
        pixels.
    """
    return W_pixel * S / (2.0 * np.tan(fov / 2.0))


def normalize_coords(x_pixel, y_pixel, cx, cy, f):
    """Convert pixel coordinates to normalized coordinates (Appendix).

    (u, v) = ((x_pixel - cx) / f, (y_pixel - cy) / f)

    with cx = W_pixel / 2, cy = H_pixel / 2 for a symmetric camera.
    """
    u = (x_pixel - cx) / f
    v = (y_pixel - cy) / f
    return np.array([u, v])


# --------------------------------------------------------------------------- #
# Body of aircraft - Solution #1 (direction first, then range)
# --------------------------------------------------------------------------- #
def body_solution1(u1, v1, u2, v2, V, D):
    """Recover body endpoints P1, P2 - Solution #1 (paper p.4-5).

    The body vector M = P2 - P1 is parallel to V, i.e. M = s * V for some
    scalar s. Writing P1 = lambda1 (u1, v1, 1) and P2 = lambda2 (u2, v2, 1)
    and letting lambda_tilde_i = lambda_i / s gives the 3x2 linear system

        [ u2  -u1 ] [ lambda_tilde_2 ]   [ Vx ]
        [ v2  -v1 ] [ lambda_tilde_1 ] = [ Vy ]
        [  1   -1 ]                       [ Vz ]

    solved by least squares. The range D to the midpoint then fixes the scale
    s = 2D / ||a||, after which lambda_i = s * lambda_tilde_i.

    Parameters
    ----------
    u1, v1, u2, v2 : float
        Normalized coordinates of tail (P1) and nose (P2).
    V : array_like, shape (3,)
        Body / velocity direction vector (Vx, Vy, Vz).
    D : float
        Range from the camera to the body midpoint.

    Returns
    -------
    P1, P2 : ndarray, shape (3,)
    """
    V = np.asarray(V, dtype=float)

    A = np.array([
        [u2, -u1],
        [v2, -v1],
        [1.0, -1.0],
    ])
    # [lambda_tilde_2, lambda_tilde_1]
    lam2_t, lam1_t = _lstsq(A, V)

    # Midpoint direction a = lam1_t * (u1,v1,1) + lam2_t * (u2,v2,1).
    a = lam1_t * _ray(u1, v1) + lam2_t * _ray(u2, v2)
    # 0.5 * s * ||a|| = D  ->  s = 2D / ||a||.
    s = 2.0 * D / np.linalg.norm(a)

    lam1 = s * lam1_t
    lam2 = s * lam2_t

    P1 = lam1 * _ray(u1, v1)
    P2 = lam2 * _ray(u2, v2)
    return P1, P2


# --------------------------------------------------------------------------- #
# Body of aircraft - Solution #2 (range first, then direction)
# --------------------------------------------------------------------------- #
def body_solution2(u1, v1, u2, v2, V, D):
    """Recover body endpoints P1, P2 - Solution #2 (paper p.5-7).

    Start from the 2D body midpoint, push it out along its ray to the depth
    fixed by the range D, giving the 3D midpoint Pm. Then build a symmetric
    3D segment of unknown half-length h along V that meets rays 1 and 2
    (the paper's corrected sign, so h > 0 for a tail->nose V):

        P1 = Pm - V h      (tail)
        P2 = Pm + V h      (nose)

    This yields 6 equations in 3 unknowns (lambda1, lambda2, h):

        [ u1  0   Vx ]                 [ Xm ]
        [ v1  0   Vy ] [ lambda1 ]     [ Ym ]
        [  1  0   Vz ] [ lambda2 ]  =  [ Zm ]
        [  0  u2 -Vx ] [    h    ]     [ Xm ]
        [  0  v2 -Vy ]                 [ Ym ]
        [  0   1 -Vz ]                 [ Zm ]

    solved by least squares. Pm is the 2D midpoint pushed to range D, so D is
    the range to the BODY midpoint (see body_range_from_wing_range).

    Returns
    -------
    P1, P2 : ndarray, shape (3,)
    """
    V = np.asarray(V, dtype=float)
    Vx, Vy, Vz = V

    # Middle point in 2D, then its ray out to depth fixed by range D.
    um = 0.5 * (u1 + u2)
    vm = 0.5 * (v1 + v2)
    lam_m = D / np.sqrt(um * um + vm * vm + 1.0)
    Pm = lam_m * _ray(um, vm)
    Xm, Ym, Zm = Pm

    A = np.array([
        [u1, 0.0, Vx],
        [v1, 0.0, Vy],
        [1.0, 0.0, Vz],
        [0.0, u2, -Vx],
        [0.0, v2, -Vy],
        [0.0, 1.0, -Vz],
    ])
    b = np.array([Xm, Ym, Zm, Xm, Ym, Zm])
    lam1, lam2, h = _lstsq(A, b)

    P1 = lam1 * _ray(u1, v1)
    P2 = lam2 * _ray(u2, v2)
    return P1, P2


# --------------------------------------------------------------------------- #
# Wings of aircraft
# --------------------------------------------------------------------------- #
def wings_solution(u3, v3, u4, v4, V, D):
    """Recover wingtip endpoints P3, P4 (paper p.7-8).

    The wing segment P3 - P4 is perpendicular to the body direction V, and the
    range to the wing midpoint is D. With d3 = (u3,v3,1), d4 = (u4,v4,1) and

        a = (d3 . V) / (d4 . V)

    the perpendicularity constraint gives lambda4 = lambda3 * a, and the
    distance constraint ||0.5 (lambda3 d3 + lambda4 d4)|| = D reduces to

        lambda3 = 2D / sqrt(d3.d3 + a^2 d4.d4 + 2a d3.d4)

    The same routine works for any left/right pair of symmetric keypoints.

    Returns
    -------
    P3, P4 : ndarray, shape (3,)
    """
    V = np.asarray(V, dtype=float)
    d3 = _ray(u3, v3)
    d4 = _ray(u4, v4)

    a = (d3 @ V) / (d4 @ V)

    d33 = d3 @ d3
    d44 = d4 @ d4
    d34 = d3 @ d4

    lam3 = 2.0 * D / np.sqrt(d33 + a * a * d44 + 2.0 * a * d34)
    lam4 = lam3 * a

    P3 = lam3 * d3
    P4 = lam4 * d4
    return P3, P4


def body_range_from_wing_range(body_fn, P3, P4, D):
    """Range to the body midpoint when the measured range ``D`` is to the wings.

    The sequential body solvers take the range to the body midpoint, while the
    wings solver takes the range to the wing midpoint. When the measurement is
    to the wing midpoint (``range_reference == "wing_center"``) the wings are
    solved with ``D`` directly and the body range follows in closed form:

    ``body_fn(D_body) -> (P1, P2)`` (the chosen body solver) is linear in
    ``D_body``, so solve it once at unit range. The wing crossing on the body is
    the point of that unit-range body line closest to the camera ray through the
    wing midpoint W -- a scale-invariant (purely 2D) quantity, so it is the same
    fraction ``s`` along the body at every range. It must sit at range ``D``:

        D_body = D / || P1(1) + s (P2(1) - P1(1)) ||

    Near nose-on the body line and the ray become parallel and ``s`` is not
    observable; it is then clamped to [0, 1] (bounded error <= L1 / 2).

    Returns
    -------
    D_body : float
    """
    W = 0.5 * (np.asarray(P3, float) + np.asarray(P4, float))
    nW = np.linalg.norm(W)
    P1u, P2u = body_fn(1.0)
    b = P2u - P1u
    bb = float(b @ b)
    if nW < 1e-12 or bb < 1e-18:
        return float(D)
    w = W / nW
    bw = float(b @ w)
    det = bb - bw * bw                     # |b|^2 |w|^2 - (b.w)^2, |w| = 1
    if det <= 1e-12 * bb:                  # body along the ray: s unobservable
        s = 0.5
    else:
        # closest approach of the line P1u + s b to the ray mu w
        s = (bw * float(P1u @ w) - float(P1u @ b)) / det
    s = float(np.clip(s, 0.0, 1.0))
    A1 = P1u + s * b
    nA = np.linalg.norm(A1)
    return float(D) if nA < 1e-12 else float(D) / nA


def correct_velocity_with_2d(V, uv_tail, uv_nose, sigma_uv=None, sigma_v=None,
                             eps=1e-12):
    """Fix a noisy velocity's azimuth about the line of sight from the 2D body axis.

    The velocity points tail->nose along the body, and the body lies -- exactly,
    under perspective -- in the interpretation plane through the camera centre
    and the two body rays ``d1 = (u1, v1, 1)``, ``d2 = (u2, v2, 1)`` (normal
    ``n = d1 x d2``). Decompose ``V`` in the frame (t, n, m): ``m`` the line of
    sight (bisector of the rays), ``t`` in the plane, perpendicular to ``m`` and
    oriented tail->nose. The depth tilt ``V . m`` is invisible to 2D and is kept;
    the rest, of length ``r = hypot(V.t, V.n)``, has an azimuth
    ``delta = atan2(V.n, V.t)`` about ``m`` that the 2D axis measures as 0.

    The azimuths are fused by inverse variance: ``delta' = w * delta`` with
    ``w = var_2D / (var_2D + var_V)``, ``var_2D = (sqrt(2) sigma_uv / |d2 - d1|)^2``
    (endpoint noise across the 2D step) and ``var_V = (sigma_v / sin(theta))^2``
    (direction noise seen as azimuth; ``sin(theta) = r / |V|``). With
    ``sigma_uv`` None or 0 the 2D azimuth replaces the velocity's (w = 0);
    a noisy 2D step on a short or foreshortened body leaves ``V`` nearly
    untouched instead of degrading it. ``|V|`` is preserved.

    ``uv_tail``, ``uv_nose`` are normalized image coordinates; ``sigma_uv`` is
    the keypoint noise in the same units (sigma_px / f), ``sigma_v`` the velocity
    direction noise in radians (None = unknown, the 2D azimuth wins).

    (An earlier version replaced the azimuth about the optical axis -- the
    orthographic approximation -- which adds ~0.5 deg mean error on exact data
    for targets 2.5 deg off-axis.)

    Degenerate geometry (2D step or the velocity's off-LOS part below ``eps``)
    returns ``V`` unchanged.

    Returns
    -------
    V_corrected : ndarray, shape (3,)
    """
    V = np.asarray(V, dtype=float)
    d1 = np.array([uv_tail[0], uv_tail[1], 1.0])
    d2 = np.array([uv_nose[0], uv_nose[1], 1.0])
    step = float(np.linalg.norm(d2 - d1))
    n = np.cross(d1, d2)
    if step < eps or np.linalg.norm(n) < eps:
        return V.copy()
    n = n / np.linalg.norm(n)
    m = _normalize(_normalize(d1) + _normalize(d2))
    t = np.cross(n, m)
    if float(np.dot(t, d2 - d1)) < 0.0:            # orient tail -> nose
        t, n = -t, -n
    cm, ct, cn = float(V @ m), float(V @ t), float(V @ n)
    r = float(np.hypot(ct, cn))
    speed = float(np.linalg.norm(V))
    if r < eps * max(speed, 1.0):
        return V.copy()
    var_2d = 0.0 if not sigma_uv else (np.sqrt(2.0) * sigma_uv / step) ** 2
    if var_2d == 0.0:
        w = 0.0
    elif sigma_v is None:
        w = 0.0
    else:
        var_v = (sigma_v * speed / r) ** 2
        w = var_2d / (var_2d + var_v)
    a = w * float(np.arctan2(cn, ct))
    return r * (np.cos(a) * t + np.sin(a) * n) + cm * m


# --------------------------------------------------------------------------- #
# Joint solution (all four keypoints at once, paper Part II)
# --------------------------------------------------------------------------- #
# Default measurement weights for the joint solve. Only the RATIO sig_uv:sig_v
# matters for the point estimate: it sets how much the fit trusts the keypoints
# relative to the velocity direction. The absolute scale affects only the
# covariance, which this point solver does not return. The caller (main.py)
# normally derives sig_uv from the camera focal length.
JOINT_SIGMA_UV = 1.0e-4            # keypoint noise, normalized image units
JOINT_SIGMA_V = np.deg2rad(1.0)    # velocity-direction noise, radians


def joint_solution(u1, v1, u2, v2, u3, v3, u4, v4, V, D,
                   sig_uv=JOINT_SIGMA_UV, sig_v=JOINT_SIGMA_V,
                   range_reference="body_center"):
    """Recover all four keypoints jointly (paper Part II, "Joint solution").

    Instead of solving the body and the wings separately, fit one parametric
    aircraft model -- body length L1, wingspan L2, wing attachment point alpha
    (0 = tail .. 1 = nose) and 6-DOF pose (R, t with ||t|| = D) -- so that its
    projection matches the four measured normalized keypoints and its body axis
    matches the velocity, in a single least-squares problem. This couples the
    body and the wings (they share one pose), averages the keypoint and
    velocity noise, and -- unlike the sequential wings solver -- does not
    assume the wings are attached at the body midpoint.

    Parameters mirror the sequential solvers: normalized coordinates of the
    four keypoints (tail, nose, left tip, right tip), the body/velocity
    direction V, and the range D to the reference point ``range_reference``
    (``"body_center"`` = body midpoint, the paper's convention, or
    ``"wing_center"`` = wing midpoint). ``sig_uv`` (normalized
    image units) and ``sig_v`` (radians) weight the keypoint and velocity
    residuals; only their ratio affects the result. The initial guess is the
    closed-form sequential solution (body #2 + wings), refined by
    Levenberg-Marquardt.

    Returns
    -------
    P1, P2, P3, P4 : ndarray, shape (3,)
    """
    if range_reference not in RANGE_REFERENCES:
        raise ValueError(f"range_reference must be one of {RANGE_REFERENCES}, "
                         f"got {range_reference!r}")
    Vhat = _normalize(V)
    uv = np.array([[u1, v1], [u2, v2], [u3, v3], [u4, v4]], dtype=float)

    def local_points(L1, L2, alpha):
        yw = (alpha - 0.5) * L1            # wing station along the body axis
        P = np.array([[0.0, -L1 / 2.0, 0.0], [0.0, L1 / 2.0, 0.0],
                      [-L2 / 2.0, yw, 0.0], [L2 / 2.0, yw, 0.0]])
        if range_reference == "wing_center":
            P[:, 1] -= yw                  # origin at the wing midpoint
        return P

    def pose(theta):
        R = Rotation.from_rotvec(theta[:3]).as_matrix()
        c = _ray(theta[3], theta[4])
        t = D * c / np.linalg.norm(c)      # range is a hard constraint: |t| = D
        return R, t

    def points(theta):
        R, t = pose(theta)
        return local_points(theta[5] * D, theta[6] * D, theta[7]) @ R.T + t, R

    def residuals(theta):
        P, R = points(theta)
        uvp = P[:, :2] / P[:, 2:3]
        r_px = ((uvp - uv) / sig_uv).ravel()          # 8 reprojection residuals
        r_v = np.cross(R[:, 1], Vhat) / sig_v          # body axis vs. velocity
        return np.r_[r_px, r_v]

    # Initial guess: the closed-form sequential solution (body #2 + wings).
    P1, P2 = body_solution2(u1, v1, u2, v2, Vhat, D)
    P3, P4 = wings_solution(u3, v3, u4, v4, Vhat, D)
    x = _normalize(P4 - P3)
    y = _normalize(P2 - P1)
    z = np.cross(x, y)
    U, _, Vt = np.linalg.svd(np.column_stack((x, y, z)))
    R0 = U @ Vt                            # nearest rotation to [x y z]
    b = uv[1] - uv[0]
    wm = 0.5 * (uv[2] + uv[3])
    alpha0 = float(np.clip((wm - uv[0]) @ b / (b @ b), 0.0, 1.0))
    uv_ref = (0.5 * (uv[0] + uv[1]) if range_reference == "body_center"
              else uv[0] + alpha0 * b)     # image of the range reference point
    theta0 = np.r_[Rotation.from_matrix(R0).as_rotvec(),
                   uv_ref,
                   np.linalg.norm(P2 - P1) / D,
                   np.linalg.norm(P4 - P3) / D,
                   alpha0]

    sol = least_squares(residuals, theta0, method="lm", x_scale="jac")
    P, _ = points(sol.x)
    return P[0], P[1], P[2], P[3]


# --------------------------------------------------------------------------- #
# 6 DOF of aircraft
# --------------------------------------------------------------------------- #

# World "up" in the solver's (Y-down) camera frame. The reconstructed aircraft
# should never come out inverted; see enforce_upright().
CAMERA_UP = np.array([0.0, -1.0, 0.0])


def is_upright(P1, P2, P3, P4, up=CAMERA_UP):
    """True if the fin points toward ``up``: ``((P4-P3) x (P2-P1)) . up > 0``.

    None for a degenerate cross (zero-length body or wing, or wing || body).
    """
    z = np.cross(np.asarray(P4, float) - P3, np.asarray(P2, float) - P1)
    if np.linalg.norm(z) < 1e-9:
        return None
    return float(np.dot(z, up)) > 0.0


def upright_mirror(P1, P2, P3, P4):
    """The roll-mirrored wing of a planar cross (see enforce_upright).

    Negates the wing's component along ``e``, the line of sight to the wing
    midpoint made perpendicular to the body axis. This is a rigid roll of the
    wing about the body axis through the wing midpoint: the body, the wing
    midpoint, the wingspan and the wing/body angle are all kept. Returns
    (P3', P4'), or None when the body points along the line of sight (no mirror).
    """
    P1 = np.asarray(P1, float); P2 = np.asarray(P2, float)
    P3 = np.asarray(P3, float); P4 = np.asarray(P4, float)
    b = _normalize(P2 - P1)
    M = 0.5 * (P3 + P4)
    d = _normalize(M)
    e = d - float(np.dot(d, b)) * b
    if np.linalg.norm(e) < 1e-9:
        return None
    e = e / np.linalg.norm(e)
    w = P4 - P3
    w = w - 2.0 * float(np.dot(w, e)) * e
    return M - 0.5 * w, M + 0.5 * w


def enforce_upright(P1, P2, P3, P4, up=CAMERA_UP, max_shift=None):
    """Resolve the planar up/down (wing-tilt) ambiguity -- the "flip" fix.

    The velocity fixes the body axis b, so the only free DOF of the wings is the
    roll about b. When b is perpendicular to the line of sight (body in the image
    plane, wings near edge-on -- "knife-edge") the sign of the wing's depth
    component is not observable: the wing and its roll mirror (upright_mirror)
    project identically (to weak perspective), and noise can pick the inverted
    branch. Away from that geometry the mirror moves the projected wingtips by
    about |b . los| times the wing's depth extent, i.e. the image itself decides.

    Detection: ``is_upright`` is False (fin pointing away from ``up``).

    Fix: replace the wing by its rigid roll mirror (body, wing midpoint, span and
    wing/body angle unchanged), but only if the mirror is upright and -- when
    ``max_shift`` (normalized image units, e.g. 3*sigma_px/f) is given -- neither
    projected wingtip moves by more than ``max_shift``. Otherwise the solution
    is returned unchanged: an inverted pose the image supports (a real inverted
    attitude, or swapped left/right labels) is not forced upright.

    ``up`` is the CAMERA's up; a rolled camera/gimbal needs its own up vector.
    """
    P1 = np.asarray(P1, float); P2 = np.asarray(P2, float)
    P3 = np.asarray(P3, float); P4 = np.asarray(P4, float)
    if is_upright(P1, P2, P3, P4, up) is not False:
        return P1, P2, P3, P4           # degenerate or already upright
    cand = upright_mirror(P1, P2, P3, P4)
    if cand is None or not is_upright(P1, P2, cand[0], cand[1], up):
        return P1, P2, P3, P4
    if max_shift is not None:
        proj = lambda P: P[:2] / P[2]
        shift = max(np.linalg.norm(proj(cand[0]) - proj(P3)),
                    np.linalg.norm(proj(cand[1]) - proj(P4)))
        if shift > max_shift:
            return P1, P2, P3, P4
    return P1, P2, cand[0], cand[1]


def _normalize(vec):
    return np.asarray(vec, dtype=float) / np.linalg.norm(vec)


def stabilizer_rotation(azimute_deg, altitude_deg, roll_deg=0.0):
    """Rotation mapping this viewer's camera frame to a fixed world-oriented frame.

    A gimbal that re-points every frame (e.g. to track an aircraft at
    ``center + lock-delta``) makes the camera frame itself move, so a trajectory
    that is smooth in the world is jittery in camera coordinates and the causal
    filter cannot track it. Left-multiplying each frame's camera-frame
    reconstruction by this matrix removes the gimbal motion, yielding a smooth
    (world-oriented) track to filter; its transpose maps the filtered result back.

    ``azimute`` (clockwise from North) and ``altitude`` (elevation) are the gimbal
    pose; ``roll`` rotates about the boresight. The dataset's world frame is ENU
    (X=East, Y=North, Z=Up) and its camera basis (matching the simulator that
    generates the data) is

        forward = [cos el sin az, cos el cos az, sin el]   (boresight / +Z)
        right   = [cos az, -sin az, 0]                     (+X)
        up      = [-sin el sin az, -sin el cos az, cos el]  (+Y), rolled about forward

    That camera frame is Y-up; this viewer uses the standard Y-down pinhole
    convention (see ``scenario_doc``'s y-flip), so the Y axis is negated to match.
    The result is a proper rotation (world ENU is right-handed, as is the viewer's
    Y-down camera frame). The constant camera position is irrelevant to smoothing
    and is omitted, so this is orientation-only.
    """
    az, el, roll = np.radians(azimute_deg), np.radians(altitude_deg), np.radians(roll_deg)
    forward = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    right = np.array([np.cos(az), -np.sin(az), 0.0])
    up = np.array([-np.sin(el) * np.sin(az), -np.sin(el) * np.cos(az), np.cos(el)])
    right_r = np.cos(roll) * right + np.sin(roll) * up
    up_r = -np.sin(roll) * right + np.cos(roll) * up
    Rc2w = np.column_stack([right_r, up_r, forward])   # columns in ENU
    return Rc2w @ np.diag([1.0, -1.0, 1.0])            # Y-up -> viewer's Y-down


def rotation_from_ypr(yaw, pitch, roll):
    """Body rotation (columns [wing x, body y, up z]) from yaw/pitch/roll [rad].

    The paper's corrected Euler set for the y-forward body frame:
    ``R = Rz(yaw) Rx(pitch) Ry(roll)`` -- yaw about z, pitch about the wing
    axis (raises the nose), roll about the body axis. Inverse of
    ``ypr_from_rotation``.
    """
    return Rotation.from_euler("ZXY", [yaw, pitch, roll]).as_matrix()


def ypr_from_rotation(R):
    """(yaw, pitch, roll) [rad] of a body rotation, ``R = Rz Rx(pitch) Ry(roll)``.

    yaw = atan2(-r01, r11), pitch = asin(r21), roll = atan2(-r20, r22)
    (paper, "Euler angles", corrected set). Gimbal lock at pitch = +-90 deg,
    i.e. when the body axis is along z.
    """
    R = np.asarray(R, dtype=float)
    yaw = np.arctan2(-R[0, 1], R[1, 1])
    pitch = np.arcsin(np.clip(R[2, 1], -1.0, 1.0))
    roll = np.arctan2(-R[2, 0], R[2, 2])
    return yaw, pitch, roll


def compute_6dof(P1, P2, P3, P4):
    """Recover the aircraft 6-DOF pose from the four 3D keypoints (paper p.9).

    Local frame convention (paper section "6 DOF of aircraft"):
        * origin = body center = 0.5 (P1 + P2)
        * Y axis = tail -> nose  = P2 - P1
        * X axis = left -> right wing = P4 - P3, made orthogonal to Y
        * Z axis = X x Y   (up, toward the pilot's head)

    The body axis is kept exactly (it is the best-determined direction -- the
    velocity fixes it) and the wing axis is Gram-Schmidt orthogonalised against
    it, so ``R`` is always a proper rotation even when a solver's wings are not
    exactly perpendicular to the body.

    Euler angles use the paper's corrected set for this y-forward frame
    (``R = Rz(yaw) Rx(pitch) Ry(roll)``; see ``ypr_from_rotation``): pitch is
    the nose elevation and roll the rotation about the body axis.

    Returns
    -------
    dict with keys:
        translation : ndarray (3,)   body center in world coordinates
        R           : ndarray (3,3)  rotation matrix, columns [x, y, z]
        rvec        : ndarray (3,)   Rodrigues (axis-angle) vector
        pitch, yaw, roll : float     Euler angles in radians
    """
    P1 = np.asarray(P1, dtype=float)
    P2 = np.asarray(P2, dtype=float)
    P3 = np.asarray(P3, dtype=float)
    P4 = np.asarray(P4, dtype=float)

    translation = 0.5 * (P1 + P2)

    y = _normalize(P2 - P1)            # tail -> nose
    w = P4 - P3                        # left -> right wing
    x = _normalize(w - (w @ y) * y)    # wing axis, orthogonal to the body
    z = np.cross(x, y)                 # up (unit: x, y orthonormal)

    R = np.column_stack((x, y, z))

    rvec = Rotation.from_matrix(R).as_rotvec()
    yaw, pitch, roll = ypr_from_rotation(R)

    return {
        "translation": translation,
        "R": R,
        "rvec": rvec,
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
    }
