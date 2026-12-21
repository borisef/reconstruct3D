# 3D–2D Analysis of Aircraft

**Corrected sequential solutions, a joint single-shot solution, and the
constraints that make it usable.**

Recovering the 3D position, size, and 6-DOF pose of an aircraft from a **single**
2D image, under a set of simplifying assumptions. The aircraft is modeled as a
cross ("+") with four keypoints (tail, nose, two wingtips).

> This document is the maintained text twin of
> `3D-2D_analysis_of_aircraft_v4.pdf`. It is organised in three parts:
>
> - **Part I** restates the original sequential method (body first, then wings)
>   with its errors corrected and its limits stated.
> - **Part II** replaces it with one joint least-squares problem that estimates
>   body length, wingspan, the wing attachment point and the pose together, and
>   treats the keypoints and the velocity as noisy measurements.
> - **Part III** adds what is needed to run it on real detections: bounds that
>   keep the recovered aircraft physical, per-keypoint confidence weights, and a
>   rejection stage that returns a per-output verdict rather than a bare estimate.
>
> The sequential method lives in `reconstruction_utils.py` with runnable examples
> in `main.py`; the joint solution and the rejection logic live in
> `docs/joint_solver.py` (verified formula-by-formula against this document, see
> [Reference implementation](#reference-implementation)). See
> [Corrections vs. original](#corrections-vs-original) at the end for the full
> change list.

---

## Table of contents

- [Problem statement](#problem-statement)
  - [Assumptions](#assumptions)
  - [Given](#given)
  - [Rays](#rays)
  - [What we want to compute](#what-we-want-to-compute)
- [Part I — Sequential solution (corrected)](#part-i--sequential-solution-corrected)
  - [Body of aircraft](#body-of-aircraft)
    - [Solution #1 — direction first, then range](#solution-1--direction-first-then-range)
    - [Solution #2 — range first, then direction](#solution-2--range-first-then-direction)
  - [Wings of aircraft](#wings-of-aircraft)
  - [6-DOF pose](#6-dof-pose)
  - [Limits of the sequential solution](#limits-of-the-sequential-solution)
- [Part II — Joint solution](#part-ii--joint-solution)
  - [Idea](#idea)
  - [Aircraft model](#aircraft-model)
  - [Range fixes only the scale](#range-fixes-only-the-scale)
  - [Unknowns](#unknowns)
  - [Measurements and cost function](#measurements-and-cost-function)
  - [Why it is solvable, and what the redundancy is](#why-it-is-solvable-and-what-the-redundancy-is)
  - [Algorithm](#algorithm)
  - [Numerical results](#numerical-results)
- [Part III — Constraints, weights and rejection](#part-iii--constraints-weights-and-rejection)
  - [What the base solution still gets wrong](#what-the-base-solution-still-gets-wrong)
  - [Reparametrising the sizes](#reparametrising-the-sizes)
  - [Bounding the shape ratio](#bounding-the-shape-ratio)
  - [Bounding the wing attachment point](#bounding-the-wing-attachment-point)
  - [An active bound is a warning, not an answer](#an-active-bound-is-a-warning-not-an-answer)
  - [Confidence weights](#confidence-weights)
  - [Deciding when not to answer](#deciding-when-not-to-answer)
  - [An ambiguity that cannot be resolved from one image](#an-ambiguity-that-cannot-be-resolved-from-one-image)
  - [Complete algorithm](#complete-algorithm)
  - [Defaults in the implementation](#defaults-in-the-implementation)
  - [From one frame to a scenario](#from-one-frame-to-a-scenario)
- [Part IV — The multi-frame pipeline](#part-iv--the-multi-frame-pipeline)
  - [Fix Flip — resolving the roll per frame](#fix-flip--resolving-the-roll-per-frame)
  - [Rigid Refit — one geometry, pose re-solved](#rigid-refit--one-geometry-pose-re-solved)
  - [Trajectory Filter — causal smoothing of the track](#trajectory-filter--causal-smoothing-of-the-track)
  - [Stabilizer Filter — a re-pointing (lock-delta) camera](#stabilizer-filter--a-re-pointing-lock-delta-camera)
  - [Causality and honesty](#causality-and-honesty)
- [Appendix](#appendix)
- [Reference implementation](#reference-implementation)
- [Corrections vs. original](#corrections-vs-original)

---

## Problem statement

### Assumptions

1. The camera intrinsics are known exactly: focal length $f$ (in pixels) and
   image size $W \times H$.
2. The camera is an ideal pinhole: calibrated, symmetric, no distortion, very
   small field of view.
3. The target is far away compared with its size (range above $1\,\text{km}$).
4. The aircraft is a rigid, symmetric cross: a body segment (tail → nose) and a
   wing segment (left tip → right tip) perpendicular to the body and intersecting
   it.
5. The velocity vector points along the body axis, from tail to nose.
6. The range $D$ from the camera to the centre of the body is known.

> The original note added two further assumptions: that the centre of the wings
> is also at range $D$, and that the velocity and keypoints are noise-free.
> **Part I keeps them**, because the closed-form solutions need them. **Part II
> drops both** — the wing attachment point becomes an estimated parameter, and
> the keypoints and velocity are treated as noisy measurements.

### Given

- Pixel coordinates of the four keypoints $(x_i, y_i)$, $i = 1\ldots 4$:
  $1 = \text{tail}$, $2 = \text{nose}$, $3 = \text{left wingtip}$,
  $4 = \text{right wingtip}$. We never use pixel coordinates directly — each is
  converted to **normalized** coordinates (see [Appendix](#appendix)):

  $$(u_i, v_i) = \left( \frac{x_i - c_x}{f},\ \frac{y_i - c_y}{f} \right),
  \qquad c_x = \frac{W}{2},\quad c_y = \frac{H}{2},\quad f = \frac{W}{2\tan(\text{FOV}/2)}.$$

  **From now on, all 2D image-plane coordinates in this document are normalized.**

- $D$ — distance from the camera focal point to the centre of the body.
- $\vec{V} = (V_x, V_y, V_z)$ — velocity in camera coordinates. Only its direction
  is used, so we work with the unit vector $\hat{v} = \vec{V} / \lVert\vec{V}\rVert$.
  This is also the body direction (tail → nose).

### Rays

The camera centre is the origin and the optical axis is $+Z$. A normalized
keypoint $(u_i, v_i)$ defines a ray; every 3D point that projects to it lies on
the ray:

$$\vec{P}_i = \lambda_i\,\vec{d}_i, \qquad \vec{d}_i = (u_i, v_i, 1)^{\mathsf T},
\qquad \lambda_i > 0.$$

$\vec{d}_i$ is the direction of the ray and $\lambda_i$ (the depth $Z_i$) says how
far along it the point sits. Reconstruction means finding the four $\lambda_i$.

![Schematic: 3D aircraft keypoints and their projection onto the virtual image
plane. The camera is at the origin; the real image plane is on the opposite side
of $(0,0,0)$.](../assets/figure1.png)

### What we want to compute

The 3D keypoints $\vec{P}_1 \ldots \vec{P}_4$, and from them the body length $L_1$,
the wingspan $L_2$ and the 6-DOF pose $(R, \vec{t})$. **Part II adds** the wing
attachment point $\alpha$ ($0$ at the tail, $0.5$ in the middle, $1$ at the nose).

---

## Part I — Sequential solution (corrected)

The sequential method solves the body first and the wings second. Both steps
treat $\hat{v}$ and $D$ as exact.

### Body of aircraft

Two equivalent solutions are given. The first uses the body direction $\hat{v}$
first and the range $D$ second; the second uses the range first and the direction
second. Numerically they agree to within $2\,\text{mm}$ in every case tested
(see [Numerical results](#numerical-results)), so either may be used.

![Schematic: body reconstruction. The segment $P_1 P_2$ must be parallel to the
velocity, end on the two rays, and have its midpoint $P_m$ at range
$D$.](../assets/figure2.png)

#### Solution #1 — direction first, then range

The body vector is parallel to the velocity, so $\vec{P}_2 - \vec{P}_1 = s\,\hat{v}$
for an unknown scalar $s$ (the body length, since $\hat{v}$ is a unit vector):

$$\lambda_2 \vec{d}_2 - \lambda_1 \vec{d}_1 = s\,\hat{v}.$$

Dividing by $s$ and writing $\tilde\lambda_i = \lambda_i / s$ gives three linear
equations in two unknowns:

$$
\begin{bmatrix} u_2 & -u_1 \\ v_2 & -v_1 \\ 1 & -1 \end{bmatrix}
\begin{bmatrix} \tilde\lambda_2 \\ \tilde\lambda_1 \end{bmatrix}
=
\begin{bmatrix} \hat v_x \\ \hat v_y \\ \hat v_z \end{bmatrix},
\qquad
\begin{bmatrix} \tilde\lambda_2 \\ \tilde\lambda_1 \end{bmatrix}
= (A^{\mathsf T} A)^{-1} A^{\mathsf T} b .
$$

The system is overdetermined (3 equations, 2 unknowns); take the least-squares
solution. It is exact when $\hat{v}$ lies in the plane of the two rays.

**Recover the scale $s$ from the range $D$.** The (unscaled) midpoint direction is
$\vec{a} = \tilde\lambda_1 \vec{d}_1 + \tilde\lambda_2 \vec{d}_2$, and the true
midpoint is $\vec{P}_m = \tfrac{1}{2} s\,\vec{a}$. Imposing
$\lVert \vec{P}_m \rVert = D$:

$$s = \frac{2D}{\lVert \vec{a} \rVert},
\qquad
\lambda_1 = s\,\tilde\lambda_1,\quad \lambda_2 = s\,\tilde\lambda_2,
\qquad
\vec{P}_1 = \lambda_1 \vec{d}_1,\quad \vec{P}_2 = \lambda_2 \vec{d}_2 .$$

> **Check:** both $\lambda_i$ must be positive. A negative value means the
> keypoints are labelled in the opposite order to the velocity (nose and tail
> swapped).

#### Solution #2 — range first, then direction

Start from the midpoint of the body in the image and push it out along its ray to
range $D$:

$$
u_m = \tfrac{1}{2}(u_1 + u_2), \quad v_m = \tfrac{1}{2}(v_1 + v_2),
\qquad
\vec{P}_m = \lambda_m (u_m, v_m, 1)^{\mathsf T}, \quad
\lambda_m = \frac{D}{\sqrt{u_m^2 + v_m^2 + 1}} .
$$

This uses the fact that, for a small field of view and a distant target, the rays
near the target are almost parallel, so the projection is almost orthographic and
the midpoint of a 3D segment projects to the midpoint of its image. The error of
this approximation was $0.03\,\text{mm}$ in the test setup. (A detected mid-body
keypoint may be used instead.)

Now extend a segment from $\vec{P}_m$ along $\pm\hat{v}$ by an unknown half-length
$h$ until it meets rays 1 and 2.

> **Correction (sign of $h$).** The original wrote $\vec{P}_1 = \vec{P}_m + \vec{V}h$
> and $\vec{P}_2 = \vec{P}_m - \vec{V}h$. Since $\vec{P}_1$ is the tail and $\vec{V}$
> points from tail to nose, that makes $h$ negative (confirmed: negative in every
> trial). The signs are swapped below so that $h > 0$ is the half body length:
>
> $$\vec{P}_1 = \vec{P}_m - h\,\hat{v}\ \ (\text{tail}), \qquad
> \vec{P}_2 = \vec{P}_m + h\,\hat{v}\ \ (\text{nose}).$$

With $\vec{P}_i = \lambda_i \vec{d}_i$ this gives six linear equations in the three
unknowns $(\lambda_1, \lambda_2, h)$:

$$
A = \begin{bmatrix}
u_1 & 0 & \hat v_x \\
v_1 & 0 & \hat v_y \\
1 & 0 & \hat v_z \\
0 & u_2 & -\hat v_x \\
0 & v_2 & -\hat v_y \\
0 & 1 & -\hat v_z
\end{bmatrix},
\qquad
b = \begin{bmatrix} X_m \\ Y_m \\ Z_m \\ X_m \\ Y_m \\ Z_m \end{bmatrix},
\qquad
\begin{bmatrix} \lambda_1 \\ \lambda_2 \\ h \end{bmatrix}
= (A^{\mathsf T} A)^{-1} A^{\mathsf T} b .
$$

Then $\vec{P}_1 = \lambda_1 \vec{d}_1$, $\vec{P}_2 = \lambda_2 \vec{d}_2$, and the
body length is $L_1 = \lVert \vec{P}_2 - \vec{P}_1 \rVert \approx 2h$.

### Wings of aircraft

The wingtips lie on their rays, $\vec{P}_3 = \lambda_3 \vec{d}_3$ and
$\vec{P}_4 = \lambda_4 \vec{d}_4$. Two constraints fix the two depths.

![Schematic: wing reconstruction. The segment $P_3 P_4$ must be perpendicular to
the velocity, end on the two wingtip rays, and have its midpoint at range
$D$.](../assets/figure3.png)

**Perpendicularity** — the wing is perpendicular to the body,
$(\vec{P}_3 - \vec{P}_4) \cdot \hat{v} = 0$:

$$\lambda_3 (\vec{d}_3 \cdot \hat{v}) - \lambda_4 (\vec{d}_4 \cdot \hat{v}) = 0
\ \Longrightarrow\
\lambda_4 = a\,\lambda_3, \qquad a = \frac{\vec{d}_3 \cdot \hat{v}}{\vec{d}_4 \cdot \hat{v}} .$$

**Range** — the wing midpoint is at range $D$,
$\left\lVert \tfrac{1}{2}(\lambda_3 \vec{d}_3 + \lambda_4 \vec{d}_4) \right\rVert = D$:

$$\lambda_3^2 (\vec{d}_3 \cdot \vec{d}_3)
+ \lambda_4^2 (\vec{d}_4 \cdot \vec{d}_4)
+ 2\lambda_3 \lambda_4 (\vec{d}_3 \cdot \vec{d}_4) = 4 D^2 .$$

Substituting $\lambda_4 = a\,\lambda_3$ leaves one equation in one unknown:

$$
\boxed{\ \lambda_3 = \frac{2D}{\sqrt{(\vec{d}_3 \cdot \vec{d}_3) + a^2 (\vec{d}_4 \cdot \vec{d}_4) + 2a (\vec{d}_3 \cdot \vec{d}_4)}}\ },
\qquad \lambda_4 = a\,\lambda_3,
$$

with $\vec{d}_i \cdot \vec{d}_j = u_i u_j + v_i v_j + 1$. The wingspan is
$L_2 = \lVert \vec{P}_4 - \vec{P}_3 \rVert$. The same procedure works for any
symmetric left/right pair of keypoints.

> **Check:** $a$ must be positive. It is undefined when $\vec{d}_4 \cdot \hat{v} \to 0$
> — the broadside view; see [Limits](#limits-of-the-sequential-solution).

### 6-DOF pose

The aircraft's local frame has its origin at the centre of the body, $x$ from the
left wing to the right wing, $y$ from tail to nose, and $z$ up.

**Translation.** $\vec{t} = \vec{P}_m = \tfrac{1}{2}(\vec{P}_1 + \vec{P}_2)$.

**Rotation.**

> **Correction.** The original wrote $\vec{y} = (\vec{P}_1 - \vec{P}_0)/\lVert\cdot\rVert$
> with an undefined $\vec{P}_0$. The correct expression is below.

$$
\vec{y} = \frac{\vec{P}_2 - \vec{P}_1}{\lVert \vec{P}_2 - \vec{P}_1 \rVert}, \qquad
\vec{x} = \frac{\vec{P}_4 - \vec{P}_3}{\lVert \vec{P}_4 - \vec{P}_3 \rVert}, \qquad
\vec{z} = \frac{\vec{x} \times \vec{y}}{\lVert \vec{x} \times \vec{y} \rVert}, \qquad
R_0 = \begin{bmatrix} \vec{x} & \vec{y} & \vec{z} \end{bmatrix} .
$$

> **Correction (orthonormalisation).** $R_0$ is a rotation only if $\vec{x} \perp \vec{y}$
> exactly. With noisy input the reconstructed body is not exactly parallel to
> $\hat{v}$, and the angle between $\vec{x}$ and $\vec{y}$ was off by $0.16°$
> (median) and up to $2.7°$ in the tests. **Project $R_0$ to the nearest rotation**
> before using it:
>
> $$R_0 = U \Sigma V^{\mathsf T}\ (\text{SVD}), \qquad
> R = U\,\mathrm{diag}(1, 1, \det(U V^{\mathsf T}))\,V^{\mathsf T} .$$

The rotation vector is $\vec{r} = \mathrm{Rodrigues}(R)$. We recommend
$(\vec{r}, \vec{t})$ as the primary pose output.

**Euler angles.**

> **Correction.** The original formulas $\text{pitch} = \arcsin(-r_{20})$,
> $\text{yaw} = \operatorname{atan2}(r_{10}, r_{00})$,
> $\text{roll} = \operatorname{atan2}(r_{21}, r_{22})$ are the standard set for a
> body frame whose $x$ axis points forward. In this document $y$ points forward,
> so those report a rotation about the nose axis as "pitch" and about the wing
> axis as "roll" (confirmed numerically). The set below matches the frame used here.

For the decomposition $R = R_z(\text{yaw})\,R_x(\text{pitch})\,R_y(\text{roll})$,
with $r_{ij}$ the 0-based entries of $R$:

$$
\text{yaw} = \operatorname{atan2}(-r_{01}, r_{11}), \qquad
\text{pitch} = \arcsin(r_{21}), \qquad
\text{roll} = \operatorname{atan2}(-r_{20}, r_{22}) .
$$

These angles are relative to the **camera** axes ($Z$ along the optical axis, $Y$
down in the image). For angles relative to the ground, first multiply by the
camera-to-ground rotation: $R_{\text{ground}} = R_{gc}\,R$.

### Limits of the sequential solution

Measured in the numerical tests; the view angle is the angle between the velocity
and the line of sight.

1. **The wing centre is assumed to be at range $D$.** If the wings are attached
   ahead of or behind the body centre, the wingspan is still accurate, but the
   reconstructed wingtips are displaced along the line of sight by about
   $0.65\,\text{m}$ per metre of offset. This is the largest error of the method.
2. **Nose-on views.** At a small view angle the body is strongly foreshortened and
   its length is poorly determined ($0.38\,\text{m}$ median error at $2°$ with
   $0.5\,\text{px}$ noise).
3. **Broadside views.** As the view angle approaches $90°$, both dot products in
   the wing step approach zero and the wing depth becomes ambiguous
   ($0.83\,\text{m}$ median wingspan error at $89.5°$).
4. **The velocity is treated as exact.** Its error passes straight into the
   result: a $2°$ direction error costs more than $1\,\text{px}$ of keypoint noise.
5. **No consistency between body and wings.** The two steps share no unknowns, so
   the wing segment is not forced to intersect the body, and $R$ needs the SVD
   repair above.
6. **Left and right wingtips must be labelled correctly**; swapping them flips
   $\vec{z}$. This is an exact ambiguity of the cross model rather than a solver
   weakness, and it affects the joint solution identically; see
   [the ambiguity section](#an-ambiguity-that-cannot-be-resolved-from-one-image).

Part II removes items 1, 4 and 5; Part III addresses the rest by bounding and
detecting them rather than by solving them.

---

## Part II — Joint solution

### Idea

Instead of reconstructing four separate points and deriving the aircraft from
them, describe the aircraft directly by a small parametric model, project the
model into the image, and adjust its parameters until the projection agrees with
the keypoints and the model's body axis agrees with the velocity. Everything is
estimated in one least-squares problem. The keypoints and the velocity are both
treated as noisy and weighted by their accuracies.

### Aircraft model

The model has three shape parameters: body length $L_1$, wingspan $L_2$, and the
split point $\alpha \in [0, 1]$, the position along the body at which the wings are
attached ($\alpha = 0$ at the tail, $0.5$ in the middle, $1$ at the nose). In the
local frame ($x$ right, $y$ nose, $z$ up, origin at the body centre) the keypoints
are:

$$
\mathbf{p}_1 = \begin{bmatrix} 0 \\ -\tfrac{1}{2}L_1 \\ 0 \end{bmatrix},\quad
\mathbf{p}_2 = \begin{bmatrix} 0 \\ +\tfrac{1}{2}L_1 \\ 0 \end{bmatrix},\quad
\mathbf{p}_3 = \begin{bmatrix} -\tfrac{1}{2}L_2 \\ (\alpha-\tfrac{1}{2})L_1 \\ 0 \end{bmatrix},\quad
\mathbf{p}_4 = \begin{bmatrix} +\tfrac{1}{2}L_2 \\ (\alpha-\tfrac{1}{2})L_1 \\ 0 \end{bmatrix}.
$$

```
  Aircraft model in its local frame (seen from above, z towards the reader):

                          nose  p2
                           |
                           | y
                           |
       left tip  p3  *-----+----->* right tip  p4      <-- wing span L2, at
                           |  x                             height (alpha-1/2)L1
                           |                            body length L1
                           |
                          tail  p1
```

*(Figure: aircraft model local frame. A rendered PNG can replace this ASCII
schematic later.)*

The pose $(R, \vec{t})$ places the model in camera coordinates, and the pinhole
camera projects it:

$$\vec{P}_i = R\,\mathbf{p}_i + \vec{t}, \qquad
\pi(\vec{P}) = \left( \frac{X}{Z},\ \frac{Y}{Z} \right) .$$

### Range fixes only the scale

Multiply the whole scene by a factor $k$: $\vec{t} \to k\vec{t}$, $L_1 \to kL_1$,
$L_2 \to kL_2$, with $R$ and $\alpha$ unchanged. Every $\vec{P}_i$ becomes
$k\vec{P}_i$, and since $\pi(k\vec{P}) = \pi(\vec{P})$ the image does not change.
The body axis $R\,\vec{e}_y$ does not change either. So neither the keypoints nor
the velocity direction carry any information about absolute scale; the range $D$
is the only measurement that does, and it does nothing else. Consequences:

- $D$ is imposed as an **exact** constraint, $\lVert\vec{t}\rVert = D$, and removed
  from the noise model. Nothing is lost by this.
- The sizes are solved **relative to the range**, $\ell_1 = L_1/D$ and
  $\ell_2 = L_2/D$. A range error of $x\%$ gives exactly $x\%$ error in $L_1$,
  $L_2$ and $\lVert\vec{t}\rVert$, and no error in $R$ or $\alpha$. (Confirmed:
  solving the same noisy data with $D$ and with $1.03D$ scaled $L_1$, $L_2$ and
  $\lVert\vec{t}\rVert$ by exactly $1.03$ and left $\alpha$, $R$ and the residual
  unchanged.)

### Unknowns

$$\boldsymbol{\theta} = (\underbrace{r_x, r_y, r_z}_{\text{rotation vector}},\ 
\underbrace{u_m, v_m}_{\text{image point of body centre}},\ 
\underbrace{\ell_1, \ell_2, \alpha}_{\text{shape}}) \in \mathbb{R}^8 .$$

The rotation is $R = \mathrm{Rodrigues}(\vec{r})$. The translation has only two
free parameters, because its length is fixed by the range:

$$\vec{t} = D\,\frac{(u_m, v_m, 1)^{\mathsf T}}{\sqrt{u_m^2 + v_m^2 + 1}} .$$

### Measurements and cost function

**Keypoints (8 residuals).** The difference between each measured keypoint and the
projected model point, divided by the keypoint noise. If the detector's accuracy
is $\sigma_{\text{px}}$ pixels, the noise in normalized coordinates is
$\sigma_{uv} = \sigma_{\text{px}}/f$:

$$\mathbf{e}_i(\boldsymbol{\theta}) = \frac{1}{\sigma_{uv}}
\big[ \pi(R\,\mathbf{p}_i(\ell_1 D, \ell_2 D, \alpha) + \vec{t}) - (u_i, v_i) \big],
\qquad i = 1\ldots 4 .$$

**Velocity direction (2 effective residuals).** The misalignment between the
model's body axis $R\,\vec{e}_y$ (the second column of $R$) and the measured unit
velocity, divided by the angular noise $\sigma_V$ in radians:

$$\mathbf{e}_V(\boldsymbol{\theta}) = \frac{1}{\sigma_V}\,(R\,\vec{e}_y) \times \hat{v} .$$

The length of this cross product is the sine of the angle between the two
directions. It has three components but only two are independent. If the velocity
is measured with noise $\sigma_v$ (m/s) per component, then
$\sigma_V \approx \sigma_v / \lVert\vec{V}\rVert$.

**Cost.**

$$\boxed{\ \hat{\boldsymbol{\theta}} = \arg\min_{\boldsymbol{\theta}}
\sum_{i=1}^{4} \lVert \mathbf{e}_i(\boldsymbol{\theta}) \rVert^2
+ \lVert \mathbf{e}_V(\boldsymbol{\theta}) \rVert^2\ }$$

With Gaussian noise this is the maximum-likelihood estimate. The ratio
$\sigma_{uv}/\sigma_V$ decides how much the solution trusts the keypoints relative
to the velocity.

### Why it is solvable, and what the redundancy is

There are 10 independent residuals and 8 unknowns, so the problem is
overdetermined by 2. Because the projection is almost orthographic, it is easy to
see where each unknown comes from:

| Unknown | Determined mainly by |
| --- | --- |
| $u_m, v_m$ (direction to the aircraft) | image position of the body midpoint |
| $\alpha$ | where the wing midpoint falls along the body in the image |
| body direction, in the image plane | image direction of the body, and the velocity |
| body direction, out of the image plane | the velocity only |
| $\ell_1$ | image length of the body and its out-of-plane tilt |
| roll about the body axis, and $\ell_2$ | the image vector between the wingtips |

The two redundant constraints are: (i) the wing midpoint must lie on the body
line, and (ii) the image direction of the body must agree with the projected
velocity. These are what the joint solution uses to average out noise. The table
also shows what it **cannot** improve: the out-of-plane tilt of the body is
observed by the velocity alone, so the error of $L_1$ still follows the velocity
error.

### Algorithm

1. Convert the keypoints to normalized coordinates and normalize the velocity.
2. **Initial guess** from Part I: run the sequential solution to get $R$, $L_1$,
   $L_2$; set $\vec{r}^{(0)} = \mathrm{Rodrigues}(R)$,
   $(u_m, v_m)^{(0)} = \tfrac{1}{2}[(u_1, v_1) + (u_2, v_2)]$,
   $\ell_j^{(0)} = L_j / D$, and
   $$\alpha^{(0)} = \frac{(\mathbf{w} - \mathbf{q}_1) \cdot (\mathbf{q}_2 - \mathbf{q}_1)}
   {\lVert \mathbf{q}_2 - \mathbf{q}_1 \rVert^2},
   \quad \mathbf{q}_i = (u_i, v_i),\ \mathbf{w} = \tfrac{1}{2}(\mathbf{q}_3 + \mathbf{q}_4).$$
3. **Minimize** the cost with Levenberg–Marquardt (for example
   `scipy.optimize.least_squares`). A numerical Jacobian is sufficient for 8
   unknowns; convergence takes a few iterations.
4. **Outputs:** $R = \mathrm{Rodrigues}(\vec{r})$, $\vec{t}$, $L_1 = \ell_1 D$,
   $L_2 = \ell_2 D$, $\alpha$, and the 3D keypoints $\vec{P}_i = R\,\mathbf{p}_i + \vec{t}$.
5. **Uncertainty:** with $J$ the Jacobian of the stacked residuals at the solution,
   $\Sigma_\theta = (J^{\mathsf T} J)^{-1}$. For a size, add the range uncertainty:
   $\sigma_L^2 = D^2 \sigma_\ell^2 + \ell^2 \sigma_D^2$.
6. **Quality check:** the minimum cost should be about 2 (it follows a $\chi^2$
   distribution with 2 degrees of freedom). A much larger value indicates a bad
   keypoint, swapped labels, or a velocity that is not along the body.

> **Practical notes.** $R$ is a rotation by construction, so no repair is needed.
> If $\alpha$ must stay in $[0, 1]$, use a bounded solver. The cross-product
> residual is also zero for a body axis pointing **opposite** to the velocity.
> Starting from the sequential solution usually keeps the solver on the correct
> branch, but not always, and never when the tail and nose labels are exchanged;
> [the forward test](#deciding-when-not-to-answer) settles it.

### Numerical results

Setup: camera with a $1°$ field of view and $1920 \times 1080$ pixels
($f \approx 110{,}000\,\text{px}$). Aircraft with $L_1 = 15\,\text{m}$ and
$L_2 = 10\,\text{m}$ at $D = 3000\,\text{m}$, random orientations and image
positions. Unless stated otherwise the view angle is between $20°$ and $70°$.

**Noise-free input.** Body solutions 1 and 2 reproduce the truth to
$\sim 10^{-11}\,\text{m}$ / $0.03\,\text{mm}$; the joint solution recovers $L_1$,
$L_2$, $\alpha$, $R$, $\vec{t}$ to machine precision.

**Joint versus sequential** (keypoint noise $0.5\,\text{px}$, velocity direction
noise $1°$, 1500 trials per row):

| True $\alpha$ | Method | $L_1$ rms | $L_2$ rms | Rotation (median) | Wingtip pos. (median) | $\alpha$ rms |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | sequential | 0.29 m | 0.19 m | 0.99° | 0.09 m | — |
| 0.5 | joint | 0.29 m | 0.16 m | 0.75° | 0.07 m | 0.0014 |
| 0.4 | sequential | 0.30 m | 0.20 m | 1.02° | 1.07 m | — |
| 0.4 | joint | 0.30 m | 0.18 m | 0.78° | 0.09 m | 0.0014 |
| 0.3 | sequential | 0.30 m | 0.19 m | 1.02° | 2.05 m | — |
| 0.3 | joint | 0.30 m | 0.17 m | 0.79° | 0.12 m | 0.0014 |

- **Wing position** is the main gain. The sequential error grows by about
  $1\,\text{m}$ for every $0.1$ that $\alpha$ departs from $0.5$; the joint
  solution removes it.
- **Rotation** improves by about 25% and **wingspan** by about 10%.
- **Body length does not improve**, because its out-of-plane tilt is observed by
  the velocity alone; its rms was $0.08$, $0.30$ and $0.96\,\text{m}$ for velocity
  noise $0.25°$, $1°$ and $3°$.
- The predicted uncertainty is correct: the mean minimum cost was 1.92 (expected
  2), and the $\alpha$ error divided by its predicted standard deviation had
  standard deviation 1.00.

**Degenerate views** (joint solution, $\alpha = 0.4$, $0.5\,\text{px}$ and $1°$
noise): seen nose-on ($2°$–$5°$) the body length error is $9.8\,\text{m}$ while the
wingspan stays at $0.01\,\text{m}$; seen broadside ($89°$–$89.8°$) the wingspan
error is $3.35\,\text{m}$ while the body length stays at $0.02\,\text{m}$. These are
properties of a single image, not of the solving method; no single-frame method
removes them.

---

## Part III — Constraints, weights and rejection

### What the base solution still gets wrong

In the degenerate views the solution does not merely become inaccurate — it
becomes impossible. Seen nose-on, the body length runs away to several times its
true value while the wingspan stays correct, so the solver reports an aircraft
four times longer than its span. Seen broadside, the wingspan runs away instead,
and with a short projected body the estimated wing attachment point can leave the
body altogether, placing the wings ahead of the nose.

Those answers are recognisable as wrong **without knowing the truth**, and that is
what this part exploits. It adds three things to the joint solution:

1. bounds on the shape, so the aircraft stays a plausible aircraft;
2. a bound on the wing attachment point, so the wings meet the body segment rather
   than its infinite extension;
3. per-keypoint confidence weights, so a detector that distrusts a point can say so.

> **These additions are better at detecting a bad frame than at repairing one.**
> Each bounds how wrong the answer can be, and none recovers the information the
> image does not contain. When a bound becomes active, the right response is to
> **reject the frame**, not to report the bounded value as a measurement.

### Reparametrising the sizes

All of the shape constraints become trivial after one change of variables. Instead
of carrying $\ell_1 = L_1/D$ and $\ell_2 = L_2/D$ directly, carry a log size and a
log ratio:

$$g = \log \frac{L_1}{D}, \qquad \rho = \log \frac{L_1}{L_2}
\quad\Longrightarrow\quad
L_1 = D\,e^{g}, \qquad L_2 = D\,e^{g - \rho} .$$

The unknown vector becomes
$\boldsymbol{\theta} = (r_x, r_y, r_z,\ u_m, v_m,\ g,\ \rho,\ \alpha) \in \mathbb{R}^8$,
with the same count and the same residuals. Three things improve at once:

- **Positivity is automatic.** $L_1$ and $L_2$ cannot go negative.
- **The ratio constraint becomes a box.** $\tfrac{1}{k}L_2 \le L_1 \le kL_2$ is
  exactly $|\rho| \le \log k$.
- **An absolute size constraint also becomes a box.**
  $L_1^{\min} \le L_1 \le L_1^{\max}$ is $\log(L_1^{\min}/D) \le g \le \log(L_1^{\max}/D)$.

Box constraints are what a bounded least-squares routine accepts directly, so no
penalty terms or Lagrange multipliers are needed. The solver must change from
Levenberg–Marquardt to a bounded method; a trust-region reflective solver
(`scipy.optimize.least_squares` with `method='trf'`) is the usual choice and starts
from the same initial guess.

> **Correction (one limitation).** $L_1$, $L_2$ and their ratio cannot all three be
> bounded exactly at the same time. Bounding $g$ fixes $L_1$ exactly and bounding
> $\rho$ fixes the ratio exactly, but a bound on $L_2$ is then a bound on $g - \rho$,
> a linear constraint rather than a box. Choose the two that matter, or impose the
> third with a penalty residual. (The implementation imposes an `L2_range` as a
> $\rho$-box evaluated at the starting $g$ and then re-checks `L2_in_range`.)

### Bounding the shape ratio

$$\boxed{\ \tfrac{1}{k} L_2 \le L_1 \le k L_2 \quad\Longleftrightarrow\quad |\rho| \le \log k\ }$$

with $k = 3$ in the tests, so $|\rho| \le 1.0986$. The bound encodes only that an
aircraft is not ten times longer than its span, which holds for everything from an
airliner to a glider. It is **never active in normal views** (0% of frames), so it
changes nothing there — it is free. In the degenerate views it activates on only a
few percent of frames yet halves the rms, because the frames it touches are exactly
the catastrophic ones.

> A Gaussian prior on $\rho$ is the obvious alternative: add one residual
> $(\rho - \mu_\rho)/\sigma_\rho$ to the cost. It is smooth and keeps the covariance
> valid, and it is better **when it is right** and worse **when it is wrong**. Use
> the hard bound unless the target class is known. When it is known, absolute
> bounds on $L_1$ and $L_2$ are stronger than the ratio. A one-sided quadratic
> penalty (zero inside the box, growing outside) matched the hard bound to within
> $0.01\,\text{m}$ and is a reasonable substitute where a bounded solver is
> unavailable.

### Bounding the wing attachment point

In the model the wing midpoint lies on the body axis by construction, at
$y_w = (\alpha - \tfrac{1}{2})L_1$. The wings therefore meet the body **segment**
precisely when

$$\boxed{\ 0 \le \alpha \le 1\ }$$

and meet only its infinite extension otherwise. This is a box bound on the eighth
unknown and needs nothing else.

```
       alpha = 0.35  (physical)              alpha = 1.25  (impossible)

              nose                                   nose
               |                                      |
               |                            *---------+·· wing above the nose
       *-------+------*                               |
               |                                      |
              tail                                   tail
```

$\alpha$ is a ratio measured **along the projected body**, so its accuracy is
governed by the body's length in the image in units of keypoint noise. Writing
$b_{\text{px}} = f\,\lVert (u_2, v_2) - (u_1, v_1) \rVert$ for the projected body
length,

$$\boxed{\ \sigma_\alpha \approx \frac{\sqrt{2}\,\sigma_{\text{px}}}{b_{\text{px}}}\ }$$

which matched the Monte-Carlo rms to about 25% over the whole range tested. At
$0.5\,\text{px}$ noise and ordinary views the ratio is in the hundreds and $\alpha$
never escapes; escapes were seen only below a $2°$ view angle, in 0.2% of frames.
The bound earns its place when the true $\alpha$ is near an end: for wings mounted
close to the tail ($\alpha = 0.05$) seen nose-on, the $\alpha$ rms fell from 0.4226
unbounded to 0.0367 bounded.

### An active bound is a warning, not an answer

It is tempting to tighten these bounds, since real wings sit neither at the nose
nor at the tail. That is a mistake: **an active bound does not merely clamp the
parameter it applies to — the solver compensates in the other unknowns, so the
error reappears elsewhere.** For a legitimate aircraft sitting near a bound (true
$\alpha = 0.02$, normal view, $0.5\,\text{px}$ noise), tightening $[0,1]$ to
$[0.15, 0.85]$ degraded the body length by a factor of four and the wingtip
positions by a factor of six — pinning 100% of frames — for an aircraft that
violated nothing physical.

> **Rule.** Set every bound at the **physical** limit, never at the expected value.
> A bound at the physical limit costs nothing when the solution is sensible and
> activates only when the solution is impossible. A bound set at what is merely
> *likely* is a prior in disguise, and it leaks into every other unknown.

### Confidence weights

Keypoint detectors report a confidence $s_i \in [0, 1]$ per point. Incorporating it
needs only a per-point factor in the reprojection residual:

$$\mathbf{e}_i(\boldsymbol{\theta}) = \frac{w_i}{\sigma_{uv}}
\big[ \pi(R\,\mathbf{p}_i + \vec{t}) - (u_i, v_i) \big], \qquad w_i = s_i^{\,p},$$

which treats point $i$ as having noise $\sigma_{uv}/w_i$: a low score widens that
point's error bar instead of deleting it. With $s_i \equiv 1$ the cost is
unchanged, so this generalises Part II rather than replacing it. The exponent $p$
(default 1) absorbs the shape of the detector's score-to-error relationship.

- **Absolute:** use $w_i = s_i^{\,p}$ as given. Correct if $s_i$ really tracks
  $1/\sigma_i$. Note the consequence: if every score on a frame is 0.6, the
  keypoints as a group lose weight against the velocity and the fit drifts
  towards $\vec{V}$.
- **Relative:** rescale so that $\max_i w_i = 1$, keeping only the relative trust
  between points. Safer when the scores are uncalibrated, which is the usual case.

**Weights help against gross errors, not against noise.** If a low score merely
means a noisier Gaussian, weighting achieves almost nothing — the parametric model
is too tight (only two degrees of redundancy) for reweighting to have leverage.
Against a point that is genuinely **wrong** (occlusion, a mislabelled wingtip, a
second aircraft) the picture reverses: with the nose keypoint displaced $50\,\text{px}$
and scored 0.15, using the score cut the rotation rms from $5.35°$ to $1.29°$ and
the wingtip error from $0.83\,\text{m}$ to $0.46\,\text{m}$. For outliers the detector
does not flag, a robust loss on the reprojection residuals (Huber, or `soft_l1`) is
a useful second line that supplements the weights rather than replacing them.

**Degrees of freedom.** Weights change the bookkeeping of the quality check. With
$n_{\text{eff}}$ the number of reprojection residuals carrying non-negligible
weight and $n_{\text{bound}}$ the number of active bounds,

$$\text{dof} = n_{\text{eff}} + 2 - (8 - n_{\text{bound}}),$$

and the minimum cost should be about dof. Losing points is expensive, because the
redundancy was only 2 to begin with: one point lost leaves dof = 0 (still solvable,
but the cost is identically zero and the quality check goes silent); two points
lost gives dof = −2 and the problem is formally underdetermined. **Reject on
dof < 0.**

### Outliers: detectable, but not locatable from one frame

A keypoint that is not merely noisy but **truly wrong** — off by many sigma through
occlusion, a mislabelled point, or a second aircraft — is easy to *detect*: it inflates
the cost and trips `FIT_INCONSISTENT`. *Locating* which of the four points is the bad
one, from a single image, is a different matter, and the two-degree redundancy makes it
essentially impossible in general. Drop any one point and the system is exactly
determined (8 residuals, 8 unknowns): every "which point is the outlier" hypothesis
refits with cost ≈ 0, so the fit cannot tell them apart. The left and right wingtips are
additionally near-symmetric (the same ambiguity as the
[180° roll](#an-ambiguity-that-cannot-be-resolved-from-one-image)). Over ~560 synthetic
single-outlier frames, every single-frame identifier tried — largest reprojection
residual, largest residual under a robust loss, and the leave-one-out held-out residual —
mislabelled the culprit often, and even a strict consensus-plus-dominance gate was wrong
on ~40% of the frames it was confident about.

The implementation therefore exposes the choice as a parameter, `outlier_mode`
(`DEFAULT_ALGO_PARAMS` in `main.py`; `OUTLIER_MODES` in `docs/joint_solver.py`), applied
only once a frame is already rejected as inconsistent, so clean frames are never touched:

| `outlier_mode` | What it does |
|----------------|--------------|
| `off` | no outlier handling (the earlier behaviour). |
| `flag` *(default)* | report a best-guess `outlier_idx` with an `OUTLIER_SUSPECTED` soft reason, **keep the hard reject**. The reliable repair is cross-frame, so the multi-frame pipeline (Part IV) consumes this flag and fills the frame from its neighbours. |
| `robust` | re-solve with a `soft_l1` loss that down-weights (does not drop) the outlier; accept if the inconsistency clears (`OUTLIER_ROBUST`). |
| `drop` | **experimental** single-frame salvage: drop the suspect keypoint (weight set to an exact 0, not the `min_weight` floor, so its two residuals vanish entirely), refit the pose on the other three points and the velocity, accept if no longer hard-rejected (`KEYPOINT_OUTLIER`). The refit is exactly determined (`dof = 0`, hence `NO_REDUNDANCY`), one parameter is weakly observed — reported by the soft gates, so the hard conditioning net is relaxed for this refit — and only one point is ever dropped (two drops would give `dof < 0`). Because localisation is unreliable, `drop` can salvage to a **wrong** pose; compare it against `flag` before trusting it. |

> **Rule, restated.** Detection is cheap and honest; single-frame localisation is not.
> Prefer `flag` and let time (the multi-frame pipeline) resolve the outlier; reach for
> `drop` only with the ~40% caveat in mind.

**The reliable detector is temporal.** Across frames the ambiguity disappears: a keypoint
that jumps many sigma for one frame in an otherwise-smooth track is unmistakable. The
causal detector in `temporal_outliers.py` predicts each keypoint as its last position
plus the frame's **median** keypoint displacement (the median cancels whole-image camera
re-pointing and is robust to one bad point), and flags a keypoint whose deviation exceeds
`temporal_outlier_sigma` times a noise scale that is **estimated adaptively and robustly
from the data** (the running median of the residual magnitudes). That makes the threshold
track the real per-frame scatter, so it does **not** depend on `sigma_px` being set right —
"really far" means far relative to the actual scatter. A flagged keypoint's reference is
advanced by the common motion (not frozen), so one bad point cannot cascade into later
false flags. It runs in **both** pipeline routes — the single causal pass (Solve Full) and
the batch Solve by Frame, which runs the same causal detector up front so the two routes
agree — writing `doc["Temporal_outliers_2D"]`, and the per-frame solve **drops** those
keypoints (weight exactly 0).
On TEST4 (1% outlier rate, 3.4 px noise) this reaches **~99% recall at <0.1% false
positives** per keypoint, versus ~35% for the single-frame mechanism — enable it with
`temporal_outliers`; raise `temporal_outlier_sigma` to flag only points that are very far.

### Deciding when not to answer

Everything above bounds the damage; none of it recovers missing information. The
practical output of the algorithm is not an estimate but a **verdict with an
estimate attached.** Two kinds of failure must be separated, because they call for
opposite responses:

- **Hard:** the solution is wrong or meaningless. Discard all of it.
- **Soft:** the fit is sound, but this particular view does not observe everything.
  Keep the outputs the geometry supports and discard the rest.

**A check the cost cannot make.** The alignment residual is
$\mathbf{e}_V \propto (R\,\vec{e}_y) \times \hat{v}$, and a cross product vanishes
when the two vectors are **anti**-parallel just as it does when they are parallel.
A solution whose nose points backwards along the velocity therefore costs nothing.
The remedy is one line, outside the cost function:

$$\boxed{\ (R\,\vec{e}_y) \cdot \hat{v} > 0\ }$$

Over a mixed population this caught 100% of exchanged tail/nose frames with no
false alarms, and nothing else detected them at all. **This cannot be skipped.**

**Observability gates** are geometric and need nothing beyond the inputs:

$$\text{view angle} = \arccos |\hat{v} \cdot \hat{t}|, \qquad \hat{t} = \vec{t}/\lVert\vec{t}\rVert.$$

The two degenerate views have different causes, so they need different gates.
Nose-on is foreshortening: the projected body falls to about $20\,\text{px}$ and
$L_1$ is not measurable. Broadside is not foreshortening — the wing segment still
spans some $250\,\text{px}$ — but perpendicularity to $\vec{V}$ degenerates, the
wingtip depths go free, and the wingspan trades off against the roll. A gate on
projected length alone will not catch broadside; the view angle will. A gate on
the solver's own covariance $\sigma_{L_1}$ was clearly worse than the geometric
gates, because an active bound makes the covariance look optimistic exactly when it
should not. $\mathrm{cond}(J)$ is redundant with the geometric gates; keep it only
as a safety net against a genuinely broken Jacobian, not as a primary criterion.

Thresholds were calibrated on 1500 clean frames at the 99th percentile, so each
fires on about 1% of good frames: $\chi^2$ test at $p = 10^{-3}$ on the cost;
$\sigma_{L_1}/L_1 < 0.15$; $b_{\text{px}} \ge 120$; wingspan $\ge 120\,\text{px}$;
$\mathrm{cond}(J) < 10^7$ as the safety net.

**The verdict.**

> **Hard reasons — discard the whole solution.**
>
> - `SOLVER_FAILED` — no convergence, or a non-finite result.
> - `BODY_AXIS_FLIPPED` — $(R\,\vec{e}_y) \cdot \hat{v} \le 0$; almost always
>   exchanged tail/nose labels.
> - `UNDERDETERMINED` — dof < 0: fewer usable keypoints than unknowns.
> - `BOUND_ACTIVE` — a size or ratio constraint is holding the solution; report the
>   value as a limit, never as a measurement.
> - `FIT_INCONSISTENT` — the cost fails the $\chi^2$ test: a bad keypoint, or a
>   velocity not along the body.
> - `NONPHYSICAL` — $L_1$, $L_2$ or $\alpha$ outside the plausible range.
> - `ILL_CONDITIONED` — $\mathrm{cond}(J)$ beyond the safety net.
>
> **Soft reasons — keep the frame, drop the named outputs.**
>
> - `L1_UNOBSERVABLE` — $b_{\text{px}} < 120\,\text{px}$ or view angle $< 8°$.
> - `L2_UNOBSERVABLE`, `ROLL_UNOBSERVABLE` — wingspan $< 120\,\text{px}$ or view
>   angle $> 80°$.
> - `ALPHA_UNOBSERVABLE` — $\sqrt{2}\,\sigma_{\text{px}}/b_{\text{px}} > 0.05$.
> - `ALPHA_AT_BOUND` — $\alpha$ clamped at its bound; drop $\alpha$ and $L_1$, keep
>   the rotation and position (implementation change: these frames had rotation and
>   range-point errors matching accepted frames).
> - `NO_REDUNDANCY` — dof = 0: solvable, but the cost is identically zero and the
>   consistency check cannot run.

**Validation.** Over ten failure modes (320 frames each, "bad" = rotation error
above $5°$ or relative size error above 20%): no clean frame was rejected; tail/nose
exchange and two-points-lost were caught 100%; unflagged/flagged outliers and an
$18°$-off velocity were caught 69–91% by `FIT_INCONSISTENT`; nose-on and broadside
are deliberately **not** rejected (their usable outputs are kept). Scoring only the
outputs that `usable` vouches for, the median worst error among accepted frames was
$0.10\,\text{m}$ on broadside frames and $0.70\,\text{m}$ on nose-on frames, against
raw rotation errors of $6.5°$ and size errors of tens of percent in the parameters
it excluded. Two weaknesses remain: about 30% of outlier frames survive, and
crabbing-velocity frames carry $20°$–$30°$ errors — for the latter the better fix is
modelling (widen $\sigma_V$ to cover the expected sideslip) rather than rejection.

### An ambiguity that cannot be resolved from one image

If the detector exchanges the **left and right wingtip** labels, the result is an
exact $180°$ roll error with a perfectly normal cost, and no criterion in this
document detects it. This is not a gap in the rejection logic but a property of the
model, and it applies to Part I equally. All four keypoints are coplanar, and a
rotation by $180°$ about the body axis maps

$$(x, y, z) \longmapsto (-x, y, -z),$$

which fixes the tail and nose and exchanges the two wingtips. The model is carried
onto itself with the tips relabelled, so the two configurations project to the
identical image. The velocity constraint does not help, since the body axis is
unchanged. What makes this tolerable is that nothing else is affected: over 300
trials with exchanged labels, $L_1$ was off by $0.14\,\text{m}$, $L_2$ by
$0.04\,\text{m}$, $\alpha$ by $0.0007$ and the centre by $0.009\,\text{m}$, and the
recovered 3D point **set** matched the truth to $0.13\,\text{m}$ once the two tips
were relabelled. Only the left/right identity and the roll angle are wrong.

Three things resolve it, none available in a single image of a planar cross: a
keypoint off the wing plane (such as the tip of the vertical tail) that breaks the
symmetry; temporal consistency, since the roll cannot physically jump by $180°$
between frames; or the detector itself, by labelling left and right reliably. Until
one of those is in place, treat the reported roll as determined up to $180°$.

### Complete algorithm

**Inputs:** keypoints $(x_i, y_i)$ with scores $s_i$; range $D$; velocity $\vec{V}$;
intrinsics $f, c_x, c_y$; noise levels $\sigma_{\text{px}}, \sigma_V$.

1. Normalise the keypoints; set $\hat{v} = \vec{V}/\lVert\vec{V}\rVert$; form
   $w_i = s_i^{\,p}$ (rescaled if using relative mode, floored away from zero).
2. **Initial guess:** run the closed-form solution of Part I; take $\vec{r}^{(0)}$
   from its rotation, $(u_m, v_m)^{(0)}$ from the body midpoint,
   $g^{(0)} = \log(L_1/D)$, $\rho^{(0)} = \log(L_1/L_2)$, and $\alpha^{(0)}$ from the
   2D ratio along the body. Clip into the bounds.
3. **Bounds:** $|\rho| \le \log k$; $0 \le \alpha \le 1$; optionally $g$ from the
   known size range. Physical limits only.
4. **Minimise** the weighted cost with a bounded trust-region solver, optionally
   with a robust loss on the reprojection terms.
5. **Outputs:** $R$, $\vec{t}$, $L_1 = D e^{g}$, $L_2 = D e^{g - \rho}$, $\alpha$,
   the four 3D keypoints, and $\Sigma_\theta = (J^{\mathsf T} J)^{-1}$ for the
   uncertainties (valid only if no bound is active).
6. **Forward test:** check $(R\,\vec{e}_y) \cdot \hat{v} > 0$ and reject the frame
   if it fails. This is outside the cost function and cannot be skipped.
7. **Verdict:** compute dof, the active-bound flags, $b_{\text{px}}$, the wingspan
   in pixels and the view angle; apply the hard and soft reasons above; return the
   verdict **with** the estimate, never the estimate alone.

### Defaults in the implementation

The code (`DEFAULT_ALGO_PARAMS` in `main.py`) follows the rule above — *set every
bound at the physical limit, never at the expected value* — so its defaults are
deliberately loose and only fire on genuinely impossible frames:

| Parameter | Default | Role |
|-----------|---------|------|
| `ratio_max` ($k$) | `6.0` | shape ratio bound $(1/k)L_2 \le L_1 \le k L_2$. $k = 3$ was too tight: it clamped real wide-wing targets (TEST4 has $L_1/L_2 = 10/20 = 0.5$) and rejected good frames. |
| `alpha_min / max` | `0.0 / 1.0` | wing attachment point on the body segment. |
| `L1_min/max`, `L2_min/max` | off | absolute size boxes; left open unless a size range is known. |
| `outlier_mode` | `flag` | how a single gross-outlier keypoint is handled once a frame is inconsistent (`off` / `flag` / `robust` / `drop`); see [Outliers](#outliers-detectable-but-not-locatable-from-one-frame). `flag` reports a suspect and keeps the reject; `drop` is the experimental single-frame salvage. |
| `outlier_sigma` | `5.0` | how many sigma the suspect keypoint's reprojection residual must exceed to trigger the chosen `outlier_mode` (`flag` / `robust` / `drop`); ignored when `outlier_mode = off`. |
| `temporal_outliers` | `False` | enable the causal multi-frame 2D outlier detector (`temporal_outliers.py`): in the pipeline, a keypoint that jumps for one frame is flagged and dropped from that frame's solve. The reliable detector (~99% recall on TEST4). |
| `temporal_outlier_sigma` | `6.0` | a keypoint is a temporal outlier when its deviation from the median keypoint motion exceeds this many sigma of the adaptively-estimated scatter (not `sigma_px`). Raise it to flag only points that are very far. |
| `p_value` | `1e-5` | chi-square fit test; loosened from `1e-3`, which flagged frames whose only fault was a noise model slightly tighter than the data. Set `sigma_px` / `sigma_V_deg` to the real noise to tighten it back. |
| `cond_max` | `1e7` | ill-conditioning safety net. |
| `gate_px` | `120.0` | minimum projected body/wing length [px] for the size to be observable. |
| `gate_angle_min/max_deg` | `8.0 / 80.0` | view-angle gates: nose-on (below, $L_1$ unobservable) and broadside (above, $L_2$/roll unobservable). |
| `gate_sigma_alpha` | `0.05` | $\alpha$-observability gate. |

The observability gates (`gate_*`) are implementation extensions beyond this
note's analysis; they encode the degeneracies discussed under
[Limits of the sequential solution](#limits-of-the-sequential-solution) as
explicit soft-reject reasons. See `docs/rejection_parameters.md` for the full
tuning guide and `docs/log_changes.md` for the dated history of these values.

The per-keypoint confidence weights of [Confidence weights](#confidence-weights)
are **off by default** (`disable_weights = True`): the stored weighting derives
each weight from a keypoint's pixel error against ground truth, so it is a
*simulation oracle* — useful for Monte-Carlo studies, but it cannot run on real
data, where the detector's own scores take its place. See
[Causality and honesty](#causality-and-honesty).

### From one frame to a scenario

$L_1$, $L_2$ and $\alpha$ are constants of the aircraft, while the pose changes
from frame to frame. One option is a single batch fit that shares the three shape
parameters across $K$ frames and keeps five pose parameters per frame
($3 + 5K$ unknowns, $10K$ residuals); as soon as the view angle changes between
frames, the degeneracies of a single image disappear, because a size invisible in
one frame is fixed by the others.

The implementation does **not** take the batch route. A batch solve is offline
(it needs all frames at once) and couples every frame to every other, so one bad
frame can disturb the whole track. Instead it uses a **staged, strictly causal
pipeline** — a live tracker that, at frame $i$, has only seen frames $\le i$. The
three stages, run in order after the per-frame solve, are the subject of Part IV.

---

## Part IV — The multi-frame pipeline

The single-frame solve of Parts II–III is run once per frame (`solve_document` in
`main.py`), and three multi-frame stages then refine the scenario, in this fixed
order (the GUI's **Solve Full** button, `GUI/viewer.py`):

$$\textbf{Solve by Frame}\ \longrightarrow\ \textbf{Fix Flip}\ \longrightarrow\
\textbf{Rigid Refit}\ \longrightarrow\ \textbf{Filter All}.$$

Each later stage invalidates the output of the ones after it, which is why the
order is fixed. Every stage is causal and uses no ground truth (see
[Causality and honesty](#causality-and-honesty)).

### Fix Flip — resolving the roll per frame

The $180°$ roll ambiguity of
[An ambiguity that cannot be resolved from one image](#an-ambiguity-that-cannot-be-resolved-from-one-image)
is where a knife-edge (broadside) view lets the solver land on the inverted
branch: the wing tilt comes out $\sim 150$–$170°$ wrong while everything else is
right. **Fix Flip** (`fix_flips` in `flip_fix.py`) resolves it **strictly per
frame** — it decides and corrects each frame from that frame alone (its own
keypoints, fin, velocity, range and solved size); no other frame, past or future,
is consulted. Per frame it:

1. **Builds branch candidates** from the current solution: `solved` (as is),
   `mirror` (roll $180°$ about the body axis — the ambiguity above), `head_tail`
   (nose turned $180°$ about the wing axis, offered when the velocity test flags
   the nose pointing against $\vec{V}$) and, as a fallback, `fin_fit` (pose
   refitted with a free wingspan to match the fin when the span is unmeasurable).
2. **Decides by the fin first.** This is exactly the *keypoint off the wing
   plane* named as a resolver in Part III: when the frame carries an observed fin
   tip (`Tail_top_2D`), each branch predicts a fin image direction, and the branch
   whose prediction best matches the observed fin wins — provided it clears
   `fin_min_cos_gap` over the next-best and the fin is at least `fin_min_px` long.
   The fin is most visible at the knife-edge, exactly where the other cues fail.
3. **Falls back to velocity**, then to *undecided*. If no fin decides it, the
   nose-vs-velocity test can select `head_tail`; otherwise the solved branch is
   kept (nothing in that one frame disambiguates it).
4. **Recovers curable rejects.** A frame hard-rejected for a flip-type reason
   (e.g. `BODY_AXIS_FLIPPED`, `FIT_INCONSISTENT`) is re-accepted if the switched
   branch passes all the Part III checks, when `unreject` is on.

Parameters live in `FLIP_PARAMS`.

### Rigid Refit — one geometry, pose re-solved

The aircraft is rigid, so $L_1$, $L_2$, $\alpha$ are the same in every frame, yet
the per-frame solver estimates them freely. At a knife-edge view it trades span
for roll — a too-short wing with a large roll error — because both reproject
almost identically. **Rigid Refit** (`refit_scenario` in `rigid_refit.py`) removes
that freedom:

1. **Causal geometry** (`causal_geometry`): frame $i$'s size is the median of the
   solver-accepted $L_1$, $L_2$, $\alpha$ over a trailing window
   $[i - \texttt{history\_frames} + 1,\ i]$ (`history_frames = 0` means all frames
   so far). Only frames the solver flagged *usable* count, and a window needs at
   least `min_usable` of them or the last estimate is held. Frame $i$ uses no
   frame $> i$.
2. **Pose-only refit:** each frame's rotation and reference-point bearing are
   re-solved with $L_1$, $L_2$, $\alpha$ **fixed** at that causal estimate, seeded
   from the current solution and using the same weighted reprojection + velocity
   residuals as the joint solver. With the true size imposed, the roll becomes
   observable again at the knife-edge. If the frame has an observed fin, the roll
   mirror and head/tail turn are re-fit too and the fin picks the branch, as in
   Fix Flip.
3. **Recovers curable rejects** (`BOUND_ACTIVE`, `L2_RANGE_NOT_MET`,
   `NONPHYSICAL`, `FIT_INCONSISTENT`, `BODY_AXIS_FLIPPED`) when `unreject` is on.

Parameters live in `REFIT_PARAMS`. On a 120-frame TEST4 window this stage
re-accepted all but one of the frames the solver had rejected and cut the
worst-case rotation error roughly in half.

### Trajectory Filter — causal smoothing of the track

The last stage treats the scenario as one rigid body in smooth motion and smooths
the per-frame poses over time (`filter_scenario` in `trajectory_filter.py`). It is
a post-process: it reads the accepted Computed poses and writes a separate
`Filtered` block per frame, never touching the raw Computed data.

- **Model:** a constant-acceleration (white-noise-jerk) **Kalman** filter, or a
  trailing-window **polynomial** fit (degree `poly_degree`, window `window_size`).
  Both are forward-only: at frame $i$ the Kalman filter has integrated only
  measurements up to $i$, and the polynomial fits only the trailing window
  $[\,i - \texttt{window} + 1,\ i\,]$.
- **Position** is filtered as one 3-D state (or per-axis if only some channels are
  selected), with an isotropic or line-of-sight measurement-noise model (range
  error along the LOS, bearing error across it).
- **Rotation** is filtered on $SO(3)$ by default — no gimbal lock and no angle
  wrap — or per Euler angle in the legacy mode.
- **Geometry** is held at a single causal estimate (an expanding median over the
  frames seen so far), or itself filtered, or taken per frame.
- **Gaps** (rejected frames) are either filled by the model's prediction (no
  measurement update) when `fill_rejected` is on, or left empty.

Timestamps come from the scenario's trajectory file when present, else a uniform
grid. Parameters live in `DEFAULT_FILTER_PARAMS`; `docs/filter_sensitivity_TEST4.md`
records a parameter sweep.

### Stabilizer Filter — a re-pointing (lock-delta) camera

Everything above assumes the gimbal keeps the target roughly centred, so the
aircraft stays near the optical axis frame after frame. A real tracking gimbal
instead aims at the **lock point** — the target centre plus a per-frame offset
$\vec{\delta}_i = (\delta_X, \delta_Y, \delta_Z)_i$ (servo/lock error). The offset
may be random, a constant bias, or a slow drift; **we assume nothing about it.**

This does **not** break the single-frame solve: Parts II–III never assume the
target is centred — the bearing $(u_m, v_m)$ to the reference point is an
*unknown* of the fit, so an off-axis aircraft is handled. What it breaks is the
**Trajectory Filter**. The filter smooths in the camera frame, but the camera
frame now *re-points every frame*, so a world-smooth track becomes jittery in
camera coordinates and a world-constant bias becomes a camera-frame drift. A
constant-acceleration / $SO(3)$ filter cannot smooth a reference frame that is
itself moving, and — because $\vec{\delta}$ need not be zero-mean — it cannot be
averaged out. It must be removed explicitly, using the one thing that records the
re-pointing: the **gimbal pose**.

**Stabilize, filter, un-stabilize.** With the per-frame gimbal pose
(azimuth $a_i$, altitude $e_i$, roll $r_i$; `*_gimbal_pose.json`), build the
rotation $M_i$ from the camera frame to a fixed world-oriented frame, filter
there, and rotate the result back. The world frame is ENU (East $X$, North $Y$,
Up $Z$) with the stationary camera at the horizontal origin; the gimbal's camera
basis (before roll) is

$$\hat f = \begin{pmatrix}\cos e\,\sin a\\ \cos e\,\cos a\\ \sin e\end{pmatrix}\!,\quad
\hat r = \begin{pmatrix}\cos a\\ -\sin a\\ 0\end{pmatrix}\!,\quad
\hat u = \begin{pmatrix}-\sin e\,\sin a\\ -\sin e\,\cos a\\ \cos e\end{pmatrix}\!,$$

with roll $r$ rotating $\hat r,\hat u$ about the boresight $\hat f$. Stacking these
as columns gives the ENU camera→world rotation; this document's pinhole frame is
$Y$-down while the generator's camera basis is $Y$-up, so a $Y$-flip converts
between them:

$$M_i = \big[\,\hat r_i\ \ \hat u_i\ \ \hat f_i\,\big]\cdot \mathrm{diag}(1,-1,1).$$

Both factors flip handedness, so $M_i$ is a proper rotation ($\det M_i = +1$). The
filter then runs on the stabilized measurements — position $M_i\,\vec{t}_i$,
orientation $M_i R_i$ (the LOS measurement-noise covariance rotates the same way)
— and each filtered pose is mapped back with $M_i^{\mathsf T}$ before the
keypoints are rebuilt and reprojected, so the `Filtered` block stays in the
camera frame exactly as before. The camera is stationary, so only its orientation
is undone; the constant camera position does not affect smoothing and is dropped
(the stabilizer is orientation-only).

**Controls and scope.** The stabilizer is an AlgoParams toggle,
`use_stabilizer_filter` (default off → camera-frame filtering, unchanged). It
needs a per-frame gimbal pose; with none present it is a no-op. The same per-frame
$M_i$ is threaded through the real-time pipeline (`online_pipeline.py`), so
**Solve Full** stabilizes identically to the batch **Filter All**.
`reconstruction_utils.stabilizer_rotation` builds $M_i$;
`trajectory_filter.filter_scenario` consumes it via `stabilize_rotations`.

On `inputs/TEST4_with_delta` the convention reproduces the ground-truth world
coordinates from the camera-frame ones to $\sim10^{-4}\,\text{m}$, and stabilized
filtering cuts the filtered keypoint error from $1.04\,\text{m}$ to
$0.66\,\text{m}$ ($-37\%$). On the delta-free `TEST4` the gimbal tracks the centre
smoothly, so stabilizing and un-stabilizing is a near-identity round trip and the
result is unchanged (sub-millimetre) — on or off.

### Causality and honesty

Two properties hold for the whole pipeline, and both were checked against the
code:

- **No future frames.** Every temporal computation uses only frames $\le i$:
  Fix Flip is per-frame; Rigid Refit's geometry is a trailing-window / expanding
  median; the filter's Kalman pass is forward-only and its polynomial pass fits a
  trailing window. There is no backward smoothing (no RTS pass, no `filtfilt`, no
  two-sided window), so the pipeline is realisable as a live tracker — and is in
  fact run that way by the GUI's **Solve Full**, a single causal forward pass
  that solves, flip-fixes, rigid-refits and filters each frame as it arrives
  (`online_pipeline.py`), carrying the rigid-size window and the filter state
  forward instead of sweeping the scenario four times. The two routes are
  equivalent by construction: **Solve Full == Solve by Frame → Fix Flip → Rigid
  Refit → Filter All**, frame-for-frame, for every parameter combination —
  including temporal-outlier detection, which the batch Solve by Frame runs up
  front to preserve the identity (checked by
  `unitests/test_online_pipeline.py::test_online_matches_batch_algo_params`).
- **No ground truth at inference.** The solve, Fix Flip, Rigid Refit and Filter
  stages read only measured quantities (the noisy 2D keypoints, velocity, range
  and the observed fin). The one place ground truth enters — the per-keypoint
  confidence weights (`compute_weights`) — is a simulation oracle, disabled by
  default (`disable_weights = True`); on real data the detector's own scores are
  used instead.

This has been exercised end-to-end on the real TEST4 scenario (7121 frames):
Solve → Fix Flip → Rigid Refit → Filter runs cleanly, and on a representative
120-frame window the filtered max-axis rotation error stayed below $1°$.

---

## Appendix

### Normalized coordinates

$$(u, v) = \left( \frac{x_{\text{pixel}} - c_x}{f},\ \frac{y_{\text{pixel}} - c_y}{f} \right),
\qquad c_x = \frac{W}{2},\quad c_y = \frac{H}{2}.$$

### Focal length from FOV

For a camera with field of view FOV, image width $W$ and pixel size $S$:

$$f = \frac{W S}{2 \tan(\text{FOV}/2)} .$$

Here $f$ is expressed in pixels, so $S = 1$.

### Perspective (pinhole) camera

The optical centre is the origin of the camera frame $(X_c, Y_c, Z_c)$ and the
virtual image plane is at $z = f$. Each pixel corresponds to a ray that starts at
the optical centre and contains all 3D points projecting to that pixel. After
normalization the ray is $\vec{P}(\lambda) = \lambda (u, v, 1)^{\mathsf T}$ with
$\lambda > 0$.

![Pinhole camera: a world point $P = (X_w, Y_w, Z_w)$ projects through the optical
centre to image coordinates $(u, v)$ on the plane $z = f$. The in-plane axes drawn
and labelled $x, y$ are the normalized axes called $u, v$ in this
document.](../assets/figure_pinhole.png)

---

## Reference implementation

`docs/joint_solver.py` implements Parts II and III: `solve_joint(...)` runs the
joint bounded least-squares fit and returns the verdict dict, and
`sequential_init(...)` is the Part I closed-form used as its starting point. It was
verified **formula-by-formula** against this document — the model, the
reparametrisation, the residuals, the bounds, the degrees-of-freedom count and the
full hard/soft reason set all match. With all scores at 1 and no bound active it
reproduces the Part II results exactly, and on noise-free input it recovers $L_1$,
$L_2$, $\alpha$, $R$ and $\vec{t}$ to machine precision.

A few points worth noting for readers of the code (none is a defect):

- The reported $\sigma_{L_1}$, $\sigma_{L_2}$ omit the range term $\ell^2 \sigma_D^2$
  of [Algorithm step 5](#algorithm); they are conditional on $D$ being exact, which
  is consistent with imposing $\lVert\vec{t}\rVert = D$ as a hard constraint.
- `rank_ok` uses a fixed $10^8$ conditioning threshold, looser than the default
  `cond_max = 10^7` used for the `ILL_CONDITIONED` verdict.
- `L2_RANGE_NOT_MET` (a re-check of the approximate $L_2$ box) and the
  weight-correction in $\sigma_\alpha$ are extensions beyond this document, both
  consistent with its reasoning.

---

## Corrections vs. original

The following corrections were applied to the original note (reproduced from the
v4 change list):

1. **Body solution 2:** the sign of $h$ was reversed relative to the tail/nose
   convention; fixed so that $h > 0$ is the half-length.
2. **Pose, $y$ axis:** $(\vec{P}_1 - \vec{P}_0)$ referred to an undefined point;
   replaced by $(\vec{P}_2 - \vec{P}_1)$.
3. **Pose, rotation matrix:** it is not exactly orthonormal with noisy input; an
   SVD projection step was added.
4. **Euler angles:** the formulas assumed an $x$-forward body frame while the
   document defines $y$ forward; replaced by the set matching the document's frame,
   and the reference frame (camera axes) stated.
5. **Velocity:** only its direction matters; it is now normalized explicitly so
   that $s$ and $h$ are lengths in metres.
6. **Wing-centre assumption:** its effect ($0.65\,\text{m}$ of wingtip displacement
   per metre of offset) is now stated, and the assumption is removed in Part II.
7. **Conditions of validity:** the nose-on and broadside degeneracies and the sign
   checks on $\lambda_i$ and $a$ were added.
8. **Wing attachment point:** the original fixed the wings to the centre of the
   body. It is now an estimated parameter $\alpha$, bounded to the body segment.
9. **Velocity sign:** the original took $\vec{V}$ as exactly the body direction. The
   alignment constraint is in fact sign-blind, so an explicit forward test was added.
10. **Keypoint confidence:** the original assumed noise-free keypoints of equal
    quality. Detector scores are now carried as per-point weights.
11. **Editorial:** duplicate figure numbers, the unfinished pinhole-figure note and
    the stray $Z_M$ subscript were fixed; the raw LaTeX dump at the end was removed.
12. **Several frames:** the untested batch-solve sketch was replaced by
    [Part IV](#part-iv--the-multi-frame-pipeline), which documents the staged,
    strictly causal pipeline (Fix Flip, Rigid Refit, Trajectory Filter) that the
    code actually implements, now verified end-to-end on the TEST4 scenario.
