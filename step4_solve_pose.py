"""
STEP 4 : SOLVE THE POSE, CHECK THE GAPS  (assignment -> exact position -> surface check)

WHY     An assignment of surfaces fixes where the part must be: there is nothing
        to search, only an equation to solve.  Once the part is placed, each
        selected surface has a measurable gap to its target surface, and that
        gap decides both whether this is a fit at all and what kind.
INPUT   ctx["hypotheses"] (from step 3)
OUTPUT  ctx["poses"]          list of poses that pass: rotation, translation, the target carriers, the gaps
        data/step4_poses.csv  every hypothesis with how far it got and its gaps
METHOD  rotation    : least-squares fit of directions (Kabsch), proper rotations only
        translation : linear least squares putting each surface on its target with zero gap
        refinement  : re-solve on ALL selected surfaces, so play is shared between opposite faces
        gap         : per surface; must lie in [-tol, clearance_max].  Negative = interference.
CHECK 1 of 3: this is the first of the three rejections.
"""
import itertools
import math
import os

import numpy as np
import pandas as pd

import guard
from step1_load_carriers import CONE, CYL, PLANE, SPHERE
from step3_prune_search import LINES


def direction_pairs(tpl, tgt, signs):
    """Unit direction correspondences (template -> target) that fix the rotation."""
    U, V = [], []
    for a, b, s in zip(tpl, tgt, signs):
        if a.kind != SPHERE:
            U.append(a.d)
            V.append(b.d * s)                                     # s = which way a cylinder axis is read

    def offset(x, y):                                             # a vector fixed in the body by two carriers' positions
        if x.kind in LINES and y.kind in LINES:
            if np.linalg.norm(np.cross(x.d, y.d)) > 1e-6:
                return None
            w = y.c - x.c
            return w - x.d * (w @ x.d)                            # between two parallel axes
        if x.kind in LINES and y.kind == SPHERE:
            w = y.c - x.c
            return w - x.d * (w @ x.d)
        if x.kind == SPHERE and y.kind in LINES:
            w = x.c - y.c
            return -(w - y.d * (w @ y.d))
        if x.kind == SPHERE and y.kind == SPHERE:
            return y.c - x.c
        return None

    for i, j in itertools.combinations(range(len(tpl)), 2):
        u, v = offset(tpl[i], tpl[j]), offset(tgt[i], tgt[j])
        if u is not None and v is not None and np.linalg.norm(u) > 1e-6 and np.linalg.norm(v) > 1e-6:
            U.append(u / np.linalg.norm(u))
            V.append(v / np.linalg.norm(v))
    return np.array(U).reshape(-1, 3), np.array(V).reshape(-1, 3)


def solve_rotation(U, V):
    """Proper rotation R minimising sum |R u - v|^2.  Returns (R, worst residual)."""
    if len(U) == 0:
        return np.eye(3), 0.0
    if np.linalg.matrix_rank(U, tol=1e-6) == 1:                   # one direction only: take the smallest turn,
        u, v = U[0], V[0]                                         # so a part already in place is not spun about its axis
        w = np.cross(u, v)
        s, c = np.linalg.norm(w), float(u @ v)
        if s < 1e-9:
            if c > 0:
                R = np.eye(3)
            else:                                                 # opposite: half a turn about any perpendicular
                k = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
                k /= np.linalg.norm(k)
                R = 2 * np.outer(k, k) - np.eye(3)
        else:
            K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / s
            R = np.eye(3) + s * K + (1 - c) * (K @ K)
        return R, float(np.max(np.linalg.norm(U @ R.T - V, axis=1)))
    W, _, Vt = np.linalg.svd(U.T @ V)                             # Kabsch
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ W.T)) or 1.0])    # no mirror images
    R = Vt.T @ D @ W.T
    return R, float(np.max(np.linalg.norm(U @ R.T - V, axis=1)))


def solve_translation(tpl, tgt, R):
    """Least-squares t putting each rotated template carrier on its target with zero gap."""
    A, b = [], []
    for a, c in zip(tpl, tgt):
        if a.kind == PLANE:
            A.append(c.d[None, :])                                # one equation along the normal
            b.append([c.e - a.e])
        elif a.kind == CYL:
            Pm = np.eye(3) - np.outer(c.d, c.d)
            A.append(Pm)                                          # two equations across the axis
            b.append(Pm @ (c.c - R @ a.c))
        else:
            A.append(np.eye(3))                                   # cone apex or sphere centre: three equations
            b.append(c.c - R @ a.c)
    t, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=1e-9)   # min-norm along what stays free
    return t


def carrier_gap(q, c, P, loose=False):
    """Gap between a placed template carrier q and a target carrier c; None if they are not the same surface.
    Positive = clearance, negative = interference.
    `loose` is for a pose solved from the first few surfaces only: it puts those in contact, so a
    clearance fit shows all its play on the others and may sit off-centre by as much."""
    if q.kind != c.kind:
        return None
    ang = math.radians(P["ang_tol_deg"])
    cos_ok = math.cos(2 * ang)
    cmax = P["clearance_max"] * (2 if loose else 1)
    lo = -P["tol"] - (cmax if loose else 0.0)
    if q.kind == PLANE:
        if q.d @ c.d < cos_ok:
            return None
        g = q.e - c.e
    elif q.kind == CYL:
        if q.convex != c.convex or abs(q.d @ c.d) < cos_ok:
            return None
        g = (c.r - q.r) if not q.convex else (q.r - c.r)
        w = c.c - q.c
        if np.linalg.norm(w - q.d * (w @ q.d)) > P["tol"] + (cmax if loose else max(0.0, g)):
            return None                                           # not coaxial
    elif q.kind == CONE:
        if q.convex != c.convex or q.d @ c.d < cos_ok or abs(q.ang - c.ang) > 2 * ang:
            return None
        w = c.c - q.c
        if np.linalg.norm(w - q.d * (w @ q.d)) > P["tol"] + cmax * math.tan(q.ang):
            return None
        g = -(w @ q.d) * (1 if not q.convex else -1) * math.sin(q.ang)    # an axial apex shift opens a normal gap
    else:
        if q.convex != c.convex:
            return None
        g = (c.r - q.r) if not q.convex else (q.r - c.r)
        if np.linalg.norm(c.c - q.c) > P["tol"] + (cmax if loose else max(0.0, g)):
            return None
    if g < lo or g > cmax + P["tol"]:
        return None
    return float(g)


def classify_fit(gmin, gmax, tol, cmax):
    """exact / clearance / none from the smallest and largest surface gap.
    (The same function as Fit.classify in proofs/Mating.lean, where it is proved total and unambiguous.)"""
    if gmin < -tol or gmax > cmax:
        return "none"
    if gmax <= tol:
        return "exact"
    return "clearance"


def place_and_check(part, R, t, sel, P):
    """Both passes of the surface check.  Returns (status, record)."""
    template, A = sel["template"], part.arrays()
    ang = math.radians(P["ang_tol_deg"])
    # pass 1 (loose): which target surfaces could each template surface be?
    placed = [c.moved(R, t) for c in template]
    target_of = []
    for q in placed:
        Aq = A[q.kind]
        if len(Aq["ids"]) == 0:
            return "no surface there", None
        if q.kind == PLANE:
            near = np.nonzero((Aq["d"] @ q.d > math.cos(2 * ang)) &
                              (np.abs(q.e - Aq["e"]) <= 2 * P["clearance_max"] + 2 * P["tol"]))[0]
        elif q.kind == SPHERE:
            near = np.nonzero(np.linalg.norm(Aq["c"] - q.c, axis=1) <= 4 * P["clearance_max"] + P["tol"])[0]
        else:
            near = np.nonzero(np.abs(Aq["d"] @ q.d) > math.cos(2 * ang))[0]
        hits = sorted((abs(g), int(Aq["ids"][k])) for k in near
                      if (g := carrier_gap(q, part.carriers[Aq["ids"][k]], P, loose=True)) is not None)
        if not hits:
            return "no surface there", None
        target_of.append([part.carriers[u] for _, u in hits])
    # pass 2 (strict): re-solve on the whole selection, then apply the real limits
    first = [h[0] for h in target_of]
    signs = [1 if (a.kind != CYL or (R @ a.d) @ c.d >= 0) else -1 for a, c in zip(template, first)]
    R, err = solve_rotation(*direction_pairs(template, first, signs))
    if err > 4 * ang:
        return "directions disagree", None
    t = solve_translation(template, first, R)
    placed = [c.moved(R, t) for c in template]
    gaps = []
    for q, hs in zip(placed, target_of):
        keep = [(c, g) for c in hs if (g := carrier_gap(q, c, P)) is not None]
        if not keep:
            return "gap out of range", None
        hs[:] = [c for c, _ in keep]
        gaps.append([g for _, g in keep])
    flat = [min(g, key=abs) for g in gaps]                        # one gap per selected surface
    fit = classify_fit(min(flat), max(flat), P["tol"], P["clearance_max"] + P["tol"])
    if fit == "none":
        return "gap out of range", None
    return "posed", dict(part=part, R=R, t=t, target_of=target_of, gaps=flat, fit=fit)


def run(ctx):
    P, sel = ctx["params"], ctx["sel"]
    template, order, F = sel["template"], sel["order"], sel["F"]
    tpl = [template[i] for i in order]
    ang = math.radians(P["ang_tol_deg"])
    poses, rows, seen = [], [], set()

    def consider(part, R, t, source):
        status, rec = place_and_check(part, R, t, sel, P)
        if rec is not None:
            # one pose, however it was reached: the free slide of the mate is not part of the pose
            Fw = F @ rec["R"].T
            t_fixed = rec["t"] - Fw.T @ (Fw @ rec["t"]) if len(F) else rec["t"]
            sig = (part.index, tuple(tuple(sorted(c.uid for c in hs)) for hs in rec["target_of"]),
                   tuple(np.round(rec["R"].ravel(), 3)), tuple(np.round(t_fixed, 2)))
            if sig in seen:
                status = "same pose again"
            else:
                seen.add(sig)
                rec["rot_sig"] = sig[2]
                rec["id"] = len(poses)
                poses.append(rec)
        rows.append(dict(part=part.index, name=part.name, source=source, status=status,
                         gap_min=min(rec["gaps"]) if rec else np.nan, gap_max=max(rec["gaps"]) if rec else np.nan,
                         fit=rec["fit"] if rec else ""))

    for part in ctx["parts"]:                                     # is the selection ALREADY mated to this part?
        if part is not ctx["query"] and part.carriers:
            consider(part, np.eye(3), np.zeros(3), "as placed")
    for n, (part, assign) in enumerate(ctx["hypotheses"]):
        if n % 200 == 0:
            guard.check("solving poses")
        tgt = [part.carriers[u] for u in assign]
        for signs in itertools.product(*[(1, -1) if c.kind == CYL else (1,) for c in tpl]):   # an axis reads both ways
            R, err = solve_rotation(*direction_pairs(tpl, tgt, list(signs)))
            if err > 4 * ang:
                rows.append(dict(part=part.index, name=part.name, source="search", status="directions disagree",
                                 gap_min=np.nan, gap_max=np.nan, fit=""))
                continue
            consider(part, R, solve_translation(tpl, tgt, R), "search")

    ctx["poses"] = poses
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ctx["data"], "step4_poses.csv"), index=False)
    ctx["funnel"].append(("poses solved", int((df.source == "search").sum())))
    ctx["funnel"].append(("pass the gap check (distinct)", len(poses)))
    print(f"  {int((df.source == 'search').sum())} poses solved -> {len(poses)} distinct poses pass the gap check "
          f"({dict(df.status.value_counts())})")
