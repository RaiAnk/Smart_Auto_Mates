"""
STEP 2 : BUILD THE TEMPLATE  (selected faces -> what a counterpart must offer)

WHY     A shaft needs a hole.  Flip the material side of every selected
        surface and you have the exact pattern to search for: not something
        "similar" to the selection, but its complement.  The same group also
        tells us, before any search, how a mate on these faces can still move
        (a key slides, a pin turns): that is the kinematic pair.
INPUT   ctx["parts"], the query part and the selected face ids
OUTPUT  ctx["sel"]  template carriers, search order, freedom, sample points
        data/step2_template.json
METHOD  complement = same surface, opposite material side.
        freedom    = null space of the constraints the surfaces put on an
                     infinitesimal motion (rotation w, translation v).
"""
import json
import math
import os

import numpy as np

import guard
from step1_load_carriers import CONE, CYL, PLANE, SPHERE, Carrier, find_part


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=float)


def constraint_rows(c, origin, scale):
    """Rows J with J @ (w, v) = 0 for every small motion that slides the carrier along itself."""
    p = (c.c - origin) / scale
    Z = np.zeros((3, 3))
    if c.kind == PLANE:
        return np.vstack([np.hstack([-skew(c.d), Z]),                     # the normal keeps its direction
                          np.hstack([np.cross(p, c.d), c.d])[None, :]])   # no motion along the normal
    if c.kind in (CYL, CONE):
        P = np.eye(3) - np.outer(c.d, c.d)
        rows = [np.hstack([-skew(c.d), Z]),                               # the axis keeps its direction
                np.hstack([P @ -skew(p), P])]                             # the axis stays on its line
        if c.kind == CONE:
            rows.append(np.hstack([np.cross(p, c.d), c.d])[None, :])      # the apex cannot slide
        return np.vstack(rows)
    return np.hstack([-skew(p), np.eye(3)])                               # sphere: the centre stays put


def free_motions(carriers):
    """(origin, F, W, V): free slide directions F, free turning axes W, and the velocity V each
    turn gives the origin (so an axis need not pass through the origin)."""
    origin = np.mean([c.c for c in carriers], axis=0)
    scale = max(1.0, max(np.linalg.norm(c.c - origin) for c in carriers))
    J = np.vstack([constraint_rows(c, origin, scale) for c in carriers])
    _, sv, vt = np.linalg.svd(J)
    null = vt[int((sv > 1e-6).sum()):]                                    # all free motions
    _, s2, vt2 = np.linalg.svd(J[:, 3:])
    nt = 3 - int((s2 > 1e-6).sum())
    F = vt2[3 - nt:] if nt else np.zeros((0, 3))                          # the pure slides among them
    turns = []
    for n in null:
        w, v = n[:3].copy(), n[3:].copy()
        if len(F):
            v -= F.T @ (F @ v)                                            # a slide is not part of a turn
        for w0, v0 in turns:                                              # make the turning axes independent
            k = w @ w0
            w, v = w - k * w0, v - k * v0
        if np.linalg.norm(w) > 1e-6:
            turns.append((w / np.linalg.norm(w), v / np.linalg.norm(w)))
    W = np.array([x[0] for x in turns]).reshape(-1, 3)
    V = np.array([x[1] for x in turns]).reshape(-1, 3) * scale
    return origin, F, W, V


PAIR_NAMES = {(0, 0): "fixed (rigid)", (1, 0): "prismatic (slides along one line)",
              (0, 1): "revolute (turns about one axis)", (1, 1): "cylindrical (slides and turns on one axis)",
              (2, 1): "planar (slides on a plane)", (0, 3): "spherical (ball joint)"}


def motions(origin, F, W, V, slide, turn):
    """Rigid motions x -> Rg x + tg for K rows of coefficients: slide (K,nt) along F, turn (K,nr) radians about W."""
    K = len(slide)
    w = turn @ W if len(W) else np.zeros((K, 3))
    v = turn @ V if len(W) else np.zeros((K, 3))
    th = np.linalg.norm(w, axis=1)
    tiny = th < 1e-9
    ths = np.where(tiny, 1.0, th)
    Wx = np.zeros((K, 3, 3))
    Wx[:, 0, 1], Wx[:, 0, 2], Wx[:, 1, 0] = -w[:, 2], w[:, 1], w[:, 2]
    Wx[:, 1, 2], Wx[:, 2, 0], Wx[:, 2, 1] = -w[:, 0], -w[:, 1], w[:, 0]
    W2 = Wx @ Wx
    A = np.where(tiny, 1.0, np.sin(ths) / ths)[:, None, None]             # Rodrigues' formula, batched
    B = np.where(tiny, 0.5, (1 - np.cos(ths)) / ths ** 2)[:, None, None]
    C = np.where(tiny, 1 / 6, (ths - np.sin(ths)) / ths ** 3)[:, None, None]
    I = np.eye(3)[None]
    Rg = I + A * Wx + B * W2
    tg = np.einsum("kij,kj->ki", I + B * Wx + C * W2, v)
    tg = origin - np.einsum("kij,j->ki", Rg, origin) + tg + (slide @ F if len(F) else 0.0)
    return Rg, tg


def search_order(template, ang_tol):
    """The order in which template carriers get assigned in step 3.
    First the most selective kind (a radius or cone angle prunes far better than a bare plane);
    then whichever carrier shares a DISTANCE with one already placed (parallel planes, any two
    axes or centres): distances kill most candidates.  Go on until the pose is as fixed as the
    whole selection can fix it."""
    rank = {CONE: 0, SPHERE: 1, CYL: 2, PLANE: 3}
    par = math.cos(ang_tol)

    def shares_distance(a, b):
        if PLANE in (a.kind, b.kind) and SPHERE not in (a.kind, b.kind):
            c = abs(float(a.d @ b.d))
            return c > par if a.kind == b.kind else c < math.sqrt(1 - par ** 2)
        return True

    dof = lambda cs: sum(len(x) for x in free_motions(cs)[1:3])        # free slides + free turns
    full = dof(template)
    order = [min(range(len(template)), key=lambda i: (rank[template[i].kind], i))]
    cur = dof([template[order[0]]])
    while len(order) < len(template) and (cur > full or len(order) < 4):
        best = None
        for i, c in enumerate(template):
            if i in order:
                continue
            d = dof([template[j] for j in order] + [c])
            key = (not any(shares_distance(template[j], c) for j in order), d, rank[c.kind], i)
            if best is None or key < best[0]:
                best = (key, i, d)
        order.append(best[1])
        cur = best[2]
    return order


def sample_faces(part, groups, n, rng):
    """Area-weighted sample points on the selected faces, at least 30 per carrier."""
    pts, owner, areas, sets = [], [], [], []
    for fids in groups:
        tris = np.concatenate([part.face_triangles(f) for f in fids])
        a = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        sets.append((tris, a))
        areas.append(float(a.sum()))
    for gi, (tris, a) in enumerate(sets):
        k = max(30, int(round(n * areas[gi] / sum(areas))))
        pick = rng.choice(len(tris), size=k, p=a / a.sum())
        s, r2 = np.sqrt(rng.random(k)), rng.random(k)
        w = np.stack([1 - s, s * (1 - r2), s * r2], axis=1)               # uniform inside each triangle
        pts.append(np.einsum("ni,nij->nj", w, tris[pick]))
        owner += [gi] * k
    return np.concatenate(pts), np.array(owner, dtype=int), np.array(areas)


def body_points(mesh, focus, reach, n, rng):
    """Surface points of the whole body, half of them near the selection, where a collision is likeliest."""
    area = 0.5 * np.linalg.norm(np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0]), axis=1)
    c = mesh.mean(1)
    near = np.all((c >= focus.min(0) - reach) & (c <= focus.max(0) + reach), axis=1)
    out = []
    for mask, k in ((near, n // 2), (np.ones(len(mesh), bool), n - n // 2)):
        w = area * mask
        if w.sum() > 0:
            pick = rng.choice(len(mesh), size=k, p=w / w.sum())
            u, v = np.sqrt(rng.random(k)), rng.random(k)
            out.append(np.einsum("ni,nij->nj", np.stack([1 - u, u * (1 - v), u * v], 1), mesh[pick]))
    return np.concatenate(out)


def run(ctx):
    P, parts = ctx["params"], ctx["parts"]
    query = find_part(ctx.get("all_parts", parts), ctx["query_part"])
    fids = ctx["faces"]
    guard.check("building the template")

    # group the selected faces by the carrier they lie on
    seen, cars, groups = {}, [], []
    for f in fids:
        ci = query.face_carrier[f]
        if ci < 0:
            raise ValueError(f"face {f} of {query.name} is freeform: only planes, cylinders, cones, spheres")
        if ci not in seen:
            seen[ci] = len(cars)
            c = query.carriers[ci]
            cars.append(Carrier(c.kind, c.d.copy(), c.c.copy(), c.e, c.r, c.ang, c.convex, []))
            groups.append([])
        cars[seen[ci]].faces.append(f)
        groups[seen[ci]].append(f)

    template = [c.complement() for c in cars]                              # <- the idea of this step
    origin, F, W, V = free_motions(template)
    pair = PAIR_NAMES.get((len(F), len(W)), f"{len(F)} slides + {len(W)} turns")
    order = search_order(template, math.radians(P["ang_tol_deg"]))

    rng = np.random.default_rng(P["seed"])
    pts, owner, areas = sample_faces(query, groups, P["samples"], rng)
    reach = float(np.linalg.norm(pts.max(0) - pts.min(0))) + 2 * P["clearance_max"] + 1.0   # no two contact points are farther apart
    outline = np.concatenate([o for f in fids if len(o := query.face_outline(f))])
    q_mesh = query.solid_mesh()[0]
    body = body_points(q_mesh, pts, reach, P["body_samples"], rng)

    ctx["query"] = query
    ctx["sel"] = dict(carriers=cars, groups=groups, template=template, order=order, origin=origin, F=F, W=W, V=V,
                      pair=pair, pts=pts, owner=owner, areas=areas, area=float(areas.sum()), reach=reach,
                      outline=outline, q_mesh=q_mesh, q_centre=q_mesh.reshape(-1, 3).mean(0), body=body,
                      mc_rng=np.random.default_rng(P["seed"] + 1))
    json.dump(dict(part=query.path, faces=fids, area_mm2=round(float(areas.sum()), 2), freedom=pair,
                   free_slides=len(F), free_turns=len(W), search_order=[groups[i] for i in order],
                   template=[dict(kind=c.kind, faces=g, needs="hole" if (c.kind != PLANE and not c.convex) else
                                  "shaft" if c.kind != PLANE else "opposing flat",
                                  direction=np.round(c.d, 4).tolist(), radius=round(c.r, 4),
                                  half_angle_deg=round(math.degrees(c.ang), 3)) for c, g in zip(template, groups)]),
              open(os.path.join(ctx["data"], "step2_template.json"), "w"), indent=1)
    np.savez(os.path.join(ctx["data"], "step2_samples.npz"), points=pts, owner=owner, body=body)
    print(f"  {query.name}: {len(fids)} faces on {len(cars)} surfaces, {areas.sum():.0f} mm2; a mate leaves: {pair}")
