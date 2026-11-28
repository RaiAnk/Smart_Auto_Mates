"""
STEP 6 : COLLISION CHECK AND SEATING  (touching is not fitting)

WHY     Faces can lie flat on each other where the part cannot possibly go: a
        square key on four flats of an octagonal socket (its corners are inside
        the metal), a tongue sunk past its shoulder.  On random test assemblies
        every false match found before this step existed was of this kind.
INPUT   ctx["poses"] with their candidate positions (from step 5)
OUTPUT  each pose gains: free (which positions are collision-free), cand (those tested),
        seated (a position pushed in until it stops)
        data/step6_collision.csv   per pose: positions tested, how many are free, seated or not
METHOD  Surface points of the whole query body are moved to the position and tested against the
        target's mesh: a point behind its nearest triangle, deeper than the allowance, penetrates.
        The same the other way round (target points inside the query).  The best-contact position
        is often an unreachable one, so each face set is tested best-first, then across its whole
        range; when a better position collides, the part is SEATED by bisection: moved from a free
        position towards the colliding one until it stops.
CHECK 2 of 3.
"""
import os

import numpy as np
import pandas as pd

import fastgeom
import guard
from step2_template import motions


def penetrating_points(part, query, Rc, tc, sel, P):
    """Per position: how many sample points of one solid lie too deep inside the other (both ways)."""
    body, rng = sel["body"], sel["mc_rng"]
    T, _, lo, hi = part.solid_mesh()
    if len(T) == 0 or len(body) == 0:
        return np.zeros(len(Rc), dtype=int)
    if len(Rc) > 8:                                              # positions far apart share no target surface:
        return np.concatenate([penetrating_points(part, query, Rc[i:i + 8], tc[i:i + 8], sel, P)
                               for i in range(0, len(Rc), 8)])   # test them in small groups
    moved = np.einsum("kij,nj->kni", Rc, body) + tc[:, None, :]
    blo, bhi = moved.reshape(-1, 3).min(0), moved.reshape(-1, 3).max(0)
    # Only the target surface near the body matters.  A body that penetrates must cross the target
    # surface, so it has points at every depth from zero up; those within the margin have their
    # nearest triangle inside the margin and are judged correctly.
    m = P["collision_margin"]
    Tn = T[np.all((hi >= blo - m) & (lo <= bhi + m), axis=1)]
    if len(Tn) == 0:
        return np.zeros(len(Rc), dtype=int)
    centre = Tn.reshape(-1, 3).mean(0)
    depth = max(P["penetration"], part.mesh_lin + query.mesh_lin + 0.05)   # a coarse mesh hides this much
    count = fastgeom.penetration(body, Tn - centre, Rc, tc - centre, depth).sum(1)

    Tt = T[np.all((hi >= blo - 1.0) & (lo <= bhi + 1.0), axis=1)]          # and the other way round
    area = 0.5 * np.linalg.norm(np.cross(Tt[:, 1] - Tt[:, 0], Tt[:, 2] - Tt[:, 0]), axis=1) if len(Tt) else np.zeros(0)
    if area.sum() > 0:
        n = P["body_samples"]
        pick = rng.choice(len(Tt), size=n, p=area / area.sum())
        u, v = np.sqrt(rng.random(n)), rng.random(n)
        tp = np.einsum("ni,nij->nj", np.stack([1 - u, u * (1 - v), u * v], 1), Tt[pick])   # points on the target
        ct = tp.mean(0)
        Ri = np.transpose(Rc, (0, 2, 1))                         # inverse positions: target into the query's frame
        ti = -np.einsum("kij,kj->ki", Ri, tc)
        qc = sel["q_centre"]
        count = count + fastgeom.penetration(tp - ct, sel["q_mesh"] - qc, Ri,
                                             np.einsum("kij,j->ki", Ri, ct) + ti - qc, depth).sum(1)
    return count


def run(ctx):
    P, sel, query = ctx["params"], ctx["sel"], ctx["query"]
    nt = len(sel["F"])
    rows = []
    for pose in ctx["poses"]:
        groups = pose.get("groups") or {}
        K = len(pose["Rk"])
        free, cand, seated = np.zeros(K, dtype=bool), [], {}
        pose.update(free=free, cand=cand, seated=seated)
        if not groups:
            continue
        guard.check("collision test")
        part, Rk, tk, coef, R, t = pose["part"], pose["Rk"], pose["tk"], pose["coef"], pose["R"], pose["t"]

        def position(c):                                         # coordinates along the freedom -> position
            g_r, g_t = motions(sel["origin"], sel["F"], sel["W"], sel["V"], c[None, :nt], c[None, nt:])
            return R @ g_r[0], g_t[0] @ R.T + t

        tested, budget = np.zeros(K, dtype=bool), 512
        for tier in range(3):                                    # best 6, then 24 spread out, then 96 spread out
            batch = []
            for lst in groups.values():
                if any(free[j] for j in lst):
                    continue                                     # this face set already has a free position
                pick = lst[:6] if tier == 0 else \
                    [lst[i] for i in sorted(set(np.linspace(0, len(lst) - 1, 24 if tier == 1 else 96).round().astype(int)))]
                batch += [k for k in pick if not tested[k]]
            batch = batch[:budget]
            if not batch:
                continue
            budget -= len(batch)
            tested[batch] = True
            free[batch] = penetrating_points(part, query, Rk[batch], tk[batch], sel, P) <= P["collision_allow"]
            cand += batch
            if budget <= 0:
                break

        for lst in groups.values():                              # seating
            ok = [k for k in lst if tested[k] and free[k]]
            if not ok or free[lst[0]]:
                continue                                         # nothing free, or the best position is already free
            lo_c, hi_c = coef[ok[0]].copy(), coef[lst[0]].copy()
            for _ in range(8):                                   # 1/256 of the way: well under the allowance
                mid = (lo_c + hi_c) / 2
                Rm, tm = position(mid)
                if penetrating_points(part, query, Rm[None], tm[None], sel, P)[0] <= P["collision_allow"]:
                    lo_c = mid                                   # still free: push further in
                else:
                    hi_c = mid
            seated[ok[0]] = position(lo_c)
        rows.append(dict(pose=pose["id"], part=part.name, tested=int(tested.sum()), free=int(free.sum()),
                         face_sets=len(groups), seated=len(seated)))
    df = pd.DataFrame(rows, columns=["pose", "part", "tested", "free", "face_sets", "seated"])
    df.to_csv(os.path.join(ctx["data"], "step6_collision.csv"), index=False)
    ctx["funnel"].append(("poses with a collision-free position", int((df.free > 0).sum())))
    print(f"  {int(df.tested.sum())} positions tested for collision -> {int((df.free > 0).sum())} poses have a free one, "
          f"{int(df.seated.sum())} seated by bisection")
