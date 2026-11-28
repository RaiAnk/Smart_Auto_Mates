"""
STEP 3 : INVARIANT-PRUNED SEARCH  (template -> candidate surface assignments)

WHY     Each selected flat, on its own, matches every flat face in the machine.
        What makes the selection unique is how its surfaces sit RELATIVE to each
        other, and those relations (angles, distances) are the same wherever the
        part is placed.  So candidates are pruned on those relations alone, and
        no position or orientation ever has to be guessed.
INPUT   ctx["sel"] (template, search order), ctx["parts"]
OUTPUT  ctx["hypotheses"]         list of (part, [target carrier per template carrier in search order])
        data/step3_hypotheses.csv
        data/step3_pruning.csv    per part: candidates by kind alone vs after the relations
        data/step3_invariants.npz the relation of the first two template surfaces, for every candidate pair
METHOD  Depth-first assignment.  A candidate for the next template carrier must
        (a) be the right kind, side and size, (b) reproduce the angle and the
        distance to every carrier already placed, (c) lie within the selection's
        own width of them.  Distances may differ by the allowed clearance only.
"""
import math
import os

import numpy as np
import pandas as pd

import guard
from step1_load_carriers import CONE, CYL, PLANE, SPHERE

LINES = (CYL, CONE)                                              # carriers that have an axis


def by_kind(tau, part, P):
    """Positions (in the part's per-kind arrays) of carriers that could receive template carrier tau,
    judged by kind, side and size alone."""
    A = part.arrays()[tau.kind]
    if len(A["ids"]) == 0:
        return np.zeros(0, dtype=int)
    if tau.kind == PLANE:
        return np.arange(len(A["ids"]))                          # any plane: nothing to tell them apart yet
    ok = A["convex"] == tau.convex
    if tau.kind == CONE:
        ok &= np.abs(A["ang"] - tau.ang) <= math.radians(P["ang_tol_deg"])
    else:
        gap = (A["r"] - tau.r) if not tau.convex else (tau.r - A["r"])    # a hole may be larger than its shaft
        ok &= (gap >= -P["tol"]) & (gap <= P["clearance_max"])
    return np.nonzero(ok)[0]


def relation(k1, d1, c1, e1, k2, d2, c2, e2, par_cos):
    """The pose-invariant relation of a carrier pair: (cos angle, distance, has_distance, gap_sensitive).
    The second carrier may be an array of carriers."""
    d2, c2, e2 = np.atleast_2d(d2), np.atleast_2d(c2), np.atleast_1d(e2)
    n = len(d2)
    cos, dist, has, sens = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool), False
    if k1 != SPHERE and k2 != SPHERE:
        cos = d2 @ d1
        if CYL in (k1, k2):
            cos = np.abs(cos)                                    # a cylinder axis has no sign
    perp = math.sqrt(max(0.0, 1 - par_cos ** 2))
    if k1 == PLANE and k2 == PLANE:                              # parallel planes: their separation
        raw = d2 @ d1
        has = np.abs(raw) > par_cos
        dist, sens = np.where(has, e2 - np.sign(raw) * e1, 0.0), True
    elif k1 == PLANE and k2 in LINES:                            # axis parallel to a plane: its height above it
        has = np.abs(d2 @ d1) < perp
        dist, sens = np.where(has, c2 @ d1 - e1, 0.0), True
    elif k1 in LINES and k2 == PLANE:
        has = np.abs(d2 @ d1) < perp
        dist, sens = np.where(has, d2 @ c1 - e2, 0.0), True
    elif k1 in LINES and k2 in LINES:                            # two axes: distance between the lines
        w = c2 - c1
        cr = np.cross(d1, d2)
        ncr = np.linalg.norm(cr, axis=1)
        par = ncr < 1e-6
        skew_d = np.abs(np.einsum("ij,ij->i", w, cr)) / np.where(par, 1.0, ncr)
        dist = np.where(par, np.linalg.norm(w - np.outer(w @ d1, d1), axis=1), skew_d)
        has[:] = True
    elif k1 == PLANE and k2 == SPHERE:
        dist, sens = c2 @ d1 - e1, True
        has[:] = True
    elif k1 == SPHERE and k2 == PLANE:
        dist, sens = d2 @ c1 - e2, True
        has[:] = True
    elif k1 in LINES and k2 == SPHERE:
        w = c2 - c1
        dist = np.linalg.norm(w - np.outer(w @ d1, d1), axis=1)
        has[:] = True
    elif k1 == SPHERE and k2 in LINES:
        w = c1 - c2
        dist = np.linalg.norm(w - np.einsum("ij,ij->i", w, d2)[:, None] * d2, axis=1)
        has[:] = True
    else:                                                        # two centres
        dist = np.linalg.norm(c2 - c1, axis=1)
        has[:] = True
    return cos, dist, has, sens


def distance_window(t1, t2, sens, P):
    """How far a target distance may differ from the template's."""
    c, tol = P["clearance_max"], P["tol"]
    if not sens:
        return -(tol + 2 * c), tol + 2 * c                       # axes may sit off-centre in their play
    if t1.kind == PLANE and t2.kind == PLANE:                    # a target plane sits a gap g >= 0 behind the template's
        return (-(2 * c + tol), tol) if float(t1.d @ t2.d) < 0 else (-(c + tol), c + tol)
    return -(c + tol), 2 * c + tol                               # plane to axis or to centre


def keep_consistent(t1, t2, c1, part, cand, P, reach):
    """Of the candidates for t2, keep those that relate to c1 the way t2 relates to t1."""
    if len(cand) == 0:
        return cand
    A = part.arrays()[t2.kind]
    ang = math.radians(P["ang_tol_deg"])
    par = math.cos(ang)
    tc, td, th, _ = relation(t1.kind, t1.d, t1.c, t1.e, t2.kind, t2.d, t2.c, t2.e, par)
    cc, cd, ch, sens = relation(c1.kind, c1.d, c1.c, c1.e, t2.kind, A["d"][cand], A["c"][cand], A["e"][cand], par)
    ok = np.abs(np.arccos(np.clip(cc, -1, 1)) - math.acos(max(-1.0, min(1.0, float(tc[0]))))) <= 2 * ang   # same angle
    if th[0]:
        lo, hi = distance_window(t1, t2, sens, P)
        ok &= ch & (cd - td[0] >= lo) & (cd - td[0] <= hi)                                              # same distance
    apart = np.maximum(0.0, np.maximum(A["lo"][cand] - c1.hi, c1.lo - A["hi"][cand]))
    ok &= np.linalg.norm(apart, axis=1) <= reach                                                        # close enough
    return cand[ok]


def run(ctx):
    P, sel = ctx["params"], ctx["sel"]
    tpl = [sel["template"][i] for i in sel["order"]]              # template carriers in search order
    hyps, rows = [], []
    inv = dict(angle=[], dist=[], part=[])
    par = math.cos(math.radians(P["ang_tol_deg"]))

    for part in ctx["parts"]:
        if part is ctx["query"] or not part.carriers:
            continue
        guard.check(f"pruning {part.name}")
        A = part.arrays()
        first = [by_kind(t, part, P) for t in tpl]
        naive = float(np.prod([float(len(u)) for u in first]))    # assignments if only kind and size counted
        found = []
        if all(len(u) for u in first):
            def dfs(level, chosen, cands):
                if len(found) >= P["max_hypotheses"]:
                    return
                if level == len(tpl):
                    found.append(list(chosen))
                    return
                for a in cands[level]:
                    c1 = part.carriers[A[tpl[level].kind]["ids"][a]]
                    nxt, dead = list(cands), False
                    for later in range(level + 1, len(tpl)):
                        nxt[later] = keep_consistent(tpl[level], tpl[later], c1, part, nxt[later], P, sel["reach"])
                        if len(nxt[later]) == 0:
                            dead = True                           # a later carrier has nowhere to go: prune here
                            break
                    if not dead:
                        dfs(level + 1, chosen + [c1.uid], nxt)
            dfs(0, [], first)

            # for the figures: the relation of the first two template carriers, over candidate pairs of this part
            if len(tpl) >= 2:
                A2 = A[tpl[1].kind]
                for a in first[0][:150]:
                    c1 = part.carriers[A[tpl[0].kind]["ids"][a]]
                    cc, cd, ch, _ = relation(c1.kind, c1.d, c1.c, c1.e, tpl[1].kind, A2["d"][first[1]],
                                             A2["c"][first[1]], A2["e"][first[1]], par)
                    inv["angle"].append(np.degrees(np.arccos(np.clip(cc, -1, 1))))
                    inv["dist"].append(np.where(ch, cd, np.nan))
                    inv["part"].append(np.full(len(cc), part.index))
        hyps += [(part, f) for f in found]
        rows.append(dict(part=part.index, name=part.name, carriers=len(part.carriers),
                         by_kind_alone=naive, after_relations=len(found)))

    ctx["hypotheses"] = hyps
    pd.DataFrame(rows).to_csv(os.path.join(ctx["data"], "step3_pruning.csv"), index=False)
    pd.DataFrame([dict(part=p.index, name=p.name, **{f"t{i}": u for i, u in enumerate(f)}) for p, f in hyps]) \
        .to_csv(os.path.join(ctx["data"], "step3_hypotheses.csv"), index=False)
    if inv["angle"] and len(tpl) >= 2:
        tc, td, th, sens = relation(tpl[0].kind, tpl[0].d, tpl[0].c, tpl[0].e, tpl[1].kind, tpl[1].d, tpl[1].c, tpl[1].e, par)
        lo, hi = distance_window(tpl[0], tpl[1], sens, P)
        ang, dist, pid = (np.concatenate(inv[k]) for k in ("angle", "dist", "part"))
        if len(ang) > 400000:                                     # keep the file small
            keep = np.random.default_rng(0).choice(len(ang), 400000, replace=False)
            ang, dist, pid = ang[keep], dist[keep], pid[keep]
        np.savez(os.path.join(ctx["data"], "step3_invariants.npz"), angle=ang, dist=dist, part=pid,
                 template_angle=float(np.degrees(np.arccos(np.clip(tc[0], -1, 1)))),
                 template_dist=float(td[0]) if th[0] else np.nan, window=np.array([lo, hi]),
                 kinds=np.array([tpl[0].kind, tpl[1].kind]))
    naive_total = sum(r["by_kind_alone"] for r in rows)
    ctx["funnel"].append(("assignments by kind and size alone", naive_total))
    ctx["funnel"].append(("after angles, distances, locality", len(hyps)))
    print(f"  {naive_total:.3g} assignments by kind alone -> {len(hyps)} after the relations "
          f"({sum(1 for r in rows if r['after_relations'])} of {len(rows)} parts still in play)")
