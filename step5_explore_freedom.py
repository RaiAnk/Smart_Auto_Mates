"""
STEP 5 : EXPLORE THE FREEDOM OF THE MATE  (one pose -> every position along its own freedom)

WHY     A pose from step 4 is not one position but a family: a key can still
        slide along its socket, a pin can turn.  Along that freedom the part may
        meet SEVERAL separate sockets that share the same surfaces (four slots
        around a chuck), and only some positions are ones it can actually reach.
        So the freedom is sampled and every sample scored for contact.
INPUT   ctx["poses"] (from step 4)
OUTPUT  each pose gains: Rk, tk (K candidate positions), coef (their coordinates along the
        freedom), groups (positions grouped by the set of target faces they touch)
        data/step5_exploration.csv   per pose: positions tried, face sets found, best contact
METHOD  positions = "stay put" + line the selection up with each target face along each free
        slide + 15 degree steps about a free axis + a Monte Carlo sample of the whole freedom.
        contact   = the fast geometry test (GPU / C++ / NumPy): for each sample point of the
                    selected faces, the target face it lands on.
"""
import itertools
import math
import os

import numpy as np
import pandas as pd

import fastgeom
import guard
from step2_template import motions


def positions_along_freedom(part, R, t, target_of, sel, P, cap=24):
    """Motions (in the frame of the selection) worth testing.  Returns (Rg, tg, coef)."""
    F, W = sel["F"], sel["W"]
    nt, nr = len(F), len(W)
    args = (sel["origin"], F, W, sel["V"])
    if nt + nr == 0:                                              # fully fixed: there is only one position
        return (*motions(*args, np.zeros((1, 0)), np.zeros((1, 0))), np.zeros((1, 0)))
    moved = sel["outline"] @ R.T + t                              # true extent of the selected faces
    outlines = [o for hs in target_of for c in hs for f in c.faces if len(o := part.face_outline(f))]
    stops = []
    for f in F @ R.T:                                             # each free slide direction, at the target
        q = moved @ f
        vals = [0.0]                                              # 0 = stay where step 4 put it
        for o in outlines:
            v = o @ f
            vals += [(v.min() + v.max()) / 2 - (q.min() + q.max()) / 2,   # centre on this face
                     v.min() - q.min(), v.max() - q.max()]                # flush with either end of it
        uniq = []
        for v in sorted(vals, key=abs):
            if all(abs(v - u) > 1e-3 for u in uniq):              # (an exact seat can lie very close to "stay put")
                uniq.append(v)
        if len(uniq) > cap:
            keep = np.linspace(0, len(uniq) - 1, cap).round().astype(int)
            uniq = [uniq[i] for i in sorted(set(keep.tolist()) | {0})]
        stops.append(uniq)
    turns = [list(np.radians(np.arange(0, 360, 15)))] * nr if nr == 1 else [[0.0]] * nr
    grid = np.array(list(itertools.product(*stops, *turns))).reshape(-1, nt + nr)
    rng = sel["mc_rng"]
    if len(grid) > 2048:
        grid = np.vstack([grid[:1], grid[np.sort(rng.choice(len(grid) - 1, 2047, replace=False)) + 1]])
    lo = np.array([min(u) for u in stops] + [-math.pi] * nr)
    hi = np.array([max(u) for u in stops] + [math.pi] * nr)
    rand = rng.uniform(lo, hi, size=(P["mc_samples"], nt + nr))  # Monte Carlo over the whole freedom
    if nr >= 2:                                                   # a ball joint: any attitude, not a box of angles
        v = rng.normal(size=(P["mc_samples"], nr))
        rand[:, nt:] = v * rng.uniform(0, math.pi, size=(P["mc_samples"], 1)) / np.linalg.norm(v, axis=1, keepdims=True)
    coef = np.vstack([grid, rand])
    return (*motions(*args, coef[:, :nt], coef[:, nt:]), coef)


def run(ctx):
    P, sel = ctx["params"], ctx["sel"]
    pts, owner, areas = sel["pts"], sel["owner"], sel["areas"]
    rows, explored = [], 0
    for pose in ctx["poses"]:
        guard.check("exploring a pose")
        part, R, t = pose["part"], pose["R"], pose["t"]
        Rg, tg, coef = positions_along_freedom(part, R, t, pose["target_of"], sel, P)
        Rk = np.einsum("ij,kjl->kil", R, Rg)                      # the pose, then the free motion
        tk = tg @ R.T + t
        explored += len(Rk)

        tris, tface, tgroup = [], [], []                          # triangles of the target faces, tagged by which
        for i, hs in enumerate(pose["target_of"]):                # selected surface they may be matched with
            for c in hs:
                for f in c.faces:
                    tr = part.face_triangles(f)
                    tris.append(tr)
                    tface.append(np.full(len(tr), f, dtype=np.int32))
                    tgroup.append(np.full(len(tr), i, dtype=np.int32))
        tris = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        pose.update(Rk=Rk, tk=tk, coef=coef, groups={}, quick={})
        if len(tris) == 0:
            continue
        centre = tris.reshape(-1, 3).mean(0)                      # recentre: keeps single precision accurate
        band = P["clearance_max"] + P["tol"] + part.mesh_lin + 0.05
        hits = fastgeom.contact_faces(pts, owner, tris - centre, np.concatenate(tface), np.concatenate(tgroup),
                                      Rk, tk - centre, band)
        frac = np.stack([(hits[:, owner == i] >= 0).mean(1) for i in range(len(areas))], 1)   # per selected surface
        total = frac @ areas                                      # contact area, roughly
        worst = np.round(frac.min(1), 2)                          # the worst-covered surface decides
        order = [k for k in np.lexsort((np.arange(len(total)), -total, -worst)) if worst[k] > 0]
        groups = {}
        for k in order:                                           # same touched faces = same place
            groups.setdefault(frozenset(hits[k][hits[k] >= 0].tolist()), []).append(int(k))
        pose.update(groups=groups, quick={k: q for q, lst in groups.items() for k in lst}, worst=worst, total=total)
        rows.append(dict(pose=pose["id"], part=part.name, positions=len(Rk), face_sets=len(groups),
                         best_worst_coverage=float(worst.max()) if len(worst) else 0.0))
    pd.DataFrame(rows).to_csv(os.path.join(ctx["data"], "step5_exploration.csv"), index=False)
    alive = sum(1 for p in ctx["poses"] if p["groups"])
    ctx["funnel"].append(("positions explored along the freedom", explored))
    ctx["funnel"].append(("poses with every surface touching", alive))
    print(f"  {explored} positions explored ({fastgeom.ENGINE} engine) -> {alive} poses where every surface touches something")
