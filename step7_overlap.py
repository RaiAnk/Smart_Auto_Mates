"""
STEP 7 : EXACT OVERLAP CHECK  (do the real faces meet, not just their infinite surfaces?)

WHY     Two infinite planes coincide over the whole of space; two faces on them
        may never meet.  Steps 5 and 6 used triangle meshes, which is fast but
        approximate.  The final say is exact: is each sample point of the
        selected faces inside a real, trimmed target face?
INPUT   ctx["poses"] with collision-free candidate positions (from step 6)
OUTPUT  ctx["found"]          matches keyed by (part, set of touched faces)
        data/step7_overlap.csv   every position examined, with its coverage and verdict
METHOD  Each sample point is projected onto the target surface and classified against the
        face's boundary in the face's own (u, v) parameters (u is periodic on round surfaces
        and is first brought into the face's own range).  A mate needs EVERY selected surface
        to touch: contact >= 50 % of the smaller of (selected area, touched area), and the
        whole mate must engage >= 10 % of the selection.
CHECK 3 of 3.
"""
import math
import os

import numpy as np
import pandas as pd
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepTools import BRepTools
from OCP.ElSLib import ElSLib
from OCP.gp import gp_Pnt, gp_Pnt2d
from OCP.TopAbs import TopAbs_IN, TopAbs_ON

import guard
from step1_load_carriers import CONE, CYL, PLANE, SPHERE


def project(p, c):
    """Nearest point of carrier c to p."""
    if c.kind == PLANE:
        return p - c.d * (p @ c.d - c.e)
    if c.kind == SPHERE:
        v = p - c.c
        return c.c + v * (c.r / max(np.linalg.norm(v), 1e-12))
    w = p - c.c
    h = w @ c.d
    rad = w - c.d * h
    lr = max(np.linalg.norm(rad), 1e-12)
    if c.kind == CYL:
        return c.c + c.d * h + rad * (c.r / lr)
    s = max(0.0, h * math.cos(c.ang) + lr * math.sin(c.ang))     # cone: nearest point on the generator line
    return c.c + c.d * (s * math.cos(c.ang)) + (rad / lr) * (s * math.sin(c.ang))


class FaceTester:
    """Is a point of a surface inside one trimmed face lying on that surface?"""

    def __init__(self, part, tol):
        self.part, self.tol, self.cache = part, tol, {}

    def inside(self, fid, p):
        box = self.part.face_box.get(fid)
        if box is not None and (np.any(p < box[0] - 10 * self.tol) or np.any(p > box[1] + 10 * self.tol)):
            return False                                         # cheap reject
        if fid not in self.cache:
            face = self.part.faces[fid]
            ad = BRepAdaptor_Surface(face, True)
            kind = self.part.face_kind[fid]
            surf = {PLANE: ad.Plane, CYL: ad.Cylinder, CONE: ad.Cone, SPHERE: ad.Sphere}[kind]()
            self.cache[fid] = (face, ad, surf, kind != PLANE, BRepTools.UVBounds_s(face))
        face, ad, surf, periodic, (u0, u1, v0, v1) = self.cache[fid]
        pnt = gp_Pnt(*p)
        u, v = ElSLib.Parameters_s(surf, pnt)
        if periodic:                                             # a face may straddle the seam of a round surface
            while u < u0 - 1e-9:
                u += 2 * math.pi
            while u > u1 + 1e-9:
                u -= 2 * math.pi
            if u < u0 - 1e-9:
                return False
        if v < v0 - 1e-6 or v > v1 + 1e-6 or u > u1 + 1e-6:
            return False
        cl = BRepClass_FaceClassifier()
        if ad.Value(u, v).Distance(pnt) <= 10 * self.tol:
            cl.Perform(face, gp_Pnt2d(u, v), 1e-7)               # exact, in the face's own parameters
        else:
            cl.Perform(face, pnt, self.tol)                      # parametrisation mismatch: fall back to 3D
        return cl.State() in (TopAbs_IN, TopAbs_ON)


def touched_faces(pts, owner, target_of, tester, R, t):
    """For every sample point moved to the position: the target face it lands on, or -1."""
    out = np.full(len(pts), -1, dtype=int)
    for k, (p, gi) in enumerate(zip(pts @ R.T + t, owner)):
        for c in target_of[gi]:
            x = project(p, c)
            fid = next((f for f in c.faces if tester.inside(f, x)), -1)
            if fid >= 0:
                out[k] = fid
                break
    return out


def coverage(hit, owner, areas, part):
    """Per selected surface: contact area, contact / min(selected area, touched area), the touched faces."""
    contact, score, faces = [], [], []
    for i, a in enumerate(areas):
        h = hit[owner == i]
        touched = sorted(set(h[h >= 0].tolist()))
        c = float((h >= 0).mean()) * a
        ta = sum(part.face_area(f) for f in touched)
        contact.append(c)
        faces.append(touched)
        score.append(c / min(a, ta) if touched and min(a, ta) > 0 else 0.0)
    return np.array(contact), np.array(score), faces


def same_surface(a, b, lin, ang):
    if a.kind == PLANE:
        return a.d @ b.d > math.cos(ang) and abs(a.e - b.e) <= lin
    if a.kind == SPHERE:
        return np.linalg.norm(a.c - b.c) <= lin
    if abs(a.d @ b.d) < math.cos(ang):
        return False
    w = b.c - a.c
    if a.kind == CONE:
        return a.d @ b.d > 0 and np.linalg.norm(w) <= lin
    return np.linalg.norm(w - a.d * (w @ a.d)) <= lin


def run(ctx):
    P, sel = ctx["params"], ctx["sel"]
    pts, owner, areas, template = sel["pts"], sel["owner"], sel["areas"], sel["template"]
    ang = math.radians(P["ang_tol_deg"])
    found, rows, testers = {}, [], {}
    for pose in ctx["poses"]:
        if not pose.get("cand"):
            continue
        guard.check("overlap test")
        part = pose["part"]
        tester = testers.setdefault(part.index, FaceTester(part, P["tol"]))
        worst, total, quick, free = pose["worst"], pose["total"], pose["quick"], pose["free"]
        taken, tries = [], {}
        for k in sorted(pose["cand"], key=lambda k: (-worst[k], -total[k], k)):      # best contact first
            if any(quick[k] & x for x in taken) or tries.get(quick[k], 0) >= 3:
                continue                                         # this place is settled, or has failed 3 times
            Rf, tf = pose["seated"].get(k, (pose["Rk"][k], pose["tk"][k]))
            final = [c.moved(Rf, tf) for c in template]
            # in place = the position leaves every selected surface on itself
            in_place = all(same_surface(x, y, P["clearance_max"] + P["tol"], 2 * ang) for x, y in zip(final, template))
            if not free[k] and not in_place:
                rows.append(dict(pose=pose["id"], part=part.name, verdict="collides", coverage=np.nan, contact=np.nan))
                continue
            hit = touched_faces(pts, owner, pose["target_of"], tester, Rf, tf)
            contact, score, touched = coverage(hit, owner, areas, part)
            ok = score.min() >= P["min_coverage"] and contact.sum() >= P["min_engagement"] * sel["area"]
            rows.append(dict(pose=pose["id"], part=part.name, verdict="mate" if ok else "too little overlap",
                             coverage=float(score.min()), contact=float(contact.sum())))
            if not ok:
                tries[quick[k]] = tries.get(quick[k], 0) + 1
                continue
            faces = frozenset(f for fs in touched for f in fs)
            taken.append(faces | quick[k])
            rec = found.setdefault((part.index, faces), dict(rots=set(), best=None))
            rec["rots"].add(pose["rot_sig"])                     # symmetric poses land on the same faces
            old = rec["best"]
            if old is not None and ((old["in_place"] and not in_place) or
                                    (old["in_place"] == in_place and old["contact"] >= contact.sum())):
                continue                                         # keep the one in place, else the larger contact
            rec["best"] = dict(part=part, faces=sorted(faces), fit=pose["fit"], gaps=pose["gaps"],
                               gap_min=round(min(pose["gaps"]), 6) + 0.0, gap_max=round(max(pose["gaps"]), 6) + 0.0,
                               coverage=float(min(score.min(), 1.0)), contact=float(contact.sum()), in_place=in_place,
                               collides=not free[k], R=Rf, t=tf, touched=touched, pose=pose["id"], k=int(k),
                               coef=pose["coef"][k].copy())
    ctx["found"] = found
    df = pd.DataFrame(rows, columns=["pose", "part", "verdict", "coverage", "contact"])
    df.to_csv(os.path.join(ctx["data"], "step7_overlap.csv"), index=False)
    ctx["funnel"].append(("positions passing the overlap check", int((df.verdict == "mate").sum())))
    print(f"  {len(df)} candidate positions -> {int((df.verdict == 'mate').sum())} pass the exact overlap check "
          f"({dict(df.verdict.value_counts())})")
