"""
STEP 8 : CLASSIFY AND REPORT  (surviving positions -> the answer)

WHY     The assignment asks for three things per mate: which part, which faces,
        and whether the fit is exact or sliding.  It also asks for ALL instances,
        each once.  This step turns what survived the three checks into that list.
INPUT   ctx["found"] (from step 7)
OUTPUT  ctx["matches"]
        results/matches.json      the full answer, with poses
        results/matches.csv       one row per mate
        results/results.xlsx      matches, per-surface gaps, the funnel, the parts table
        results/funnel.csv        how many candidates each step let through
        data/step8_slide_curves.csv   contact and collision along the free slide of each mate
METHOD  fit       exact when every gap is within tol, clearance when within the clearance limit
        instance  one per distinct set of touched faces; symmetric poses are counted, not repeated
        occupancy at the found position, does the body run into any OTHER part?  A socket that
                  holds something is still a socket: it is reported with the part in the way named.
"""
import json
import os

import numpy as np
import pandas as pd

import fastgeom
import guard
from step6_collision import penetrating_points


def occupancy(match, ctx):
    """Names of other parts the query body would run into at the found position."""
    P, sel, query = ctx["params"], ctx["sel"], ctx["query"]
    moved = sel["body"] @ match["R"].T + match["t"]
    blo, bhi = moved.min(0), moved.max(0)
    blocked = []
    for other in ctx["parts"]:
        if other is query or other is match["part"] or other.bbox is None:
            continue
        if np.any(other.bbox[1] < blo) or np.any(other.bbox[0] > bhi):
            continue                                             # nowhere near
        guard.check(f"occupancy against {other.name}")
        T, _, lo, hi = other.solid_mesh()
        m = P["collision_margin"]
        Tn = T[np.all((hi >= blo - m) & (lo <= bhi + m), axis=1)]
        if len(Tn) == 0:
            continue
        centre = Tn.reshape(-1, 3).mean(0)
        depth = max(P["penetration"], other.mesh_lin + query.mesh_lin + 0.05)
        n = int(fastgeom.penetration(sel["body"], Tn - centre, match["R"][None], (match["t"] - centre)[None], depth).sum())
        if n > max(P["collision_allow"], 0.002 * len(sel["body"])):
            blocked.append(other.name)
    return blocked


def slide_curve(match, ctx, n=81):
    """Contact and collision as the part slides along its one free direction, through the found position."""
    P, sel = ctx["params"], ctx["sel"]
    if len(sel["F"]) != 1 or len(sel["W"]) != 0:
        return []                                                # only meaningful for a single free slide
    pose = ctx["poses"][match["pose"]]
    part, R, t = match["part"], match["R"], match["t"]
    f = R @ sel["F"][0]                                          # the free direction, at the target
    span = 1.6 * float(np.ptp(sel["outline"] @ sel["F"][0]))     # a bit more than the selection is long
    s = np.linspace(-span, span, n)
    Rk = np.repeat(R[None], n, 0)
    tk = t[None, :] + s[:, None] * f[None, :]
    tris, tface, tgroup = [], [], []
    for i, hs in enumerate(pose["target_of"]):
        for c in hs:
            for fid in c.faces:
                tr = part.face_triangles(fid)
                tris.append(tr)
                tface.append(np.full(len(tr), fid, dtype=np.int32))
                tgroup.append(np.full(len(tr), i, dtype=np.int32))
    tris = np.concatenate(tris)
    centre = tris.reshape(-1, 3).mean(0)
    hits = fastgeom.contact_faces(sel["pts"], sel["owner"], tris - centre, np.concatenate(tface), np.concatenate(tgroup),
                                  Rk, tk - centre, P["clearance_max"] + P["tol"] + part.mesh_lin + 0.05)
    frac = np.stack([(hits[:, sel["owner"] == i] >= 0).mean(1) for i in range(len(sel["areas"]))], 1)
    contact = (frac @ sel["areas"]) / sel["area"]                # share of the selected area in contact
    pen = penetrating_points(part, ctx["query"], Rk, tk, sel, P)
    return [dict(slide_mm=float(a), contact=float(b), penetrating_points=int(c)) for a, b, c in zip(s, contact, pen)]


def run(ctx):
    P, sel = ctx["params"], ctx["sel"]
    matches = []
    for rec in ctx["found"].values():
        if rec["best"] is not None:
            rec["best"]["symmetric_poses"] = len(rec["rots"])
            matches.append(rec["best"])
    # one physical socket can show up with slightly different face sets: keep the larger contact
    matches.sort(key=lambda m: (-m["contact"], m["part"].index))
    kept = []
    for m in matches:
        if not any(k["part"] is m["part"] and set(k["faces"]) & set(m["faces"]) for k in kept):
            kept.append(m)
    kept.sort(key=lambda m: (not m["in_place"], m["part"].index, m["faces"]))

    curves = []
    for i, m in enumerate(kept):
        m["blocked_by"] = [] if m["in_place"] else occupancy(m, ctx)
        m["where"] = ("already mated here" if m["in_place"] else
                      "occupied by " + ", ".join(m["blocked_by"]) if m["blocked_by"] else "free socket")
        guard.check("slide curve")
        curves += [dict(match=i + 1, part=m["part"].name, **row) for row in slide_curve(m, ctx)]
    ctx["matches"] = kept
    ctx["funnel"].append(("mates reported", len(kept)))

    # ---- write the answer ----
    res, data = ctx["results"], ctx["data"]
    out = dict(step_file=os.path.basename(ctx["step_file"]), part=ctx["query"].path, faces=ctx["faces"],
               selected_area_mm2=round(sel["area"], 2), freedom=sel["pair"], engine=fastgeom.ENGINE, params=P,
               matches=[dict(part=m["part"].path, part_name=m["part"].name, part_index=m["part"].index, faces=m["faces"],
                             fit=m["fit"], gap_min_mm=m["gap_min"], gap_max_mm=m["gap_max"],
                             coverage=round(m["coverage"], 3), contact_area_mm2=round(m["contact"], 2),
                             where=m["where"], in_place=m["in_place"], blocked_by=m["blocked_by"],
                             overlaps_as_modelled=m["collides"], symmetric_poses=m["symmetric_poses"],
                             rotation=np.round(m["R"], 6).tolist(), translation=np.round(m["t"], 4).tolist(),
                             surfaces=[dict(selected_faces=g, target_faces=t, gap_mm=round(gap, 4) + 0.0)
                                       for g, t, gap in zip(sel["groups"], m["touched"], m["gaps"])])
                        for m in kept])
    json.dump(out, open(os.path.join(res, "matches.json"), "w"), indent=1)
    table = pd.DataFrame([dict(match=i + 1, part=m["part_name"], faces=str(m["faces"]), fit=m["fit"],
                               gap_min_mm=m["gap_min_mm"], gap_max_mm=m["gap_max_mm"], coverage=m["coverage"],
                               contact_area_mm2=m["contact_area_mm2"], where=m["where"],
                               symmetric_poses=m["symmetric_poses"]) for i, m in enumerate(out["matches"])])
    table.to_csv(os.path.join(res, "matches.csv"), index=False)
    surfaces = pd.DataFrame([dict(match=i + 1, part=m["part_name"], selected_faces=str(s["selected_faces"]),
                                  target_faces=str(s["target_faces"]), gap_mm=s["gap_mm"])
                             for i, m in enumerate(out["matches"]) for s in m["surfaces"]])
    funnel = pd.DataFrame(ctx["funnel"], columns=["stage", "count"])
    funnel.to_csv(os.path.join(res, "funnel.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(data, "step8_slide_curves.csv"), index=False)
    try:                                                         # the same tables as one Excel workbook
        with pd.ExcelWriter(os.path.join(res, "results.xlsx")) as xl:
            table.to_excel(xl, sheet_name="matches", index=False)
            surfaces.to_excel(xl, sheet_name="gaps per surface", index=False)
            funnel.to_excel(xl, sheet_name="funnel", index=False)
            pd.read_csv(os.path.join(data, "step1_parts.csv")).to_excel(xl, sheet_name="parts", index=False)
    except ImportError:
        print("  (openpyxl not installed: skipped results.xlsx)")

    print(f"  {len(kept)} mate(s):")
    for i, m in enumerate(kept, 1):
        print(f"    {i}. {m['part'].name}  faces {m['faces']}  {m['fit']} fit, gap {m['gap_min']:g}..{m['gap_max']:g} mm, "
              f"coverage {m['coverage']:.0%}, {m['where']}")
