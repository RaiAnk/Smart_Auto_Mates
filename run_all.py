"""
run_all.py : the whole method, end to end, on one STEP file and one face selection.

    python run_all.py                                  # the assignment's lathe, the chuck key's four flats
    python run_all.py --part "Jaw 1 Internal" --faces 24,30,23,31,25,29
    python run_all.py --step other.stp --part NAME --faces 1,2,3
    python run_all.py --plots-only                     # redraw the figures from the saved data

METHOD  Complementary Carrier Matching: match the surfaces under the faces against
        their flipped counterparts, derive the pose, and reject through three checks.

    step 1  load and reduce        STEP file -> parts -> carriers (surfaces)
    step 2  build the template     selected faces -> the complement a counterpart must offer
    step 3  invariant-pruned search  assignments that keep the group's angles and distances
    step 4  solve the pose         exact position; CHECK 1: gaps in range
    step 5  explore the freedom    every position along the slide / turn the mate still allows
    step 6  collision and seating  CHECK 2: the solids do not interpenetrate
    step 7  exact overlap          CHECK 3: the real faces meet
    step 8  classify and report    exact / clearance, every instance once, occupancy
    step 9  figures                what each step did, drawn from the data it saved

Mid-way data goes to data/, the answer and the figures to results/.
The guard (guard.py) is on for the whole run: few CPUs, bursts with rests, pause at 96 C.
"""
import argparse
import json
import os
import sys
import time

import guard

guard.setup()                                    # thread guard FIRST: numpy reads these limits when it is imported

import numpy as np                               # noqa: E402
import pandas as pd                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

PARAMS = dict(
    tol=0.02,                 # mm   surfaces closer than this coincide
    ang_tol_deg=0.5,          # deg  directions closer than this are parallel
    clearance_max=1.0,        # mm   the largest gap still called a fit
    min_coverage=0.5,         # per surface: contact / min(selected, touched) area
    min_engagement=0.1,       # whole mate: contact / selected area
    samples=300,              # sample points on the selected faces
    body_samples=3000,        # surface points of a body for the collision test
    mc_samples=768,           # random positions tried along a mate's freedom
    penetration=0.15,         # mm   deeper than this inside the other solid is a collision
    collision_allow=2,        # penetrating sample points tolerated (sampling noise)
    collision_margin=5.0,     # mm   target surface this close to the body is tested
    max_hypotheses=200000,    # per part, a safety valve
    seed=0,
)

STEPS = [("1 load and reduce", "step1_load_carriers"), ("2 build the template", "step2_template"),
         ("3 invariant-pruned search", "step3_prune_search"), ("4 solve the pose, check gaps", "step4_solve_pose"),
         ("5 explore the freedom", "step5_explore_freedom"), ("6 collision and seating", "step6_collision"),
         ("7 exact overlap", "step7_overlap"), ("8 classify and report", "step8_report")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default=os.path.join(HERE, "input", "WM290V_RedrawStart.stp"))
    ap.add_argument("--part", default="Assem1/Key", help="part: index, name or path fragment")
    ap.add_argument("--faces", default="1,3,15,17", help="comma-separated face ids on that part")
    ap.add_argument("--only-parts", default="", help="search only parts whose path contains this text (for a quick try)")
    ap.add_argument("--plots-only", action="store_true")
    a = ap.parse_args()

    data, results = os.path.join(HERE, "data"), os.path.join(HERE, "results")
    os.makedirs(data, exist_ok=True)
    os.makedirs(results, exist_ok=True)
    if a.plots_only:
        import step9_plots
        step9_plots.run(dict(data=data, results=results))
        return

    import fastgeom
    print(f"engine: {fastgeom.ENGINE}   file: {os.path.basename(a.step)}   part: {a.part}   faces: {a.faces}")
    ctx = dict(step_file=a.step, query_part=a.part, faces=[int(x) for x in a.faces.split(",")], params=dict(PARAMS),
               data=data, results=results, funnel=[])
    timings, t_all = [], time.time()
    for title, module in STEPS:
        guard.check(f"step {title}")
        t0, idle0 = time.time(), guard.idle_seconds()
        print(f"STEP {title}", flush=True)
        __import__(module).run(ctx)
        if module == "step1_load_carriers" and a.only_parts:      # a quick try on part of the assembly
            ctx["all_parts"] = ctx["parts"]                         # the query part is still looked up in all of them
            keep = [p for p in ctx["parts"] if a.only_parts.lower() in p.path.lower()]
            print(f"  (searching only {len(keep)} of {len(ctx['parts'])} parts: '{a.only_parts}')")
            ctx["parts"] = keep
        wall = time.time() - t0
        timings.append(dict(step=title, work_seconds=round(wall - (guard.idle_seconds() - idle0), 2),
                            wall_seconds=round(wall, 2)))
    pd.DataFrame(timings).to_csv(os.path.join(results, "timings.csv"), index=False)
    json.dump(dict(guard=guard.report(), engine=fastgeom.ENGINE, wall_seconds=round(time.time() - t_all, 1)),
              open(os.path.join(results, "run_info.json"), "w"), indent=1)

    print("STEP 9 figures", flush=True)
    import step9_plots
    step9_plots.run(ctx)
    g = guard.report()
    print(f"done in {time.time() - t_all:.0f} s ({g['rested_s']:.0f} s resting, {g['pauses']} thermal pause(s)); "
          f"answer in results/matches.json")


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
