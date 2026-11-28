# Auto-mating pipeline

Pick a few faces on one part of a CAD assembly; this finds every place in the assembly where
those faces fit, on which part, and whether the fit is exact or sliding.

Method: **Complementary Carrier Matching**. Match the surfaces under the faces against their
flipped counterparts, derive the position, and reject through three checks.

Video: [explainer_small.mp4](explainer_small.mp4) (1 min 50 s), 
https://github.com/user-attachments/assets/38ced713-ab92-4b50-afda-fee2f71c7919
Rhe problem and the method on the lathe below.

## Run it

```
pip install -r requirements.txt
python run_all.py            # the lathe in input/, the four flats of the chuck key
```

Another selection: `python run_all.py --part "Jaw 1 Internal" --faces 24,30,23,31,25,29`.
Another file: `python run_all.py --step FILE.stp --part NAME --faces 1,2,3`.
Redraw the figures only: `python run_all.py --plots-only`.

## The steps

| Step | File | What it does | Why |
|---|---|---|---|
| 1 Load and reduce | `step1_load_carriers.py` | STEP file → parts → the surface under each face (its *carrier*) | A mate is between surfaces, not faces; a surface split into many faces becomes one thing |
| 2 Build the template | `step2_template.py` | Flip the selected surfaces: material on the other side | A shaft needs a hole. This is exactly what a counterpart must offer |
| 3 Invariant-pruned search | `step3_prune_search.py` | Assign template surfaces to target surfaces, keeping the group's angles and distances | Those relations do not change when a part is moved, so no position is ever guessed |
| 4 Solve the pose | `step4_solve_pose.py` | Exact position from the assignment. **Check 1:** every gap in range | The gap decides fit or no fit, and exact or clearance |
| 5 Explore the freedom | `step5_explore_freedom.py` | Try every position along the slide or turn the mate still allows | Finds separate sockets on shared surfaces, and a reachable position |
| 6 Collision and seating | `step6_collision.py` | **Check 2:** the two solids do not interpenetrate; push in until it stops | Faces can touch where the part cannot enter |
| 7 Exact overlap | `step7_overlap.py` | **Check 3:** the real, trimmed faces meet | Infinite surfaces agree where faces never do |
| 8 Classify and report | `step8_report.py` | Exact or clearance, every instance once, what occupies a socket | The answer the assignment asks for |
| 9 Figures | `step9_plots.py` | Draws what each step did, from the data it saved | So the method can be checked by eye |

Each file starts with its own WHY / INPUT / OUTPUT / METHOD.

## What comes out

- `results/matches.json`, `matches.csv`, `results.xlsx`: the answer.
- `results/overview.png` and `fig1` to `fig6`: the figures.
- `results/funnel.csv`, `timings.csv`, `run_log.txt`, `run_info.json`: how the run went.
- `data/`: what each step saved on the way (`step1_…` to `step8_…`).

## Result on the lathe

The four flats of the chuck key (a 7.8 mm square), searched against the other 64 parts:

| Mate | Part | Faces | Fit | Gap | Where |
|---|---|---|---|---|---|
| 1 | Pinion M1.8 10T | 3, 5, 7, 11 | clearance | 0.2 mm per side | already mated here |
| 2 | Pinion M1.8 10T (second) | 3, 5, 7, 11 | clearance | 0.2 mm per side | free socket |
| 3 | Pinion M1.8 10T (third) | 3, 5, 7, 11 | clearance | 0.2 mm per side | free socket |

842 billion possible surface assignments were cut to 2,416 by the relations, 656 passed the gap
check, 24 had a collision-free position, and 3 mates remained. The run took 5 min 23 s on the
laptop under the guard with the ready-built CUDA library (197 s of work in the eight steps,
120 s of enforced rest), most of it in the collision step.

![overview](results/overview.png)

![seating](results/fig5_seating.png)

## Speed and safety

- **Four engines** for the two slow geometry tests, picked automatically, fastest first:
  `cuda` (the CUDA kernels ready compiled, needs only an NVIDIA driver), `gpu` (CuPy compiles
  them on the spot), `cpp` (plain C++, any machine), `numpy`. All give the same answer;
  `python fastgeom.py` compares them. Force one with `PIPELINE_ENGINE=cuda|gpu|cpp|numpy`.
- **Nothing to compile.** `cpp/` ships the libraries ready built: the C++ one for Windows,
  Linux and macOS (Intel and ARM), the CUDA one for Windows. They need no CUDA toolkit, no
  CuPy and no compiler. On Linux with an NVIDIA card, `pip install cupy-cuda12x` gives the
  `gpu` engine, or `python cpp/build.py --cuda` builds the CUDA library there.
- **Guard** (`guard.py`), on by default: 4 CPUs at low priority, 15 s of work then 10 s of rest,
  a pause at 96 °C until 71 °C. It reads the GPU temperature; the CPU core temperature is not
  readable on Windows without administrator rights. `PIPELINE_GUARD=0` switches it off.

## Limits

Planes, cylinders, cones and spheres only (freeform faces are set aside). It reports what fits
geometrically, not what the designer intended. One target part at a time.
