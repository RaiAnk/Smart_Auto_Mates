"""
STEP 9 : FIGURES  (what each step did, drawn from the data it saved)

WHY     A method is easier to trust when you can see each step doing its job:
        how much the reduction shrinks the problem, how hard the relations
        prune, where the gaps fall, where along its slide the part actually seats.
INPUT   data/*.csv, data/*.npz, results/funnel.csv, results/matches.csv  (files only: this step
        can be re-run on its own with  python run_all.py --plots-only)
OUTPUT  results/fig1_reduction.png    faces vs surfaces, by kind
        results/fig2_funnel.png       candidates surviving each step
        results/fig3_relations.png    the one relation that does most of the pruning
        results/fig4_gaps.png         the gap on every surface of every mate
        results/fig5_seating.png      contact and collision along each mate's free slide
        results/fig6_time.png         where the time goes
        results/overview.png          the four key figures on one sheet
DESIGN  One idea per figure, the finding in the title.  One accent colour for "what matters",
        grey for context, a second colour only where two things are compared.  Light grid on the
        value axis only, labels on the marks instead of a legend where there is room.
"""
import os

import matplotlib

matplotlib.use("Agg")                                            # no window: we only write files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

INK, MUTED, GRID, PAPER = "#191919", "#666666", "#e6e8eb", "#ffffff"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#c3c8cf"   # accent, comparison, third, context


def style():
    sns.set_theme(style="white", rc={
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})


def heading(ax, title, subtitle=""):
    """The finding as the title, the reading instructions as a quieter line under it."""
    ax.set_title(title + "\n", fontsize=13, fontweight="bold", color=INK, pad=14 if subtitle else 8, loc="left")
    if subtitle:
        ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED, va="bottom")


def count_label(v):
    if v >= 1e9:
        return f"{v / 1e9:,.0f} billion"
    return f"{v / 1e6:.1f} million" if v >= 1e6 else f"{v:,.0f}"


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------------------ figure 1
def fig_reduction(data, ax=None):
    parts = pd.read_csv(os.path.join(data, "step1_parts.csv"))
    cars = pd.read_csv(os.path.join(data, "step1_carriers.csv"))
    kinds = ["plane", "cylinder", "cone", "sphere"]
    faces = parts[kinds].sum()
    surf = cars.kind.value_counts().reindex(kinds).fillna(0)
    own = ax is None
    fig, ax = (plt.subplots(figsize=(7.4, 4.0)) if own else (ax.figure, ax))
    y = np.arange(len(kinds))
    ax.barh(y - 0.19, faces.values, height=0.34, color=GREY, label="faces")
    ax.barh(y + 0.19, surf.values, height=0.34, color=BLUE, label="surfaces (carriers)")
    for yy, f, s in zip(y, faces.values, surf.values):
        ax.text(f, yy - 0.19, f"  {f:,.0f}", va="center", fontsize=9, color=MUTED)
        ax.text(s, yy + 0.19, f"  {s:,.0f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, kinds)
    ax.invert_yaxis()
    ax.set_xlim(0, faces.max() * 1.18)
    ax.xaxis.grid(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("count in the assembly")
    ax.legend(loc="lower right", fontsize=9)
    free = int(parts["freeform"].sum())
    heading(ax, f"Step 1: {int(faces.sum()):,} analytic faces lie on {int(surf.sum()):,} surfaces",
            f"Faces sharing a surface become one carrier.  {free:,} freeform faces are set aside.")
    return save(fig, os.path.join(os.path.dirname(data), "results", "fig1_reduction.png")) if own else None


# ------------------------------------------------------------------ figure 2
FUNNEL = ["assignments by kind and size alone", "after angles, distances, locality", "pass the gap check (distinct)",
          "poses with every surface touching", "poses with a collision-free position", "mates reported"]
FUNNEL_SHORT = ["candidates by kind and size", "keep the group's angles and distances  (step 3)",
                "gaps in range  (step 4)", "every surface touches  (step 5)", "no collision  (step 6)",
                "real faces overlap: mates  (steps 7, 8)"]


def fig_funnel(results, ax=None):
    f = pd.read_csv(os.path.join(results, "funnel.csv")).set_index("stage")["count"]
    vals = [float(f.get(s, np.nan)) for s in FUNNEL]
    own = ax is None
    fig, ax = (plt.subplots(figsize=(7.8, 4.2)) if own else (ax.figure, ax))
    y = np.arange(len(vals))
    shown = [max(v, 1.0) for v in vals]                          # log axis: a bar needs a positive length
    ax.barh(y, shown, height=0.62, color=[GREY] + [BLUE] * (len(vals) - 1), left=0.6)
    for yy, v in zip(y, vals):
        ax.text(max(v, 1.0) * 1.25 + 0.6, yy, count_label(v), va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(0.6, max(shown) * 40)
    ax.set_yticks(y, FUNNEL_SHORT)
    ax.invert_yaxis()
    ax.xaxis.grid(True)
    ax.set_xlabel("candidates left (log scale)")
    heading(ax, f"From {count_label(vals[0])} candidates to {vals[-1]:.0f} mates",
            "Each bar is what the step above it let through.")
    return save(fig, os.path.join(results, "fig2_funnel.png")) if own else None


# ------------------------------------------------------------------ figure 3
def fig_relations(data, ax=None):
    path = os.path.join(data, "step3_invariants.npz")
    own = ax is None
    fig, ax = (plt.subplots(figsize=(7.6, 4.0)) if own else (ax.figure, ax))
    if not os.path.exists(path):
        ax.text(0.5, 0.5, "the selection has a single surface:\nno relation to draw", ha="center", va="center", color=MUTED)
        ax.set_axis_off()
        return save(fig, os.path.join(os.path.dirname(data), "results", "fig3_relations.png")) if own else None
    z = np.load(path, allow_pickle=True)
    dist, t_dist, (lo, hi) = z["dist"], float(z["template_dist"]), z["window"]
    kinds = " and ".join(str(k) for k in z["kinds"])
    if np.isnan(t_dist) or np.isfinite(dist).sum() == 0:         # the pair shares only an angle
        ang, t_ang = z["angle"], float(z["template_angle"])
        sns.histplot(x=ang, bins=90, color=GREY, edgecolor="none", ax=ax)
        ax.axvline(t_ang, color=BLUE, lw=2)
        ax.text(t_ang, ax.get_ylim()[1] * 0.93, f"  the selection: {t_ang:.1f} deg", color=INK, fontsize=9.5)
        ax.set_xlabel(f"angle between a candidate {kinds} (degrees)")
        inside = int((np.abs(ang - t_ang) <= 1.0).sum())
        heading(ax, f"Step 3: {inside:,} of {len(ang):,} candidate pairs have the right angle",
                "The angle between two surfaces does not change when the part is moved.")
    else:
        d = dist[np.isfinite(dist)]
        span = max(12.0, 3 * (hi - lo))
        near = d[(d > t_dist - span) & (d < t_dist + span)]
        sns.histplot(x=near, bins=120, color=GREY, edgecolor="none", ax=ax)
        ax.axvspan(t_dist + lo, t_dist + hi, color=BLUE, alpha=0.16, lw=0)
        ax.axvline(t_dist, color=BLUE, lw=2)
        top = ax.get_ylim()[1]
        ax.text(t_dist + hi, top * 0.93, f"  the selection: {abs(t_dist):.2f} mm\n  accepted: the shaded band", color=INK,
                fontsize=9.5, va="top")
        inside = int(((d >= t_dist + lo) & (d <= t_dist + hi)).sum())
        ax.set_xlabel(f"distance between a candidate {kinds} pair that is parallel (mm)")
        heading(ax, f"Step 3: only {inside:,} of {len(d):,} parallel pairs are the right distance apart",
                "A distance between two surfaces does not change when the part is moved, so it can be compared anywhere.")
    ax.set_ylabel("candidate pairs")
    ax.yaxis.grid(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    return save(fig, os.path.join(os.path.dirname(data), "results", "fig3_relations.png")) if own else None


# ------------------------------------------------------------------ figure 4
def fig_gaps(results, params, ax=None):
    xl = os.path.join(results, "results.xlsx")
    own = ax is None
    fig, ax = (plt.subplots(figsize=(7.6, 3.9)) if own else (ax.figure, ax))
    m = pd.read_csv(os.path.join(results, "matches.csv"))
    if not os.path.exists(xl) or m.empty:
        ax.text(0.5, 0.5, "no mate to draw", ha="center", va="center", color=MUTED)
        ax.set_axis_off()
        return save(fig, os.path.join(results, "fig4_gaps.png")) if own else None
    g = pd.read_excel(xl, sheet_name="gaps per surface")
    tol, cmax = params["tol"], params["clearance_max"]
    labels = [f"{r.match}. {r.part[:22]}" for r in m.itertuples()]
    ax.axvspan(-tol, tol, color=AQUA, alpha=0.20, lw=0)          # exact zone
    ax.axvspan(tol, cmax, color=BLUE, alpha=0.07, lw=0)          # clearance zone
    ax.axvline(cmax, color=MUTED, lw=1, ls=(0, (4, 3)))
    rng = np.random.default_rng(0)
    for i, r in enumerate(m.itertuples()):
        gi = g[g.match == r.match].gap_mm.values
        ax.scatter(gi, i + rng.uniform(-0.16, 0.16, len(gi)), s=58, color=BLUE, edgecolor=PAPER, linewidth=1.6, zorder=3)
        ax.text(cmax * 1.03, i, f"{r.fit}", va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.9)
    ax.set_xlim(-0.08 * cmax, cmax * 1.22)
    ax.text(0, -0.62, "exact", ha="center", fontsize=9, color=MUTED)
    ax.text((tol + cmax) / 2, -0.62, "clearance (sliding)", ha="center", fontsize=9, color=MUTED)
    ax.text(cmax, -0.62, " limit", ha="left", fontsize=9, color=MUTED)
    ax.set_xlabel("gap between a selected surface and its target (mm); one dot per surface")
    ax.xaxis.grid(True)
    kinds = ", ".join(f"{v} {k}" for k, v in m.fit.value_counts().items())
    heading(ax, f"Step 4 decides the fit from measured gaps: {kinds}",
            "Every surface of a mate must fall in the shaded range.  A negative gap is interference and is rejected.")
    return save(fig, os.path.join(results, "fig4_gaps.png")) if own else None


# ------------------------------------------------------------------ figure 5
def fig_seating(data, results, params):
    path = os.path.join(data, "step8_slide_curves.csv")
    if not os.path.exists(path) or os.path.getsize(path) < 10:
        return None
    c = pd.read_csv(path)
    if c.empty:
        return None
    ids = sorted(c.match.unique())[:4]
    fig, axes = plt.subplots(1, len(ids), figsize=(3.9 * len(ids), 3.7), sharey=True, squeeze=False)
    for ax, mid in zip(axes[0], ids):
        d = c[c.match == mid]
        blocked = d.penetrating_points.values > params["collision_allow"]
        x = d.slide_mm.values
        edges = np.flatnonzero(np.diff(np.concatenate([[0], blocked.astype(int), [0]])))   # runs of blocked positions
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(x[a], x[min(b, len(x) - 1)], color=ORANGE, alpha=0.16, lw=0)
        ax.plot(x, d.contact, color=BLUE, lw=2)
        ax.axvline(0, color=INK, lw=1, ls=(0, (2, 2)))
        ax.scatter([0], [np.interp(0, x, d.contact)], s=64, color=BLUE, edgecolor=PAPER, linewidth=2, zorder=4)
        ax.set_title(f"{mid}. {d.part.iloc[0][:24]}", fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("slide along the free direction (mm)")
        ax.yaxis.grid(True)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0][0].set_ylabel("share of the selected area in contact")
    axes[0][-1].text(0.97, 0.93, "shaded: the solids collide", transform=axes[0][-1].transAxes, fontsize=9, color=MUTED, ha="right")
    axes[0][0].annotate("reported\nposition", xy=(0, np.interp(0, c[c.match == ids[0]].slide_mm, c[c.match == ids[0]].contact)),
                        xytext=(18, -34), textcoords="offset points", fontsize=9, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    fig.suptitle("Steps 5 and 6: the part is pushed in until it stops", x=0.012, ha="left", fontsize=13,
                 fontweight="bold", color=INK, y=1.07)
    fig.text(0.012, 0.985, "Contact as the part slides along the freedom the mate leaves.  The reported position is the one "
             "with the most contact that does not collide.", fontsize=9.5, color=MUTED, ha="left")
    return save(fig, os.path.join(results, "fig5_seating.png"))


# ------------------------------------------------------------------ figure 6
def fig_time(results):
    path = os.path.join(results, "timings.csv")
    if not os.path.exists(path):
        return None
    t = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(len(t))
    ax.barh(y, t.wall_seconds, height=0.6, color=GREY, label="including enforced rest")
    ax.barh(y, t.work_seconds, height=0.6, color=BLUE, label="work")
    for yy, w, a in zip(y, t.work_seconds, t.wall_seconds):
        ax.text(a, yy, f"  {w:.0f} s", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, ["step " + s for s in t.step])
    ax.invert_yaxis()
    ax.set_xlim(0, t.wall_seconds.max() * 1.15)
    ax.xaxis.grid(True)
    ax.set_xlabel("seconds")
    ax.legend(loc="lower right", fontsize=9)
    slow = t.loc[t.work_seconds.idxmax()]
    heading(ax, f"Where the time goes: {t.work_seconds.sum():.0f} s of work, most of it in step {slow.step.split()[0]}",
            "Grey is the rest the guard enforces so the laptop stays cool.")
    return save(fig, os.path.join(results, "fig6_time.png"))


def overview(data, results, params):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.4))
    fig_reduction(data, axes[0][0])
    fig_funnel(results, axes[0][1])
    fig_relations(data, axes[1][0])
    fig_gaps(results, params, axes[1][1])
    fig.suptitle("Complementary Carrier Matching: how the mates were found", x=0.012, ha="left", fontsize=17,
                 fontweight="bold", color=INK, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=3.2, w_pad=3.0)
    return save(fig, os.path.join(results, "overview.png"))


def run(ctx):
    data, results = ctx["data"], ctx["results"]
    params = ctx.get("params")
    if params is None:                                           # --plots-only: read them from the last run
        import json
        params = json.load(open(os.path.join(results, "matches.json")))["params"]
    style()
    made = [fig_reduction(data), fig_funnel(results), fig_relations(data), fig_gaps(results, params),
            fig_seating(data, results, params), fig_time(results), overview(data, results, params)]
    print("  wrote " + ", ".join(os.path.basename(p) for p in made if p))
