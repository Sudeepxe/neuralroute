"""Render the README figures from committed result files.

Run from the repository root. Matplotlib is not a project dependency, so
install it first:

    pip install matplotlib
    python docs/assets/readme/build_assets.py

Every plotted value is read from `evidence/` or
`docs/research/supplementary_checks.json`; no result is typed in here.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def evidence(path: str) -> dict:
    return load(f"evidence/{path}_latest.json")["metrics"]


BENCH = {r["policy_name"]: r for r in evidence("benchmarks/benchmark")["comparison_table"]}
EXTRA = load("docs/research/supplementary_checks.json")
STRONG = EXTRA["reference_policies_by_seed"]["42"]["policies"]["always_strong"]
MODELS = {"local-cheap": "cheap", "local-balanced": "balanced", "local-strong": "strong"}

THEMES = {
    "light": {
        "bg": "#ffffff",
        "ink": "#191919",
        "muted": "#666666",
        "grid": "#e4e4e4",
        "rest": "#a3abb4",
        "violet": "#7c4ddb",
        "orange": "#f47230",
        "tiers": {"local-balanced": "#d5c6f5", "local-strong": "#7c4ddb"},
        "on": {"local-balanced": "#191919", "local-strong": "#ffffff"},
    },
    "dark": {
        "bg": "#0d1117",
        "ink": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#2b3038",
        "rest": "#68717c",
        "violet": "#9a6cf0",
        "orange": "#e76624",
        "tiers": {"local-balanced": "#3a2c5e", "local-strong": "#9a6cf0"},
        "on": {"local-balanced": "#efefef", "local-strong": "#0d1117"},
    },
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
    }
)


def style(ax, t: dict, grid: str | None, title: str) -> None:
    ax.set_facecolor(t["bg"])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=t["muted"], length=0)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid, color=t["grid"], linewidth=1)
    ax.set_title(title, color=t["ink"], fontsize=12, weight="semibold", loc="left", pad=14)


def save(fig, name: str, background: str, dpi: int = 160) -> None:
    fig.savefig(OUT / name, dpi=dpi, facecolor=background)
    plt.close(fig)
    print(f"Wrote {(OUT / name).relative_to(ROOT)}")


def hero() -> None:
    bg, panel, line = "#130f24", "#1c1633", "#382d5c"
    ink, muted, violet, rest = "#ffffff", "#b3aacb", "#a884ff", "#574b7d"
    nr, static = BENCH["neuralroute"], BENCH["static_rule"]

    fig = plt.figure(figsize=(16, 8), facecolor=bg)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1600)
    ax.set_ylim(800, 0)
    ax.axis("off")

    def text(x, y, s, color=ink, size=16, **kw):
        ax.text(x, y, s, color=color, fontsize=size, va=kw.pop("va", "center"), **kw)

    text(
        80, 172, "Three requests.\nThree different routes.", size=36, weight="bold", linespacing=1.2
    )
    text(
        80,
        322,
        "NeuralRoute predicts how well each model would\ndo, weighs that against cost, "
        "latency and failure\nrisk, and sends the request to the best trade-off.",
        muted,
        17,
        linespacing=1.45,
    )
    stats = [
        (f"{nr['mean_quality']:.3f}", f"mean quality (fixed rules: {static['mean_quality']:.3f})"),
        (f"{1 - nr['mean_regret'] / static['mean_regret']:.0%}", "less regret than fixed rules"),
        (
            f"{1 - nr['mean_cost_usd'] / STRONG['mean_cost_usd']:.0%}",
            "cheaper than always using the strongest\n"
            f"model, which scores {STRONG['mean_quality']:.3f}",
        ),
    ]
    for i, (value, label) in enumerate(stats):
        y = 484 + i * 88
        ax.plot([80, 80], [y - 28, y + 28], color=violet, linewidth=4, solid_capstyle="round")
        text(104, y, value, size=26, weight="bold")
        text(240, y, label, muted, 16, linespacing=1.35)

    box = "round,pad=0,rounding_size="
    ax.add_patch(
        FancyBboxPatch(
            (790, 70), 740, 660, boxstyle=f"{box}22", facecolor=panel, edgecolor=line, linewidth=1.5
        )
    )
    text(832, 120, "Predicted utility of each model", size=18, weight="bold")
    text(1490, 120, "higher is better", muted, 14, ha="right")
    x0, width = 1160, 270 / 0.7
    for i, e in enumerate(EXTRA["decisions"]["examples"]):
        top = 176 + i * 172
        if i:
            ax.plot([832, 1490], [top - 22, top - 22], color=line, linewidth=1.2)
        title = {"code": "Hard code", "qa": "Easy question", "summarization": "Long summary"}[
            e["task"]
        ]
        text(832, top + 38, title, size=18, weight="bold")
        text(
            832,
            top + 74,
            f"difficulty {e['difficulty']}\n{e['length_tokens']:,} input tokens",
            muted,
            13.5,
            va="top",
            linespacing=1.5,
        )
        for j, (model, label) in enumerate(MODELS.items()):
            y, u, chosen = top + 26 + j * 44, e["utility"][model], model == e["selected"]
            text(
                x0 - 22,
                y,
                label,
                ink if chosen else muted,
                15,
                ha="right",
                weight="semibold" if chosen else "normal",
            )
            ax.add_patch(Rectangle((x0, y - 12), u * width, 24, color=violet if chosen else rest))
            end = x0 + max(u, 0) * width + 12
            text(
                end,
                y,
                f"{u:.2f}".replace("-", "\u2212"),
                ink if chosen else muted,
                14,
                weight="semibold" if chosen else "normal",
            )
        ax.plot([x0, x0], [top + 6, top + 134], color=muted, linewidth=1.2)
    text(
        832,
        700,
        "Real decisions from the trained router. Models and outcomes are simulated.",
        muted,
        13,
    )
    save(fig, "hero.png", bg, dpi=100)


def benchmark(mode: str) -> None:
    t = THEMES[mode]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.9), facecolor=t["bg"], width_ratios=(1.25, 1)
    )
    names = {
        "cheapest": "Cheapest, fastest",
        "random": "Random",
        "static_rule": "Fixed rules",
        "neuralroute": "NeuralRoute",
        "oracle": "Oracle",
        "always_strong": "Always strongest*",
    }
    rows = {k: (BENCH | {"always_strong": STRONG})[k] for k in names}
    color = {"neuralroute": t["violet"], "static_rule": t["orange"]}
    style(left, t, "both", "Quality against cost")
    offsets = {
        "cheapest": (10, 0, "left"),
        "random": (0, -16, "center"),
        "static_rule": (0, 13, "center"),
        "neuralroute": (0, 13, "center"),
        "oracle": (0, -16, "center"),
        "always_strong": (0, 13, "center"),
    }
    for key, r in rows.items():
        x, y = r["mean_cost_usd"] * 1000, r["mean_quality"]
        c = color.get(key, t["rest"])
        left.scatter([x], [y], s=95, color=c, edgecolor=t["bg"], linewidth=1.5, zorder=3)
        dx, dy, ha = offsets[key]
        left.annotate(
            names[key],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=10,
            color=t["ink"],
        )
    left.set_xlim(-0.6, 16)
    left.set_ylim(0.2, 0.9)
    left.set_xticks([0, 5, 10, 15], ["$0", "$5", "$10", "$15"])
    left.set_xlabel(
        "Mean cost per 1,000 requests (simulated prices)", color=t["muted"], fontsize=10
    )
    left.set_ylabel("Mean quality", color=t["muted"], fontsize=10)

    style(right, t, None, "Mean regret, lower is better")
    order = sorted((k for k in rows if k != "oracle"), key=lambda k: rows[k]["mean_regret"])
    for i, key in enumerate(order):
        v = rows[key]["mean_regret"]
        right.barh(i, v, height=0.5, color=color.get(key, t["rest"]))
        right.text(v + 0.006, i, f"{v:.3f}", va="center", color=t["ink"], fontsize=10)
    right.set_yticks(range(len(order)), [names[k] for k in order], color=t["ink"], fontsize=10)
    right.invert_yaxis()
    right.set_xticks([])
    right.set_xlim(0, 0.4)
    fig.text(
        0.985,
        0.025,
        "*Added check, not part of the committed benchmark",
        ha="right",
        color=t["muted"],
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    save(fig, f"benchmark-{mode}.png", t["bg"])


def decision_map(mode: str) -> None:
    t = THEMES[mode]
    data = EXTRA["decisions"]
    grid, table = data["difficulty_grid"], data["map"]
    order = sorted(table, key=lambda k: sum(m == "local-strong" for m, _ in table[k]))
    fig, ax = plt.subplots(figsize=(11, 4.5), facecolor=t["bg"])
    style(ax, t, None, "Model chosen, by task and difficulty")
    for y, task in enumerate(order):
        for x, (model, fallback) in enumerate(table[task]):
            ax.add_patch(Rectangle((x - 0.47, y - 0.44), 0.94, 0.88, color=t["tiers"][model]))
            if fallback:
                ax.scatter([x], [y], s=26, color=t["on"][model], zorder=3)
    ax.set_xlim(-0.6, len(grid) - 0.4)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_yticks(range(len(order)), [k.replace("_", " ") for k in order], color=t["ink"])
    ax.set_xticks(range(0, len(grid), 4), [f"{grid[i]:.1f}" for i in range(0, len(grid), 4)])
    ax.set_xlabel("Difficulty", color=t["muted"], fontsize=10)
    handles = [
        plt.Line2D([], [], marker="s", linestyle="", markersize=10, color=t["tiers"][m], label=m)
        for m in t["tiers"]
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=5,
            color=t["muted"],
            label="low confidence, sent to the strongest model",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.12, 0.0),
        ncol=3,
        frameon=False,
        labelcolor=t["muted"],
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, f"decision-map-{mode}.png", t["bg"])


def failure_response(mode: str) -> None:
    t = THEMES[mode]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.7), facecolor=t["bg"], width_ratios=(1, 1.9)
    )
    series = (("neuralroute", "NeuralRoute", "violet"), ("static_rule", "Fixed rules", "orange"))
    style(left, t, "y", "Mean quality while a model degrades")
    degradation = evidence("drift/degradation")["results"]
    for key, _, c in series:
        ys = [degradation[key][h]["mean_quality"] for h in ("first_half", "second_half")]
        left.plot([0, 1], ys, color=t[c], linewidth=2, marker="o", markersize=8)
        for x, y in enumerate(ys):
            left.annotate(
                f"{y:.2f}",
                (x, y),
                xytext=(0, 13),
                textcoords="offset points",
                ha="center",
                color=t["ink"],
                fontsize=10,
            )
    left.set_xlim(-0.3, 1.3)
    left.set_ylim(0, 0.95)
    left.set_xticks([0, 1], ["First half", "Second half"])
    left.set_yticks([0, 0.2, 0.4, 0.6, 0.8])

    style(right, t, "y", "Traffic sent to a model that goes down and recovers")
    recovery = EXTRA["recovery"]
    start, end = recovery["outage_requests"]
    right.axvspan(start, end, color=t["grid"], linewidth=0)
    right.text(end + 40, 0.72, "Outage", color=t["muted"], fontsize=10, ha="left", va="center")
    for key, label, c in series:
        ys = recovery["target_model_share"][key]
        xs = [(i + 0.5) * recovery["bin_size"] for i in range(len(ys))]
        right.plot(xs, ys, color=t[c], linewidth=2, marker="o", markersize=5, label=label)
    right.set_ylim(0, 0.8)
    right.set_yticks([0, 0.2, 0.4, 0.6], ["0%", "20%", "40%", "60%"])
    right.set_xlim(0, 3900)
    right.set_xticks([0, 1000, 2000, 3000], ["0", "1,000", "2,000", "3,000"])
    right.set_xlabel("Requests processed", color=t["muted"], fontsize=10)
    handles, labels = right.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.03, 0.0),
        ncol=2,
        frameon=False,
        labelcolor=t["muted"],
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=3)
    save(fig, f"failure-response-{mode}.png", t["bg"])


def limits(mode: str) -> None:
    t = THEMES[mode]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=t["bg"])
    shift = evidence("drift/distribution_shift")["results"]
    style(left, t, "y", "Mean regret as requests drift from training")
    for key, label, c in (
        ("neuralroute", "NeuralRoute", "violet"),
        ("static_rule", "Fixed rules", "orange"),
    ):
        ys = [shift[s][key]["mean_regret"] for s in shift]
        left.plot(range(4), ys, color=t[c], linewidth=2, marker="o", markersize=8)
        above = key == "static_rule"
        left.annotate(
            label,
            (0, ys[0]),
            xytext=(4, 14 if above else -16),
            color=t["ink"],
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10,
        )
    left.set_xticks(range(4), ["None", "Mild", "Moderate", "Severe"])
    left.set_xlabel("Shift", color=t["muted"], fontsize=10)
    left.set_ylim(0, 0.115)
    left.set_yticks([0, 0.05, 0.1], ["0", "0.05", "0.10"])
    left.set_xlim(-0.2, 3.2)

    size = evidence("benchmarks/dataset_size")["results"]
    style(right, t, "y", "NeuralRoute quality by training requests")
    ys = [r["mean_quality"] for r in size.values()]
    right.plot(range(len(ys)), ys, color=t["violet"], linewidth=2, marker="o", markersize=8)
    for i in (0, len(ys) - 1):
        right.annotate(
            f"{ys[i]:.3f}",
            (i, ys[i]),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
            color=t["ink"],
            fontsize=10,
        )
    right.set_xticks(range(len(ys)), [f"{r['train_requests']:,}" for r in size.values()])
    right.set_xlabel("Training requests", color=t["muted"], fontsize=10)
    right.set_ylim(0, 1)
    right.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
    right.set_xlim(-0.35, len(ys) - 0.65)
    fig.tight_layout(w_pad=3)
    save(fig, f"limits-{mode}.png", t["bg"])


if __name__ == "__main__":
    hero()
    for theme in THEMES:
        benchmark(theme)
        decision_map(theme)
        failure_response(theme)
        limits(theme)
