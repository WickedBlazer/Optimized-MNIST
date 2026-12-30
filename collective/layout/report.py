"""Report locked predictions, actual program costs, all orderings and sensitivity."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from collective.figures import INK, MID, PALE, TEAL, WARM

HERE = Path(__file__).parent
METHODS = {
    "minimum_width": "Minimum width",
    "expected_squared_gap": "Distortion D",
    "scalar_noise": "Scalar noise",
    "image_noise": "Per-image noise",
    "quadratic": "Relative curvature loss",
    "margin": "Joint margins",
    "margin_minus_distortion": "Joint minus D",
}


def csv_rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def rng(x, scale=1):
    return f"[{x[0] * scale:.3f}, {x[1] * scale:.3f}]"


def rho(r):
    if r is None:
        return "tied"
    return f"{r['point']:.3f} {rng(r['paired_interval'])}"


def sections(split, data, rows, pred):
    p = []
    a = p.append
    name = "Validation" if split == "validation" else "Additional QMNIST"
    group = "rows" if split == "validation" else "writers"
    a(f"## {name} · {data['n']:,} images, {data['groups']:,} {group}\n")
    m = data["stats"]
    a(
        f"The common unrestricted teacher has {100 * data['teacher_error']:.3f}% error. "
        "Below are Spearman correlations with the mean error of each layout. "
        "The last line subtracts correlations in each paired draw.\n"
    )
    a("| Forecast | All 19 | 7 triangles | 12 repeats | Reversals |")
    a("|---|---:|---:|---:|---:|")
    for k, title in METHODS.items():
        cols = [rho(m[s][k]) for s in ["all", "phases", "repetitions"]]
        a(f"| {title} | {' | '.join(cols)} | {m['inversions'].get(k, '–')} |")
    assert len(rows) == 171
    cross = [r for r in rows if r["minimum_width"] != "forecast_tie"]
    assert len(cross) == 84
    success = sum(
        (r["minimum_width"] == "agrees") + 0.5 * (r["minimum_width"] == "observed_tie")
        for r in cross
    )
    contested = [r for r in rows if int(r["predictors_disagree"])]
    win = sum(r["margin"] == "agrees" for r in contested)
    loss = sum(r["margin"] == "inversion" for r in contested)
    leave = m["margin_minus_distortion_excluding"]
    a(
        f"\nWidth orders {success:g}/84 cross-family pairs correctly (½ credit for a tie). "
        "It ties the other 87, so even perfect separation with distinct observed errors gives ρ = 0.837. "
        f"Of the {len(contested)} pairs where joint margins and D make opposite predictions, "
        f"joint margins win {win}, lose {loss} and tie {len(contested) - win - loss}. "
        f"The all-design rank advantage of joint margins ranges from {min(leave.values()):+.3f} "
        f"(omit `{min(leave, key=leave.get)}`) to {max(leave.values()):+.3f} (omit `{max(leave, key=leave.get)}`) when dropping one design.\n"
    )
    a(
        f"[All 171 comparisons]({split}_pairs.csv) give signed error differences A minus B, paired intervals and each inversion. "
        f"[Raw results]({split}.json) include all seed counts, bootstrap first-place frequencies, teacher discrepancies and scale checks.\n"
    )
    a("### Where did the two predictions disagree?\n")
    a(
        "The following breakdown is a secondary diagnostic. It counts exact pairwise orderings. Spearman instead penalizes large differences in rank more heavily.\n"
    )
    a("| Pairs | D correct | Margins correct | Disagreements | Margins win | D wins |")
    a("|---|---:|---:|---:|---:|---:|")
    for family, subset in [
        ("Across families", cross),
        ("Inside a family", [r for r in rows if r["minimum_width"] == "forecast_tie"]),
    ]:
        opposed = [r for r in subset if int(r["predictors_disagree"])]
        totals = [
            sum(r[method] == "agrees" for r in subset)
            for method in ("expected_squared_gap", "margin")
        ]
        wins = [
            sum(r[method] == "agrees" for r in opposed)
            for method in ("margin", "expected_squared_gap")
        ]
        a(
            f"| {family} | {totals[0]}/{len(subset)} | {totals[1]}/{len(subset)} | {len(opposed)} | {wins[0]} | {wins[1]} |"
        )
    z = np.array([r["key_error"] for r in data["layouts"].values()])
    a("\n### Did the predicted error rates match?\n")
    a(
        f"The observed error averaged {100 * z.mean():.3f}%. The same set of forecasts is applied on both splits. The margin calculation uses the validation labels. The error rates on the two samples differ.\n"
    )
    a("| Predictor | Mean forecast | Mean absolute error, points | Overestimates |")
    a("|---|---:|---:|---:|")
    for field in ("scalar_noise", "image_noise", "margin"):
        values = np.array([r[field] for r in pred.values()])
        a(
            f"| {METHODS[field]} | {100 * values.mean():.3f}% | {100 * np.abs(values - z).mean():.3f} | {sum(values > z)}/19 |"
        )
    a("\n### What did the third direction buy?\n")
    a(
        "Mean **repeat minus triangle error**, in percentage points. Positive favors the triangle. Only the last two comparisons hold angle fixed.\n"
    )
    a(f"| Designs | Difference | Crossed | Seeds only | {group.title()} only |")
    a("|---|---:|---:|---:|---:|")
    for k, label in [
        ("all", "12 vs 7"),
        ("0", "6 vs 1 at 0°"),
        ("30", "6 vs 1 at 30°"),
    ]:
        d = m["effects"][k]
        a(
            f"| {label} | {100 * d['repeat_minus_equilateral']:+.3f} | {rng(d['paired_interval'], 100)} | {rng(d['seed']['ci'], 100)} | {rng(d['data']['ci'], 100)} |"
        )
    a("\n### Where does the forecast depart from search?\n")
    a(
        "Each row below ranks the 19 layouts by a quantity available **after** fitting. Columns give its rank correlations with three different orderings.\n"
    )
    a("| Quantity | Forecast D | Joint forecast | Final error |")
    a("|---|---:|---:|---:|")
    for k, title in [
        ("initial_key_error", "Initial error"),
        ("smooth_key_error", "After smooth refinement"),
        ("train_error", "Final training error"),
        ("observed_squared_gap", "Realized D"),
    ]:
        d = m[k]
        a(
            f"| {title} | {d['vs_distortion']:.3f} | {d['vs_margin']:.3f} | {d['vs_observed']:.3f} |"
        )
    a("\n### Do errors land on the wrong rivals?\n")
    a(
        "Take the ten fitted-minus-teacher residuals for each image and shuffle their digit assignments. "
        "The first reference moves all ten, the second fixes the residual on the true digit. "
        "Errors are percentages averaged over layouts, seeds and images. "
        "The last column counts layouts where actual error is below the rivals-only reference.\n"
    )
    a(
        "| Scaling | Actual | All shuffled | Rivals shuffled | Helped by rival assignment |"
    )
    a("|---|---:|---:|---:|---:|")
    for k, title in [
        ("forecast_gain", "Predicted gain"),
        ("least_squares", "Least squares"),
        ("unit_norm", "Unit norm"),
    ]:
        arr = np.array(
            [
                [
                    r["alignment"][k][field]
                    for field in [
                        "actual_error",
                        "all_permuted_error",
                        "rivals_permuted_error",
                    ]
                ]
                for r in data["layouts"].values()
            ]
        )
        x, y, z = arr.mean(0) * 100
        a(
            f"| {title} | {x:.3f} | {y:.3f} | {z:.3f} | {sum(arr[:, 0] < arr[:, 2])}/19 |"
        )
    a(
        "\nThe [exact permutation count](ALIGNMENT.md) holds residual size fixed within a scaling choice. "
        "The resulting scores generally cannot come from a shared key. Changing the multiplier preserves every actual decision but changes this reference.\n"
    )
    return p


def plot(pred, sizes, q, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.65), sharey=True)
    fig.subplots_adjust(top=0.74, left=0.08, right=0.97, bottom=0.19, wspace=0.15)
    fig.text(
        0.035, 0.925, "What does one more direction buy?", weight="bold", fontsize=21
    )
    fig.text(
        0.036,
        0.846,
        "57 letter slots to fit  /  10 paired fits per layout  /  50,000 additional QMNIST digits",
        color=MID,
        fontsize=12,
    )
    for j, ax in enumerate(axes):
        for i, (name, r) in enumerate(q.items()):
            x = pred[name]["margin"] * 100 if j == 0 else int(sizes[name]["compact"])
            y = r["key_error"] * 100
            color = TEAL if i < 7 else WARM
            marker = "s" if i < 7 else "o"
            if j == 0:
                ax.vlines(
                    x,
                    *(np.array(r["interval"]) * 100),
                    color=color,
                    lw=1.05,
                    alpha=0.53,
                )
            ax.scatter(
                x,
                y,
                marker=marker,
                color=color,
                edgecolor="white",
                s=63,
                lw=0.85,
                zorder=3,
                label=(
                    "Three directions"
                    if i == 0
                    else "Repeated axis"
                    if i == 7
                    else None
                ),
            )
        ax.set_axisbelow(True)
        ax.grid(color=PALE, axis="y")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_xlabel(
            [
                "Predicted error from joint margins (%)",
                "Complete program length (bytes)",
            ][j],
            labelpad=8,
        )
        ax.set_title(
            ["Before key search", "After removing unnecessary code"][j],
            loc="left",
            weight="bold",
            color=INK,
            pad=13,
            fontsize=13,
        )
    axes[0].set_ylabel("Observed error (%)", labelpad=9)
    axes[1].set_xticks([154, 175, 187, 214, 227, 246])
    axes[1].set_xlim(146, 255)
    axes[1].legend(
        loc="lower left",
        bbox_to_anchor=(-0.05, -0.42),
        frameon=False,
        ncol=2,
        fontsize=10.5,
        handletextpad=0.25,
    )
    fig.text(
        0.036,
        0.02,
        "Bars span the middle 95% of paired seed and writer resamples.",
        color=MID,
        fontsize=10.4,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            out / ("cost." + ext), dpi=200, bbox_inches="tight", pad_inches=0.12
        )
    plt.close(fig)


def render(root=HERE):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    pred = read("predictions")["layouts"]
    val = read("validation")
    q = read("qmnist")
    sizes = {r["layout"]: r for r in csv_rows(root / "sizes.csv")}
    assert list(pred) == list(val["layouts"]) == list(q["layouts"]) == list(sizes)
    assert len(pred) == 19 and {i["common"] for i in sizes.values()} == {"276"}
    p = [
        "# Forecast versus outcome at 276 bytes\n",
        (
            "Every cell in the last two columns averages **ten complete 57-letter refits**. All 19 layouts admit the same unrestricted readout. "
            "Only the orientation or repetition of three measurement axes changes, at the same eight frequencies. "
            "The [forecasts](predictions.json) were [frozen before fitting](https://github.com/WickedBlazer/Optimized-MNIST/commit/926504d7339e7511bab603d8df76fb17b6708e59). "
            "Validation uses the same 10,000 labels available to the margin forecast. Additional QMNIST is the separate comparison.\n"
        ),
        "![Forecast error and program costs](cost.png)\n",
        (
            "The suffix lists the chosen directions after the indicated rotation. For instance, 010 reads axis 0 twice. D is expected squared centered logit error. "
            "Smaller D and larger width predict lower error. The error columns are percentages with paired resampling ranges on observed results. "
            "Bytes show **direct / compact** alternatives to the uniform 276-byte implementation. Every key itself costs 57 bytes. "
            "[Executable strings](programs.json) include the imports and feature extractor.\n"
        ),
        "| Angle · axes | Bytes | Width | D | Scalar % | Joint % | Validation % | Extra % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, f in pred.items():
        b = sizes[name]

        def value(z, name=name):
            r = z["layouts"][name]
            return f"{100 * r['key_error']:.3f} {rng(r['interval'], 100)}"

        p.append(
            f"| {f['degrees']}° · `{f['selection']}` | {b['direct']} / {b['compact']} | {f['minimum_width']:.3f} | {f['expected_squared_gap']:.2f} | {100 * f['scalar_noise']:.3f} | {100 * f['margin']:.3f} | {value(val)} | {value(q)} |"
        )
    p.extend(
        [
            "",
            (
                "The brackets use 3,000 crossed bootstrap draws of seeds and writers (rows on validation). "
                "These are descriptive 2.5–97.5 percentiles for paired resampling, conditional on fixed training data and forecasts. "
                "The single-source ranges below use t intervals. No adjustment for 171 correlated comparisons. "
                "Rank sensitivity under resampling can be large near ties. "
                "Three pairs in the [locked ranking](NOTES.md) change order across numerical scrambles. "
                "See [model](MODEL.md), [design review](REVIEW.md), [fit procedure](../layout_fit/README.md) and [overlap proof](OVERLAP.md).\n"
            ),
        ]
    )
    for split, data in [("qmnist", q), ("validation", val)]:
        p.extend(sections(split, data, csv_rows(root / (split + "_pairs.csv")), pred))
    (root / "RESULTS.md").write_text("\n".join(p))
    plot(pred, sizes, q["layouts"], root)


if __name__ == "__main__":
    render()
