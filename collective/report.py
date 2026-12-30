"""Turn the two audit splits into readable comparisons without selecting a fit."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from collective.figures import INK, MID, PALE, TEAL, WARM
from collective.layout.report import render
from collective.uncertainty import interval

HERE = Path(__file__).parent
KEYS = ("solstice", "cranmer")
MODES = ("intact", "independent", "direction", "size")
NAMES = {
    "full": "Full",
    "frequency": "Independent",
    "motion": "Motion",
    "wrong": "Wrong digit",
    "powers": "Direct power fit",
    "shuffled": "Shuffled table fit",
    "full_real": "Unrestricted, full",
    "frequency_real": "Unrestricted, independent",
}


def load(root, split):
    return {
        f.stem[len(split) + 1 :]: json.loads(f.read_text())
        for f in (root / "results").glob(split + "_*.json")
    }


def effect(r, scale=100):
    a, b = r["ci"]
    return f"{scale * r['mean']:+.2f} [{scale * a:+.2f}, {scale * b:+.2f}]"


def corr(x):
    return "–" if x is None else f"{x:.3f}"


def rival(s):
    return "–" if s is None else f"{s[0]} vs {s[1]}"


def contrast_rows(c, prog):
    rows = [
        f"### {prog.title()} · {c['n']:,} images\n",
        "| Slots | Letters | Highest AUC | Largest slope | Most common switch | All changes | Slope / runner / first |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for t in c[prog]:
        d = t["interventions"]["remove"]
        m = d["common_move"]
        h = "–" if m is None else f"{m[0]} → {m[1]} ({d['common_count']:,})"
        dest = " / ".join(
            f"{d[k + '_gets_destination']:,}"
            for k in ("only_motion", "runner", "first")
        )
        letters = t["letters"].replace("|", "&#124;")
        rows.append(
            f"| {t['positions'][0]}–{t['positions'][1]} | `{letters}` {t['component']} | "
            f"{rival(t['best_pair'])} · {t['best_auc']:.5f} | {rival(t['steepest_pair'])} · {t['steepest_slope']:.4f} | "
            f"{h} | {d['changed']:,} | {dest} |"
        )
    return rows + [""]


def synth_rows(r):
    p = [
        "| 54 slots | Real digits | Independent blocks | Shuffle directions | Shuffle sizes |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, t in NAMES.items():
        v = [100 * r[m]["mean"][k] for m in MODES]
        p.append(f"| {t} | " + " | ".join(f"{n:.2f}%" for n in v) + " |")
    p.extend(
        [
            "",
            "| Accuracy difference (points) | By seed | By image cluster |",
            "|---|---:|---:|",
        ]
    )
    for mode in MODES:
        m = r[mode]
        extra = (
            effect(m["intact_model_advantage_by_image_group"])
            if mode == "intact"
            else "–"
        )
        p.append(
            f"| Full − independent, {mode} | {effect(m['intact_model_advantage_by_seed'])} | {extra} |"
        )
    for name in ("motion_minus_wrong", "motion_minus_frequency", "full_minus_motion"):
        m = r["intact"][name]
        p.append(
            f"| {name.replace('_minus_', ' − ').replace('frequency', 'independent')}, intact | {effect(m['seeds'])} | {effect(m['data'])} |"
        )
    return p + [""]


def cut_rows(r):
    a, b = (r[k] for k in KEYS)
    p = [
        "| Forecast | Solstice, 255 cuts | Cranmer, 511 cuts | Solstice, all donors | Cranmer, all donors |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in a["checks"]:
        vals = [z[q][k]["rank"] for q in ("checks", "exact_checks") for z in (a, b)]
        p.append(f"| {k} | " + " | ".join(map(corr, vals)) + " |")
    p.extend(
        [
            "",
            "| Gaussian forecast | All four permutations separately | Within each smaller-side size from 1 up | Mean absolute error, all donors |",
            "|---|---:|---:|---:|",
        ]
    )
    for k in KEYS:
        z = r[k]
        reps = ", ".join(map(corr, z["replicate_rank_corr"]))
        sizes = ", ".join(map(corr, z["checks"]["normal"]["within_size"].values()))
        p.append(
            f"| {k.title()} | {reps} | {sizes} | {z['exact_checks']['normal']['mae']:.4f} |"
        )
    p.extend(
        [
            "",
            "| Accuracy under complete independent mixing | Canonical | Unit norm | Raw | DC norm |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k in KEYS:
        r0 = r["scaling"][k]
        vals = [r0["unit"]["intact"][1]] + [
            r0[t]["independent"][1] for t in ("unit", "raw", "dc")
        ]
        p.append(
            f"| {k.title()} | " + " | ".join(f"{v * 100:.2f}%" for v in vals) + " |"
        )
    return p + [""]


def repair_rows(r):
    p = [
        "| String | Moment model | Six adjacent | Six scattered | Half of 54 |",
        "|---|---|---:|---:|---:|",
    ]
    for k in KEYS:
        for m, j in r[k]["mean"].items():
            p.append(
                f"| {k.title()} | {m} | "
                + " | ".join(
                    f"{j[s]['total_hits']}/{j[s]['total_hidden']} · {j[s]['accuracy'] * 100:.2f}%"
                    for s in ("frequency", "dispersed", "half")
                )
                + " |"
            )
    return p + [""]


def edits_rows(r):
    p = [
        "| Transformation | Scale | Solstice | Cranmer | Full | Independent | Motion | Wrong digit |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, entry in r.items():
        for mode, row in entry.items():
            ratios = [row[k]["ratio"] for k in KEYS] + [
                float(np.mean(row["ratios"][k]))
                for k in ["full", "frequency", "motion", "wrong"]
            ]
            p.append(
                f"| {label} | {mode} | " + " | ".join(f"{v:.3f}" for v in ratios) + " |"
            )
    p.extend(
        [
            "",
            "| Unit-normalized endpoints | Solstice gain, points | Cranmer gain, points | Full − independent R | Motion − wrong R |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, entry in r.items():
        row = entry["separate"]
        pairs = [effect(row[k]["paired_accuracy"]) for k in KEYS]
        for x, y in [("full", "frequency"), ("motion", "wrong")]:
            pairs.append(
                effect(interval(np.subtract(row["ratios"][x], row["ratios"][y])), 1)
            )
        p.append(f"| {label} | " + " | ".join(pairs) + " |")
    return p + [""]


def results(root=HERE, splits=("qmnist", "validation")):
    p = [
        "# What the rest of the string predicts\n",
        (
            "The [protocol](PROTOCOL.md) separates exploration and predictions. [The mathematics](MOMENTS.md) defines the estimators. "
            "These tables include every fitted key. See also the [stroke experiment](strokes/RESULTS.md) and [layout comparison](layout/RESULTS.md).\n"
        ),
        (
            "The first sample uses QMNIST rows 10,000–59,999 and writer clusters. The second uses MNIST training rows 50,000–59,999 and individual rows. "
            "The latter overlap the original issue’s examples. The published strings may have seen them. Neither sample trained the new 54-character keys. "
            "Brackets show separate paired 95% t intervals over ten fit seeds or over image clusters with the other source fixed. All comparisons share data. "
            "The intervals omit estimation of training statistics and adjustment for multiple comparisons.\n"
        ),
    ]
    for split in splits:
        r = load(root, split)
        name = "Additional QMNIST" if split == "qmnist" else "MNIST training tail"
        p.append(f"## {name}\n")

        def link(k, split=split):
            return f"[{k}](results/{split}_{k}.json)"

        p.append("### Train using the statistics, then change the data\n")
        p.append(
            "The first four fits use a Gaussian hinge objective with identical means and within-frequency covariances. "
            "The only difference in their input statistics is how the frequency groups vary together. The next two fits optimize directly on images. "
            "The last two use real-valued weights with the same moment loss. They are references without a 54-byte readout constraint.\n"
        )
        p.extend(synth_rows(r["synthesis"]))
        p.append(
            "In each of six trials, each frequency block takes a donor from the same digit. In the last two columns only the vector direction or its norm moves. "
            "Reusing the same donor for all blocks must preserve accuracy, checked on every draw. "
            "These artificial states need the labels and may have no image preimage. Donors induce dependence, so no image-cluster interval is assigned to those mixtures. "
            f"See {link('synthesis')} for every fit.\n"
        )
        p.append("### Predicting which combinations are fragile\n")
        p.append(
            "Each entry is a rank correlation with the class-balanced average number of rivals beating the truth across all nontrivial splits of frequencies. "
            "The first two columns use four within-class permutations. The final two average all ordered donor pairs, including self-pairs. "
            "The Gaussian prediction is `normal`. The `graph` approximation keeps just one signed number per pair of frequencies. "
            "The `all` row uses 13 explicit descriptors.\n"
        )
        p.extend(cut_rows(r))
        p.append(
            f"These are descriptive rankings of overlapping interventions. No independence across cuts is assumed. "
            f"All cut outcomes and alternative checks are in {link('solstice')}, {link('cranmer')} and {link('scaling')}.\n"
        )
        p.append("### Replacing missing characters\n")
        p.append(
            "Entries give retrieved letters and mean accuracy of the repaired strings. Each replacement uses only development rows and visible letters. "
            "Adjacent masks cover a single frequency. The frequency model removes correlations between frequencies. "
            f"The pc6 model restores marginal variance after keeping six principal directions per class. See {link('repair')}.\n"
        )
        p.extend(repair_rows(r["repair"]))
        p.append("### Do real handwriting changes cancel across frequencies?\n")
        p.append(
            "R is squared score movement divided by its expectation if each frequency independently chooses the direction of the move. "
            "R below one means cancellation. Separate normalization gives each endpoint unit length, common normalization uses their mean norm. "
            "The second table compares accuracy on the real endpoints with eight random sign mixtures. "
            "Positive gain favors the coordinated edit. R differences use matched fit seeds. "
            f"All scales and ordinary trained fits appear in {link('edits')}.\n"
        )
        p.extend(edits_rows(r["edits"]))
        p.append("### Which digit changes when we remove a signal?\n")
        p.append(
            "For each odd triple write the three readings as −2M, M−T, M+T. Contrast rows remove T. The shared row removes M, adjusting all three slots. "
            "AUC compares true labels in the better orientation. A slope compares two decoded weights. A switch compares two model winners. "
            "The last column counts correct destinations among switches using the largest favorable movement, the original runner-up, or the first rival to cross. "
            "Updating all ten scores exactly matches direct evaluation for all five replacements, including halving, reversing and swapping within or across digits. "
            f"See {link('contrasts')} and the [original 20k replication](replication.json).\n"
        )
        for k in KEYS:
            p.extend(contrast_rows(r["contrasts"], k))
    (root / "RESULTS.md").write_text("\n".join(p))
    plot(root, load(root, splits[0]))


def plot(root, r):
    """Cross-over test and the full cut ranking, with no filtering."""
    lock = json.loads((root / "masked.json").read_text())["solstice"]["cuts"]
    s = r["synthesis"]
    fig, (ax, b) = plt.subplots(
        1, 2, figsize=(11.4, 5.85), gridspec_kw={"width_ratios": [1, 1.10]}
    )
    fig.subplots_adjust(top=0.74, left=0.085, right=0.965, bottom=0.205, wspace=0.35)
    fig.text(
        0.037,
        0.932,
        "Do the frequencies have to come from one digit?",
        weight="bold",
        fontsize=20,
    )
    fig.text(
        0.037,
        0.855,
        "50,000 additional QMNIST digits   /   Same digit label and frequency statistics   /   Different pairings",
        color=MID,
        fontsize=11.7,
    )
    for k, c, label in [
        ("full", TEAL, "Trained on joint variation"),
        ("frequency", WARM, "Trained on independent blocks"),
    ]:
        vals = np.array([s[m]["per_fit"][k] for m in ["intact", "independent"]]) * 100
        ax.plot([0, 1], vals, color=c, lw=0.75, alpha=0.25)
        ax.plot([0, 1], vals.mean(1), "-o", color=c, lw=2.8, label=label, ms=7)
        for j, v in enumerate(vals.mean(1)):
            ax.text(
                j + (-0.048 if not j else 0.048),
                v,
                f"{v:.1f}",
                va="center",
                ha="right" if not j else "left",
                weight="bold",
                color=c,
                fontsize=12,
            )
    ax.set_xlim(-0.37, 1.37)
    ax.set_xticks([0, 1], ["Intact digits", "All blocks\nindependent"])
    ax.set_ylabel("Accuracy (%)", labelpad=8)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=10
    )
    x = np.array(lock["ranks"]["normal"])
    y = np.array(r["solstice"]["all"])[:, 0]
    colors = np.array(lock["ranks"]["size"])
    b.scatter(x, y, c=colors, cmap="viridis", edgecolors=INK, lw=0.3, s=24, alpha=0.80)
    b.set_ylabel("Measured rivals ahead", labelpad=9)
    b.set_xlabel("Predicted rivals ahead", labelpad=9)
    b.text(
        0.035,
        0.96,
        f"Spearman ρ = {r['solstice']['checks']['normal']['rank']:.3f}",
        transform=b.transAxes,
        va="top",
        weight="bold",
    )
    b.text(
        0,
        -0.275,
        "Each point swaps one subset of the nine frequencies.\nDarker dots move fewer groups. All 255 cuts included.",
        fontsize=10,
        transform=b.transAxes,
        color=MID,
        va="top",
    )
    for a, name in [
        (ax, "Fitting 54 letters from moments"),
        (b, "Forecasting damage to Solstice"),
    ]:
        a.set_title(name, loc="left", pad=14, fontsize=13.5, color=INK, weight="bold")
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
        a.grid(color=PALE, axis="y")
        a.spines[["top", "right", "left"]].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(
            root / ("mix." + ext), dpi=200, bbox_inches="tight", pad_inches=0.12
        )
    plt.close(fig)


if __name__ == "__main__":
    results()
    render()
