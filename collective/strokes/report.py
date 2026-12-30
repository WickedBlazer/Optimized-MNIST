"""Write the locked stroke results from saved records. No images or model calls."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = {
    "stay": "No change",
    "edge": "Edge energy",
    "linear": "Original gradient",
    "seam": "Seam alone",
    "scalar": "Scalar",
    "two_only": "Two moments",
    "two_plus_seam": "Two + seam",
    "two_plus_scalar": "Two + scalar",
    "averaged": "Two averaged + scalar",
    "transport": "Transport",
}
MODELS = {
    "cranmer": "Cranmer",
    "refit_powers": "Power refit",
    "refit_shuffled": "Shuffled refit",
    "pooled": "Pooled",
    "pixel": "Pixel ReLU",
}
FAILURES = {
    "missed_switch": "Missed switch",
    "wrong_new_winner": "Wrong replacement",
    "false_alarm": "False alarm",
}


def table(headers, rows):
    def line(fields):
        if len(fields) != len(columns):
            raise ValueError(f"Row width differs from {headers}")
        return (
            "| "
            + " | ".join(f"{v:,}" if isinstance(v, int) else str(v) for v in fields)
            + " |"
        )

    columns = headers.split("|")
    return "\n".join(
        [line(columns), line(["---"] + ["---:"] * (len(columns) - 1)), *map(line, rows)]
    )


def details(name, *contents):
    return "\n\n".join([f"<details><summary>{name}</summary>", *contents, "</details>"])


def pct(hits, count):
    return f"{100 * hits / count:.1f}%" if count else "—"


def num(x):
    return f"{x:.3f}" if x is not None else "—"


def interval(record, scale=100):
    if record is None:
        return "—"

    def show(x):
        return f"{scale * x:.1f}" if scale == 100 else f"{x:.2f}"

    point = show(record["mean"])
    if not record["ci95"]:
        return point
    lo, hi = record["ci95"]
    return f"{point} [{show(lo)}, {show(hi)}]"


def fractions(panel, method):
    if not panel["n"] or method not in panel["methods"]:
        return ["—", "—"]
    q = panel["methods"][method]
    return [
        pct(q["hits"], panel["n"]),
        pct(q["exact_switched_hits"], panel["switches"]),
    ]


def outcomes(label, panel, method):
    q = panel["methods"][method]
    return [
        label,
        *fractions(panel, method),
        q["false_switches"],
        f"{q['gap_delta_mae']:.2f}",
        f"{q['resorted_margin_mae']:.2f}",
        num(q["delta_cosine"]),
        num(q["delta_relative_rms"]),
    ]


def advantages(label, panel, names):
    rows = []
    for k, title in names.items():
        z = panel["paired_gain"][k]
        rows.append(
            [
                label,
                title,
                interval(z["accuracy"]),
                interval(z["on_switches"]),
                interval(z["reduction_in_gap_mae"], 1),
            ]
        )
    return rows


def failures(p):
    q = p["methods"]["transport"]
    actual = q["called_switches"] - q["false_switches"]
    counts = [
        p["switches"] - actual,
        actual - q["exact_switched_hits"],
        q["false_switches"],
    ]
    if min(counts) < 0 or sum(counts) != p["n"] - q["hits"]:
        raise ValueError("The switch counts do not reconcile")
    return counts


def nine_counts(n):
    calls = n["seven_calls"]
    switches = calls["cut"]["total"]
    against = (
        round(switches * n["T_favors_nine_after_switch"]["mean"]) if switches else 0
    )
    return (
        switches,
        against,
        calls["freeze_T"]["also_after_cut"],
        calls["transplant_T"]["also_after_cut"],
    )


def nine_tex(record):
    n = record["nines"]
    switches, against, frozen, alone = nine_counts(n)
    return (
        "We chose the cut from 743 development 9s and selected this example to show a sign reversal. "
        f"Of the {n['correct']:,} QMNIST 9s Solstice recognized correctly, {switches:,} switched to 7 after the cut. "
        f"In {against:,} switches the change in $T$ favored 9. Of all switches, {frozen:,} survived freezing $T$, "
        f"and changing $T$ alone reproduced {alone:,}.\n"
    )


def write_nine_tex(record, path=HERE.parent / "nine-audit.tex"):
    Path(path).write_text(nine_tex(record))


def primary(records):
    overview = []
    rows = {}
    gains = []
    for label, s in records:
        p = s["quarter"]
        overview.append(
            [
                label,
                f"{p['n']:,}",
                f"{p['switches']:,}",
                interval(p["target_winner_accuracy"]),
                interval(p["target_on_switches"]),
            ]
        )
        rows[label] = table(
            "Forecast|All hits|On switches|False alarms|Gap error|Margin error|Cosine|Rel. RMS",
            [outcomes(name, p, k) for k, name in METHODS.items()],
        )
        gains.extend(
            advantages(
                label, p, {"edge": "Edge", "scalar": "Scalar", "linear": "Gradient"}
            )
        )
    return [
        "## Turning a stroke",
        (
            "Rotate each image’s 5 × 5 pixel patch with highest summed gradient energy 90° counterclockwise. "
            "The original gap is the runner-up’s score minus the winner’s score. "
            "A switch counts as a hit only if the forecast identifies the new winner among all ten digits."
        ),
        table("Sample|Images|Switches|Transport hits, %|On switches, %", overview),
        (
            "The **seam** accounts for bonds crossing the square. **Scalar** combines it with ink and edge energy. "
            "**Two** uses two sums describing patch orientation, weighted at the center or with spatially averaged coefficients. "
            "**Transport** moves the full orientation maps relative to the coefficients and includes the scalar terms. "
            "Each method starts from the same ten clean scores."
        ),
        (
            "**QMNIST forecasts.** False alarms are predicted switches that never happened. Gap and margin errors are mean absolute errors "
            "in the change of the original gap and the best-two gap after re-sorting, respectively. "
            "Cosine and relative RMS error compare all ten centered score changes. A dash means undefined."
        ),
        rows["QMNIST"],
        details(
            "MNIST forecasts and paired comparisons on both samples",
            rows["MNIST"],
            "Positive paired differences favor transport. Hit rates use percentage points and gap error reductions use score units.",
            table("Sample|Control|All hits|On switches|Gap error reduction", gains),
        ),
    ]


def cuts(records):
    comparisons = []
    conditioned = []
    calls = []
    for label, s, n in records:
        p = s["fixed_cut"]
        for method in (
            "stay",
            "linear",
            "edge",
            "scalar",
            "two_plus_scalar",
            "transport",
        ):
            comparisons.append(outcomes(f"{label} · {METHODS[method]}", p, method))
        switches, against, frozen, alone = nine_counts(n)
        z = n["seven_calls"]
        calls.append(
            [
                label,
                n["correct"],
                switches,
                against,
                z["zero_T"]["also_after_cut"],
                frozen,
                alone,
                f"{z['transport']['also_after_cut']} / {z['transport']['total']}",
            ]
        )
        for name, key in [
            ("Cut to 7", "cut_to_seven"),
            ("T favors 9", "T_favors_nine_after_switch"),
            ("T fixed", "switch_to_seven_despite_frozen_T"),
            ("T alone", "T_alone_switches_to_seven"),
        ]:
            conditioned.append([label, name, interval(n[key])])
    gaps = []
    for label, _, n in records:
        for key, title in {
            "cut": "Measure cut",
            "zero_T": "Remove T",
            "freeze_T": "T fixed",
            "transplant_T": "T alone",
            "edge": "Edge",
            "scalar": "Scalar",
            "two_plus_scalar": "Two + scalar",
            "transport": "Transport",
        }.items():
            z = n["gap_delta"][key]
            gaps.append(
                [label, title, f"{z['mean']:+.2f}", f"{z['cut_delta_mae']:.2f}"]
            )
    return [
        "## Erasing the left side of a 9",
        (
            "Erase the same square on every digit, centered at row 14, column 9. Its location came from "
            "743 correctly classified development 9s. For the correctly classified 9s below, the last contrast "
            "T is half the difference of features 54 and 53. [The illustration](nine.png) was selected to show "
            "a switch to 7 even as the change in T supported 9."
        ),
        (
            "Each count from “T favors 9” through “T alone” conditions on the actual 9 → 7 switches. "
            "Remove T sets it to zero on the unedited image. T fixed applies every cut-induced change except T. "
            "T alone applies only the cut-induced change in T. The last column counts correct calls of 7 "
            "over all transport calls of 7 among the initial correct 9s."
        ),
        table(
            "Sample|Correct 9s|Cut to 7|T favors 9|Remove T gives 7|T fixed gives 7|T alone gives 7|7 calls hit",
            calls,
        ),
        details(
            "Conditional percentages, 9-over-7 gaps and all-digit forecasts",
            "Cut to 7 uses all initially correct 9s. Other rates use only the resulting switches to 7.",
            table("Sample|Condition|Rate, %", conditioned),
            "The signed gap is score 7 minus score 9. These means and errors use all initially correct 9s.",
            table("Sample|Operation|Mean gap change|Mean absolute error vs cut", gaps),
            "All ten classes contribute to the following fixed-cut comparison.",
            table(
                "Method|All hits|On switches|False alarms|Gap error|Margin error|Cosine|Rel. RMS",
                comparisons,
            ),
        ),
    ]


def challenges(records):
    checks = []
    angles = []
    cert = []
    digits = []
    errors = []
    examples = []
    for label, s in records:
        p = s["quarter"]
        near = s["near_boundary"]
        choices = [
            ("Chosen", p),
            ("Near tie", near),
            ("Clockwise", s["clockwise"]),
            ("Half turn", s["half"]),
            ("Fixed cut", s["fixed_cut"]),
            ("Cut, nonempty", s["fixed_cut_nonempty"]),
        ]
        choices.extend(("Random " + name, z) for name, z in s["random"].items())
        for name, z in choices:
            checks.append(
                [
                    label,
                    name,
                    z["n"],
                    z.get("switches", 0),
                    pct(
                        z["methods"]["transport"]["gap_direction_hits"],
                        z["nonzero_gap_changes"],
                    )
                    if z["n"]
                    else "—",
                    *fractions(z, "transport"),
                    fractions(z, "scalar")[1],
                    fractions(z, "two_plus_scalar")[1],
                ]
            )
        for digit, a in s["by_digit"].items():
            b = s["cut_by_digit"][digit]
            digits.append(
                [
                    label,
                    digit,
                    a["n"],
                    a["switches"],
                    *fractions(a, "transport"),
                    b["switches"],
                    *fractions(b, "transport"),
                ]
            )
        orbit = s["orbit"]
        m = orbit["matched_displacements"]
        angles.append(
            [
                label,
                interval(orbit["score_alternating_fraction"]),
                interval(orbit["pixel_alternating_fraction"]),
                num(orbit["cw_ccw_delta_cosine"]),
                m["n"],
                num(m["mean_square_half_over_quarter_scores"]),
                num(m["mean_square_half_over_quarter_pixels"]),
            ]
        )
        for k, r in s["certified"].items():
            cert.append(
                [
                    label,
                    k,
                    pct(r["n"], p["n"]),
                    pct(r["on_switches"], p["switches"]),
                    pct(r["near_boundary"], near["n"]),
                    r["errors"],
                ]
            )
        counts = failures(p)
        errors.append([label, *counts, sum(counts)])
        for k, name in FAILURES.items():
            for r in s["failures"][k]:
                examples.append(
                    [
                        label,
                        name,
                        r["row"],
                        r["label"],
                        ", ".join(map(str, r["center"])),
                        " → ".join(map(str, r["winners"])),
                        f"{r['predicted']:+.2f}",
                        f"{r['observed']:+.2f}",
                    ]
                )
    return [
        "## Where the forecast fails",
        "Transport can miss a switch, predict a switch to the wrong digit, or call a switch on a stable image.",
        table("Sample|Missed switch|Wrong replacement|False alarm|Total", errors),
        details(
            "All saved failure examples and results by digit",
            "Each record shows up to three rows per error type. The three digits give the clean, predicted and observed winners. "
            "The last two columns show changes in the original gap. Row and center indices start at zero.",
            table("Sample|Error|Row|Label|Center|Winners|Forecast|Observed", examples),
            "Quarter-turn and fixed-cut transport results by original digit label.",
            table(
                "Sample|Digit|Rows|Turn switches|Turn hits|On switches|Cut switches|Cut hits|On switches",
                digits,
            ),
        ),
        (
            "A local bound on the remaining bond terms can certify the transported winner. Coverage is cumulative "
            "as the number of additional measurements increases. Near ties have an original gap no larger than "
            "one tenth of the standard deviation of the ten scores."
        ),
        table(
            "Sample|Measurements|All certified|On switches|Near ties|Certified errors",
            cert,
        ),
        "## Rotation and location controls",
        (
            "Alternation measures the fraction of variation over four turns explained by reversing sign at each quarter-turn. "
            "Cosine compares clockwise and counterclockwise score changes. The last two ratios divide total squared half-turn "
            "change by total squared quarter-turn change on rows where squared pixel displacements match to within 5%."
        ),
        table(
            "Sample|Scores, %|Pixels, %|Cosine|Matched rows|Score ratio|Pixel ratio",
            angles,
        ),
        details(
            "Near ties, other turns, random locations and fixed cuts",
            "For a half turn the two directional moments are unchanged. Random squares are the same size as chosen squares. "
            "Empty and nonempty partition those rows. Invariant and moved are a second partition. "
            "Gap sign measures how often transport predicts the direction of a nonzero gap change. "
            "The last three columns show exact new winners among actual switches.",
            table(
                "Sample|Condition|Images|Switches|Gap sign|All transport hits|Transport|Scalar|Two + scalar",
                checks,
            ),
        ),
    ]


def transfer(records):
    compare = []
    intervals = []
    variants = []
    for label, d in records:
        for key, title in MODELS.items():
            model = d["models"][key]
            q = model["quarter"]
            p = q["methods"]["frozen_transport"]
            name = f"{label} · {title}"
            compare.append(
                [
                    name,
                    q["switches"],
                    *fractions(q, "frozen_transport"),
                    fractions(q, "stay")[0],
                    fractions(q, "linear")[0],
                    fractions(q, "two_plus_scalar")[0]
                    if "two_plus_scalar" in q["methods"]
                    else "n/a",
                    num(p["delta_cosine"]),
                ]
            )
            intervals.extend(
                advantages(
                    name,
                    q,
                    {
                        "linear": "Gradient",
                        "frozen_scalar": "Frozen scalar",
                        "permuted": "Relabeled",
                    },
                )
            )
            for method, method_title in {
                "frozen_edge": "Frozen edge",
                "frozen_scalar": "Frozen scalar",
                "frozen_two_plus_scalar": "Frozen two + scalar",
                "frozen_transport": "Frozen maps",
                "permuted": "Relabeled",
                "linear": "Gradient",
                "two_plus_scalar": "Own two + scalar",
                "transport": "Own maps",
            }.items():
                if method in q["methods"]:
                    variants.append(outcomes(name + " · " + method_title, q, method))
    return [
        "## Can the same explanation predict other classifiers?",
        (
            "Keep each target’s clean scores. Add the change predicted by Solstice, scaled by the ratio of centered score RMS "
            "on 4,000 unedited development images. Frozen hits and cosine use these forecasts. Stay, gradient and the target’s "
            "own two moments plus scalar report all-image agreement. Compare to staying put when switches are rare."
        ),
        table(
            "Target|Switches|Frozen hits|On switches|Stay|Gradient|Own two + scalar|Cosine",
            compare,
        ),
        (
            "Pooled uses Gaussian cells of ink and gradient measurements. Its own full map is exact by construction. "
            "Pixel ReLU operates on raw pixels and has no map predictor of its own. The power and shuffled refits "
            "use independently optimized letter strings."
        ),
        details(
            "Transfer controls and paired intervals",
            "Positive gains favor frozen transport. Relabeled cyclically permutes the predicted change across digit classes. "
            "Gap errors are in each target’s score units, which differ across models.",
            table(
                "Target|Control|All hits, pp|On switches, pp|Gap error reduction",
                intervals,
            ),
            table(
                "Forecast|All hits|On switches|False alarms|Gap error|Margin error|Cosine|Rel. RMS",
                variants,
            ),
        ),
    ]


def render(mnist, qmnist):
    records = [("MNIST", mnist), ("QMNIST", qmnist)]
    source = [(label, d["models"]["solstice"]) for label, d in records]
    q = source[-1][1]["quarter"]
    t = q["methods"]["transport"]
    scalar = q["methods"]["scalar"]
    two = q["methods"]["two_plus_scalar"]
    border = max(max(d["fft_border_check"]["max_abs"].values()) for _, d in records)
    scores = max(max(d["fft_check"]["max_abs"].values()) for _, d in records)
    parts = [
        "# Predicting how a stroke edit changes a classifier’s decision",
        (
            f"On the additional QMNIST images, Solstice switched digits on **{q['switches']:,}** quarter-turns. "
            f"Using ink, edge energy and interactions across the patch boundary predicted **{scalar['exact_switched_hits']:,}** "
            f"replacement digits correctly. Adding two orientation measurements raised this to **{two['exact_switched_hits']:,}**. "
            f"Tracking the full spatial pattern of orientations gave **{t['exact_switched_hits']:,}**. "
            "The target is the classifier’s decision after the edit. We have no human labels for the altered drawings."
        ),
        "[Protocol](LOCK.md) · [Derivation and limits](README.md) · [MNIST data](mnist.json) · [QMNIST data](qmnist.json)",
        (
            "MNIST uses training rows 50,000–59,999, previously available to the published programs. "
            "QMNIST uses the additional rows 10,000–59,999. Brackets give descriptive 95% intervals, using "
            f"independent MNIST rows and {qmnist['groups']:,} QMNIST writer clusters. Each image has equal weight. "
            "Comparisons are paired, without adjustment for multiple testing."
        ),
        *primary(source),
        *cuts([(label, d["models"]["solstice"], d["nines"]) for label, d in records]),
        *challenges(source),
        *transfer(records),
        "## Scope and checks",
        (
            "The forecasts use known weights and the unedited image. The spatial predictor includes exact interactions "
            "across the boundary. Any quadratic model also permits an exact response from its local Hessian. "
            "For a pure erasure, averaging the gradient and seam predictions gives the exact change. "
            "The directional comparisons test how much a small summary explains. [Development controls](challenge.json) "
            "also showed alternating responses in untrained keys."
        ),
        (
            f"Across the four Fourier keys and ten uncentered scores, maximum absolute differences from the inverse FFT were approximately {scores:.3g} "
            f"on clean and quarter-turned images and {border:.3g} on the separate border checks. "
            "Reproduce with `python -m collective.strokes.audit` followed by `python -m collective.strokes.report`."
        ),
    ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tex", action="store_true", help="Also write collective/nine-audit.tex"
    )
    args = parser.parse_args()
    records = []
    for name, n, offset, unit in [
        ("mnist", 10000, 50000, "rows"),
        ("qmnist", 50000, 10000, "writers"),
    ]:
        d = json.loads((HERE / f"{name}.json").read_text())
        if (d["split"], d["n"], d["offset"], d["uncertainty"]) != (
            name,
            n,
            offset,
            unit,
        ):
            raise ValueError(f"Expected the locked {name} record")
        records.append(d)
    (HERE / "RESULTS.md").write_text(render(*records))
    if args.tex:
        write_nine_tex(records[1])


if __name__ == "__main__":
    main()
