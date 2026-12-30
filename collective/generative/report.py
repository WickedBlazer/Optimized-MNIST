"""Summarize the prepared development-only confirmation results."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def collect(records):
    keys = records["54"]["keys"] | records["57"]["keys"]
    out = {}
    for family in ("cranmer", "solstice", "powers", "shuffled", "all"):
        rows = [v for k, v in keys.items() if family == "all" or k.startswith(family)]
        out[family] = sum(r["hits"] for r in rows)
    out["gap"] = mean(r["gap_variance"]["explained"] for r in keys.values())
    out["matrix"] = records["54"]["offblock"]["explained"]
    return out


def summary(data):
    result = defaultdict(list)
    for name in data["54"]:
        result[name].append(collect({k: data[k][name] for k in ("54", "57")}))
    for row in data["runs"].values():
        for name in row["54"]:
            result[name].append(collect({k: row[k][name] for k in ("54", "57")}))
    return result


def table(result):
    print(
        "method                 Cranmer Solstice  powers shuffled     all     gap  matrix"
    )
    for name, rows in result.items():
        avg = {k: mean(r[k] for r in rows) for k in rows[0]}
        print(f"{name:<22}", end="")
        for family in ("cranmer", "solstice", "powers", "shuffled", "all"):
            print(f"{avg[family]:8.2f}", end="")
        print(f"{avg['gap']:8.3f}{avg['matrix']:8.3f}")


def compare(result):
    print("Paired differences of 3_geometry_within against each method")
    print("comparison             metric    wins   minimum   maximum")
    for ref in (
        "3_original",
        "3_real8",
        "3_random_within",
        "3_wrong_digit",
        "3_white_within",
        "3_jacobian_ink",
        "3_jacobian_white",
        "3_jacobian_smooth",
    ):
        if ref not in result:
            continue
        for metric in ("all", "gap"):
            delta = [
                a[metric] - b[metric]
                for a, b in zip(result["3_geometry_within"], result[ref], strict=True)
            ]
            print(
                f"{ref:<22} {metric:<7} {sum(d > 0 for d in delta):6d} {min(delta):9.3f} {max(delta):9.3f}"
            )


if __name__ == "__main__":
    result = summary(json.loads((HERE / "confirmation.json").read_text()))
    for name in ("white.json", "stress.json", "alignment.json", "polarity.json"):
        additional = HERE / name
        if additional.exists():
            result.update(summary(json.loads(additional.read_text())))
    table(result)
    compare(result)
