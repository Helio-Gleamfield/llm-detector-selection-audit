"""Plot the common-eight MITDB policy means from a successful offline replay."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.checks.open(encoding="utf-8", newline="") as file:
        values = {row["metric"]: row["actual"] for row in csv.DictReader(file)
                  if row["status"] == "PASS"}

    names = ("LLM, full", "LLM, masked", "Fixed IF", "Ridge")
    identifiers = ("full", "masked", "fixed_IF", "frozen_Ridge")
    ap = [float(values[f"mitdb/all8/{identifier}"]) for identifier in identifiers]
    fig, ax = plt.subplots(figsize=(6.6, 3.35), layout="constrained")
    bars = ax.barh(names, ap, color=["#285e78", "#70a6ba", "#a2a9b1", "#717984"])
    ax.bar_label(bars, fmt="%.4f", padding=5)
    ax.set(xlim=(0, 0.43), xlabel="Mean pointwise average precision",
           title="Frozen MITDB transfer on the common eight records")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
