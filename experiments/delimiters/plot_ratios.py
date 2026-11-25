from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# ---------------------------------------------------------
# File locations
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "q9_plot_data.csv"

OUTPUT_DIR = BASE_DIR / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------
# Read and validate the data
# ---------------------------------------------------------

df = pd.read_csv(CSV_PATH)

required_columns = {
    "p_d",
    "n_multiplier",
    "n",
    "c",
    "r",
    "l",
    "structure",
    "p_random",
    "p_cyclic_mismatch",
    "R",
}

missing_columns = required_columns.difference(df.columns)

if missing_columns:
    raise ValueError(
        f"CSV is missing required columns: {sorted(missing_columns)}"
    )


# ---------------------------------------------------------
# Curve order and mathematical legend labels
# ---------------------------------------------------------

structure_order = [
    "(c,r)=(2,4), l=8",
    "(c,r)=(3,4), l=12",
    "(c,r)=(4,4), l=16",
    "(c,r)=(2,6), l=12",
    "(c,r)=(3,6), l=18",
]

structure_labels = {
    "(c,r)=(2,4), l=8": r"$(c,r)=(2,4),\ l=8$",
    "(c,r)=(3,4), l=12": r"$(c,r)=(3,4),\ l=12$",
    "(c,r)=(4,4), l=16": r"$(c,r)=(4,4),\ l=16$",
    "(c,r)=(2,6), l=12": r"$(c,r)=(2,6),\ l=12$",
    "(c,r)=(3,6), l=18": r"$(c,r)=(3,6),\ l=18$",
}


# ---------------------------------------------------------
# Use identical axes for all three figures
# ---------------------------------------------------------

X_MIN = 0.0006
X_MAX = 0.0104

Y_MIN = 5e-5
Y_MAX = 2e-2


# ---------------------------------------------------------
# Create one figure for each sequence-length scaling
# ---------------------------------------------------------

for multiplier in [1, 5, 10]:

    subset = df[
        df["n_multiplier"] == multiplier
    ].copy()

    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    for structure in structure_order:

        curve = subset[
            subset["structure"] == structure
        ].sort_values("p_d")

        ax.plot(
            curve["p_d"],
            curve["R"],
            marker="o",
            linewidth=2,
            markersize=4.5,
            label=structure_labels[structure],
        )

    # Use a logarithmic vertical scale.
    ax.set_yscale("log")

    # Force identical axis ranges in every figure.
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)

    # Display deletion probabilities as percentages.
    ax.xaxis.set_major_formatter(
        PercentFormatter(xmax=1.0, decimals=1)
    )

    ax.set_xlabel(r"Deletion probability $P_d$")

    ax.set_ylabel(
        r"Ratio $R=P_{\mathrm{cyclic}}/"
        r"P_{\mathrm{random}}$"
    )

    ax.set_title(
        rf"Ratio $R$ versus deletion probability, "
        rf"$n\approx {multiplier}/P_d$"
    )

    ax.grid(
        True,
        which="both",
        linestyle="--",
        linewidth=0.6,
        alpha=0.55,
    )

    # Keep the legend outside the plotting region in every figure.
    ax.legend(
        title="Delimiter structure",
        fontsize=9,
        title_fontsize=9,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
    )

    fig.tight_layout()

    png_path = (
        OUTPUT_DIR
        / f"R_vs_Pd_n_{multiplier}_over_Pd.png"
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


print(f"Finished. The three PNG files are in: {OUTPUT_DIR}")
