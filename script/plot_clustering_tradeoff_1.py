#!/usr/bin/env python3
"""
Plot Incorrect Clustering Ratio (%) vs Clustered Spectra Ratio (%) from a CSV.
Auto-detects series, handles fraction-to-percent conversion, and can shade a ROI.
For headless servers, we force the non-GUI 'Agg' backend to avoid Qt errors.
"""
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Avoid Qt/X11; render directly to file
import matplotlib.pyplot as plt

def find_col(df, candidates):
    for c in df.columns:
        lc = str(c).strip().lower()
        for k in candidates:
            if k in lc:
                return c
    return None

def main():
    ap = argparse.ArgumentParser(description="Plot CSR(%) vs ICR(%) from CSV with auto series detection.")
    ap.add_argument("csv", help="Path to CSV file")
    ap.add_argument("-o", "--out", default="clustering_tradeoff.png", help="Output image filename (PNG)")
    ap.add_argument("--title", default=None, help="Optional plot title")
    ap.add_argument("--ylim", default="0,100", help="Y-axis limits as 'min,max' (default: 0,100)")
    ap.add_argument("--xlim", default=None, help="X-axis limits as 'min,max' (optional)")
    ap.add_argument("--roi", action="store_true", help="Show shaded Region of Interest (default: off)")
    ap.add_argument("--roi_x", type=float, default=2.0, help="ROI is x <= this value (in %). Default: 2.0")
    ap.add_argument("--legend_loc", default="best", help="Matplotlib legend location (default: best)")
    ap.add_argument("--fontsize", type=int, default=14, help="Base font size for labels, ticks, legend (default: 14)")
    ap.add_argument("--markersize", type=float, default=6.0, help="Marker size for data points (default: 6)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    print(df)
    # Detect columns
    series_col = find_col(df, ["method", "algorithm", "name", "series", "model", "variant"])
    if series_col is None and "Unnamed: 0" in df.columns:
        series_col = "Unnamed: 0"
    x_col = find_col(df, ["incorrect clustering", "incorrect_cluster", "icr", "prop_clustered_incorrect", "x"])
    y_col = find_col(df, ["clustered spectra ratio", "clustered_spectra_ratio", "csr", "clustered spectra", "prop_clustered", "y"])
    print(x_col)
    print(y_col)
    if x_col is None or y_col is None:
        raise SystemExit("Could not find x/y columns. Make sure your CSV has columns like 'Incorrect Clustering Ratio' and 'Clustered Spectra Ratio'.")

    # Drop rows where either axis value is missing
#   df = df.dropna(subset=[x_col, y_col])
    x_col = 'prop_clustered_incorrect' 
    y_col = 'prop_clustered'
    # Convert to percent if in fraction [0,1]
    x_vals = df[x_col].astype(float)
    y_vals = df[y_col].astype(float)

    print(x_vals)
    print(y_vals)
    if x_vals.max() <= 1.0: df[x_col] = x_vals * 100.0
    if y_vals.max() <= 1.0: df[y_col] = y_vals * 100.0

    plt.figure(figsize=(7.5, 5.0))

    # Group by series (or treat all as one if none)
    if series_col and series_col in df.columns:
        for series_name, sub in df.groupby(series_col):
            sub = sub.sort_values(by=x_col)
            plt.plot(sub[x_col], sub[y_col], marker="o", markersize=args.markersize, label=str(series_name))
    else:
        df = df.sort_values(by=x_col)
        plt.plot(df[x_col], df[y_col], marker="o", markersize=args.markersize, label="Series")

    # Optional ROI shading
    if args.roi:
        plt.axvspan(0, args.roi_x, alpha=0.2, label="Region of Interest")

    # Labels & styling with user-defined font size
    plt.xlabel("Incorrect Clustering Ratio (%)", fontsize=args.fontsize)
    plt.ylabel("Clustered Spectra Ratio (%)", fontsize=args.fontsize)

    # Axis limits
    if args.ylim:
        y_min, y_max = [float(v) for v in args.ylim.split(",")]
        plt.ylim(y_min, y_max)
    if args.xlim:
        x_min, x_max = [float(v) for v in args.xlim.split(",")]
        plt.xlim(x_min, x_max)

    if args.title:
        plt.title(args.title, fontsize=args.fontsize + 2)

    # Legend & ticks
    plt.legend(loc=args.legend_loc, fontsize=args.fontsize)
    plt.tick_params(axis="both", which="major", labelsize=args.fontsize)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Saved figure to {args.out}")

if __name__ == "__main__":
    main()
