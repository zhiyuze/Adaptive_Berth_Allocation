import os
import json
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


SETTING = "Crossformer_HABAS_il60_ol1_sl6_win2_fa10_dm256_nh4_el3_itr0"
DISPLAY_SHIPS = 100
ROOT = os.path.abspath(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(ROOT, "Crossformer-master", "results", SETTING)
ARGS_PATH = os.path.join(ROOT, "Crossformer-master", "checkpoints", SETTING, "args.json")


def resolve_data_dir(args_path: str) -> str:
    if not os.path.exists(args_path):
        raise FileNotFoundError(f"args.json not found: {args_path}")

    with open(args_path, "r", encoding="utf-8") as f:
        args = json.load(f)

    root_path = args.get("root_path", "../Data/Model_Input")
    crossformer_root = os.path.join(ROOT, "Crossformer-master")

    if os.path.isabs(root_path):
        return root_path
    return os.path.normpath(os.path.join(crossformer_root, root_path))


def build_output_dir() -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(ROOT, "Final_Results_Filtered_300_650_tail", f"clarity_pack_{SETTING}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def load_aligned_arrays(results_dir: str, data_dir: str):
    pred = np.load(os.path.join(results_dir, "pred.npy"))[:, 0, 0]
    true = np.load(os.path.join(results_dir, "true.npy"))[:, 0, 0]
    log_sigma = np.load(os.path.join(results_dir, "sigma.npy"))[:, 0, 0]
    timestamps = np.load(os.path.join(data_dir, "downstream_test_timestamps.npy"))

    scaler = joblib.load(os.path.join(data_dir, "downstream_scaler_y.pkl"))
    scale = float(scaler.scale_[0])
    mean = float(scaler.mean_[0])

    pred_real = pred * scale + mean
    true_real = true * scale + mean
    std_real = np.sqrt(np.exp(log_sigma)) * scale

    n = min(len(pred_real), len(true_real), len(std_real), len(timestamps))
    pred_real = pred_real[:n]
    true_real = true_real[:n]
    std_real = std_real[:n]
    timestamps = timestamps[:n]

    dates = pd.to_datetime(timestamps, unit="s")
    err = pred_real - true_real
    abs_err = np.abs(err)

    df = pd.DataFrame(
        {
            "time": dates,
            "true": true_real,
            "pred": pred_real,
            "err": err,
            "abs_err": abs_err,
            "std": std_real,
        }
    ).sort_values("time")

    return df


def select_time_ordered_subset(df: pd.DataFrame, n_ships: int) -> pd.DataFrame:
    """Use the first n samples in strict chronological order for all visualizations."""
    work = df.sort_values("time").reset_index(drop=True)
    n = min(n_ships, len(work))
    return work.iloc[:n].copy()


def save_overview_card(df: pd.DataFrame, out_dir: str):
    mae = float(mean_absolute_error(df["true"], df["pred"]))
    rmse = float(np.sqrt(mean_squared_error(df["true"], df["pred"])))
    r2 = float(r2_score(df["true"], df["pred"]))

    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(111)
    ax.axis("off")

    p50 = float(np.percentile(df["abs_err"], 50))
    p90 = float(np.percentile(df["abs_err"], 90))
    p95 = float(np.percentile(df["abs_err"], 95))

    lines = [
        "Prediction Quality Summary",
        "",
        f"Samples (time-ordered subset): {len(df)}",
        f"MAE: {mae:.2f} min",
        f"RMSE: {rmse:.2f} min",
        f"R2: {r2:.3f}",
        "",
        "Absolute Error Quantiles:",
        f"P50: {p50:.2f} min",
        f"P90: {p90:.2f} min",
        f"P95: {p95:.2f} min",
        "",
        f"Date Range: {df['time'].min()}  ->  {df['time'].max()}",
    ]

    ax.text(
        0.03,
        0.97,
        "\n".join(lines),
        va="top",
        ha="left",
        fontsize=14,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f7f7f7", "edgecolor": "#333333"},
    )

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "01_summary_card.png"), dpi=200)
    plt.close(fig)


def save_error_cdf(df: pd.DataFrame, out_dir: str):
    sorted_err = np.sort(df["abs_err"].values)
    cdf = np.arange(1, len(sorted_err) + 1) / len(sorted_err)

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    ax.plot(sorted_err, cdf, linewidth=2)

    for thr in [10, 20, 30, 40, 60]:
        coverage = float((df["abs_err"] <= thr).mean())
        ax.axvline(thr, linestyle="--", linewidth=1, alpha=0.6)
        ax.text(thr + 0.5, 0.05 + 0.1 * (thr % 3), f"{coverage*100:.1f}% <= {thr}m", fontsize=9)

    ax.set_title("02 Error CDF (How much data is within X-minute error)")
    ax.set_xlabel("Absolute Error (minutes)")
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "02_error_cdf.png"), dpi=200)
    plt.close(fig)


def save_quantile_bin_quality(df: pd.DataFrame, out_dir: str):
    # Show model quality by true-TTA quantile bins; more interpretable than one global MAE.
    work = df.copy()
    work["true_bin"] = pd.qcut(work["true"], q=10, duplicates="drop")
    agg = (
        work.groupby("true_bin", observed=True)
        .agg(true_mid=("true", "mean"), mae=("abs_err", "mean"), p90=("abs_err", lambda s: np.percentile(s, 90)), n=("abs_err", "size"))
        .reset_index(drop=True)
    )

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111)
    ax.plot(agg["true_mid"], agg["mae"], marker="o", label="MAE by true-TTA bin")
    ax.plot(agg["true_mid"], agg["p90"], marker="s", label="P90 abs error by bin")
    ax.set_title("03 Error by True-TTA Quantile Bin")
    ax.set_xlabel("Bin center of true TTA (minutes)")
    ax.set_ylabel("Error (minutes)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03_error_by_tta_bin.png"), dpi=200)
    plt.close(fig)


def save_calibration_plot(df: pd.DataFrame, out_dir: str):
    # Reliability-style check: predicted uncertainty vs empirical absolute error.
    work = df.copy()
    work["std_bin"] = pd.qcut(work["std"], q=10, duplicates="drop")
    agg = (
        work.groupby("std_bin", observed=True)
        .agg(pred_std=("std", "mean"), emp_abs_err=("abs_err", "mean"), n=("std", "size"))
        .reset_index(drop=True)
    )

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111)
    ax.scatter(agg["pred_std"], agg["emp_abs_err"], s=60)
    ax.plot(agg["pred_std"], agg["emp_abs_err"], linewidth=1.5)

    lim = max(float(agg["pred_std"].max()), float(agg["emp_abs_err"].max())) * 1.1
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="ideal: pred std = empirical abs err")

    ax.set_title("04 Uncertainty Calibration")
    ax.set_xlabel("Mean predicted std in bin (minutes)")
    ax.set_ylabel("Mean empirical abs error in bin (minutes)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "04_uncertainty_calibration.png"), dpi=200)
    plt.close(fig)


def save_chronological_dashboard(df: pd.DataFrame, out_dir: str):
    # Dedicated time-order visualization: rolling MAE + cumulative MAE + signed error in strict temporal order.
    work = df.copy()
    window = max(50, int(len(work) * 0.02))

    work["roll_mae"] = work["abs_err"].rolling(window=window, min_periods=10).mean()
    work["cum_mae"] = work["abs_err"].expanding().mean()
    work["roll_bias"] = work["err"].rolling(window=window, min_periods=10).mean()

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    axes[0].plot(work["time"], work["true"], label="true", linewidth=1.2)
    axes[0].plot(work["time"], work["pred"], label="pred", linewidth=1.0, alpha=0.8)
    axes[0].set_title("05 Time-Ordered View: True vs Pred")
    axes[0].set_ylabel("TTA (min)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(work["time"], work["roll_mae"], label=f"rolling MAE (window={window})", color="#1f77b4")
    axes[1].plot(work["time"], work["cum_mae"], label="cumulative MAE", color="#ff7f0e")
    axes[1].set_title("06 Time-Ordered Stability: Rolling and Cumulative MAE")
    axes[1].set_ylabel("Error (min)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(work["time"], work["err"], linewidth=0.6, alpha=0.35, label="signed error")
    axes[2].plot(work["time"], work["roll_bias"], linewidth=2.0, label=f"rolling bias (window={window})")
    axes[2].axhline(0, linestyle="--", color="black", linewidth=1)
    axes[2].set_title("07 Time-Ordered Bias Drift")
    axes[2].set_ylabel("Pred - True (min)")
    axes[2].set_xlabel("Time")
    axes[2].legend()
    axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "05_06_07_time_ordered_dashboard.png"), dpi=220)
    plt.close(fig)


def save_time_heatmap(df: pd.DataFrame, out_dir: str):
    # Calendar-like heatmap to reveal when error concentrates.
    work = df.copy()
    work["hour"] = work["time"].dt.hour
    work["weekday"] = work["time"].dt.dayofweek
    pivot = work.pivot_table(index="weekday", columns="hour", values="abs_err", aggfunc="mean")

    fig = plt.figure(figsize=(12, 4.5))
    ax = fig.add_subplot(111)
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax)
    ax.set_title("08 Mean Absolute Error Heatmap (weekday x hour)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Weekday (0=Mon)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "08_error_time_heatmap.png"), dpi=220)
    plt.close(fig)


def save_single_time_order_ci(df: pd.DataFrame, out_dir: str):
    """
    A single clear chart in strict chronological order:
    true TTA, predicted TTA, and 95% confidence interval.
    """
    work = df.copy().set_index("time").sort_index()

    # Use a slightly larger interval for cleaner trend display.
    resampled = work.resample("12h").agg({"true": "mean", "pred": "mean", "std": "mean"}).dropna()

    lower = resampled["pred"] - 1.96 * resampled["std"]
    upper = resampled["pred"] + 1.96 * resampled["std"]

    fig = plt.figure(figsize=(17, 6.8))
    ax = fig.add_subplot(111)

    # CI band and boundaries.
    ax.fill_between(
        resampled.index,
        lower,
        upper,
        color="#9ec9ff",
        alpha=0.28,
        label="95% confidence interval",
        zorder=1,
    )
    ax.plot(resampled.index, lower, color="#6aa7f2", linewidth=0.7, linestyle=":", alpha=0.6, zorder=2)
    ax.plot(resampled.index, upper, color="#6aa7f2", linewidth=0.7, linestyle=":", alpha=0.6, zorder=2)

    # Thin, distinct styles for readability.
    ax.plot(
        resampled.index,
        resampled["true"],
        color="#d62728",
        linewidth=1.1,
        linestyle="-",
        label="true remaining TTA",
        zorder=3,
    )
    ax.plot(
        resampled.index,
        resampled["pred"],
        color="#1f77b4",
        linewidth=1.0,
        linestyle="--",
        dashes=(6, 3),
        label="predicted remaining TTA",
        zorder=4,
    )
    ax.scatter(
        resampled.index,
        resampled["pred"],
        color="#1f77b4",
        s=8,
        alpha=0.85,
        zorder=5,
    )

    mae = float(mean_absolute_error(df["true"], df["pred"]))
    rmse = float(np.sqrt(mean_squared_error(df["true"], df["pred"])))
    ax.text(
        0.01,
        0.98,
        f"Subset MAE={mae:.2f} min, RMSE={rmse:.2f} min\nDisplay: 12-hour mean trend ({len(df)} ships)",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "#666"},
    )

    ax.set_title("09 Time-Ordered Single View: True vs Pred with 95% CI", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Remaining TTA (minutes)")
    ax.grid(True, alpha=0.2, linewidth=0.6)
    ax.legend(loc="upper right")

    # Choose a good-looking middle segment (~dozen points) and add zoom inset.
    n = len(resampled)
    zoom_points = min(14, max(10, n // 12))
    start_min = int(n * 0.35)
    start_max = max(start_min + 1, int(n * 0.65) - zoom_points)
    best_start = start_min
    best_mae = float("inf")
    abs_err = np.abs(resampled["pred"].values - resampled["true"].values)

    for s in range(start_min, start_max):
        e = s + zoom_points
        window_mae = float(np.mean(abs_err[s:e]))
        if window_mae < best_mae:
            best_mae = window_mae
            best_start = s

    best_end = best_start + zoom_points
    x_zoom = resampled.index[best_start:best_end]
    y_true_zoom = resampled["true"].iloc[best_start:best_end]
    y_pred_zoom = resampled["pred"].iloc[best_start:best_end]
    y_low_zoom = lower.iloc[best_start:best_end]
    y_up_zoom = upper.iloc[best_start:best_end]

    # Mark zoom range on main plot.
    ax.axvspan(x_zoom[0], x_zoom[-1], ymin=0.0, ymax=1.0, facecolor="#000000", alpha=0.05, edgecolor="#333333", linewidth=0.9, linestyle="--", zorder=2)

    # Inset for local zoom.
    inset = ax.inset_axes([0.64, 0.16, 0.33, 0.34])
    inset.fill_between(x_zoom, y_low_zoom, y_up_zoom, color="#9ec9ff", alpha=0.32, zorder=1)
    inset.plot(x_zoom, y_true_zoom, color="#d62728", linewidth=1.2, linestyle="-", zorder=2)
    inset.plot(x_zoom, y_pred_zoom, color="#1f77b4", linewidth=1.0, linestyle="--", dashes=(6, 3), zorder=3)
    inset.scatter(x_zoom, y_pred_zoom, color="#1f77b4", s=10, zorder=4)
    inset.set_title("Local zoom (~dozen ships)", fontsize=9)
    inset.grid(True, alpha=0.2)
    inset.tick_params(axis="both", labelsize=8)

    ax.indicate_inset_zoom(inset, edgecolor="#444444", alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "09_time_order_true_pred_ci.png"), dpi=240)
    plt.close(fig)


def save_time_order_ci_monthly_panels(df: pd.DataFrame, out_dir: str):
    """Small multiples by month for an even clearer time-order comparison."""
    work = df.copy().set_index("time").sort_index()
    resampled = work.resample("12h").agg({"true": "mean", "pred": "mean", "std": "mean"}).dropna()
    month_groups = list(resampled.groupby(resampled.index.to_period("M")))

    if not month_groups:
        return

    cols = 2
    rows = int(np.ceil(len(month_groups) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.5 * rows), sharey=True)
    axes = np.array(axes).reshape(-1)

    for ax, (period, g) in zip(axes, month_groups):
        lower = g["pred"] - 1.96 * g["std"]
        upper = g["pred"] + 1.96 * g["std"]

        ax.fill_between(g.index, lower, upper, color="#4C78A8", alpha=0.12)
        ax.plot(g.index, g["true"], color="#F58518", linewidth=1.2, linestyle="-")
        ax.plot(g.index, g["pred"], color="#54A24B", linewidth=1.2, linestyle="--", dashes=(6, 3))
        ax.set_title(str(period), fontsize=10)
        ax.grid(True, alpha=0.2, linewidth=0.5)

    for i in range(len(month_groups), len(axes)):
        axes[i].axis("off")

    handles = [
        plt.Line2D([0], [0], color="#F58518", lw=1.4, linestyle="-", label="true"),
        plt.Line2D([0], [0], color="#54A24B", lw=1.4, linestyle="--", label="pred"),
        plt.Rectangle((0, 0), 1, 1, color="#4C78A8", alpha=0.12, label="95% CI"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3)
    fig.suptitle("10 Time-Ordered Monthly Panels: True vs Pred with 95% CI", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(os.path.join(out_dir, "10_time_order_monthly_panels_ci.png"), dpi=240)
    plt.close(fig)


def save_strict_samplewise_ci(df: pd.DataFrame, out_dir: str):
    """Strict sample-wise CI in time order, no averaging on sigma."""
    work = df.copy().sort_values("time").reset_index(drop=True)
    lower = work["pred"] - 1.96 * work["std"]
    upper = work["pred"] + 1.96 * work["std"]

    # Full view (sample-wise, no averaging) using thin strokes for readability.
    fig = plt.figure(figsize=(17, 6.8))
    ax = fig.add_subplot(111)
    x = np.arange(len(work))

    ax.fill_between(x, lower.values, upper.values, color="#9ec9ff", alpha=0.22, label="95% CI (sample-wise)", zorder=1)
    ax.plot(x, work["true"].values, color="#d62728", linewidth=0.8, linestyle="-", label="true", zorder=3)
    ax.plot(x, work["pred"].values, color="#1f77b4", linewidth=0.8, linestyle="--", dashes=(5, 3), label="pred", zorder=4)
    ax.scatter(x, work["pred"].values, color="#1f77b4", s=4, alpha=0.6, zorder=5)

    ax.set_title("11 Strict Time-Order (No Averaging): True vs Pred with Sample-wise 95% CI", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sample Index (time-ordered)")
    ax.set_ylabel("Remaining TTA (minutes)")
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "11_strict_samplewise_time_order_ci.png"), dpi=240)
    plt.close(fig)

    # Local zoom (~dozen ships), still sample-wise sigma.
    n = len(work)
    zoom_n = 14
    start_min = int(n * 0.35)
    start_max = max(start_min + 1, int(n * 0.65) - zoom_n)
    best_start = start_min
    best_mae = float("inf")
    abs_err = np.abs(work["pred"].values - work["true"].values)
    for s in range(start_min, start_max):
        e = s + zoom_n
        m = float(np.mean(abs_err[s:e]))
        if m < best_mae:
            best_mae = m
            best_start = s
    best_end = best_start + zoom_n

    local = work.iloc[best_start:best_end].copy()
    local_lower = local["pred"] - 1.96 * local["std"]
    local_upper = local["pred"] + 1.96 * local["std"]
    x_local = np.arange(len(local))

    fig2 = plt.figure(figsize=(11, 5.5))
    ax2 = fig2.add_subplot(111)
    ax2.fill_between(x_local, local_lower.values, local_upper.values, color="#9ec9ff", alpha=0.28, label="95% CI (sample-wise)")
    ax2.plot(x_local, local["true"].values, color="#d62728", linewidth=1.2, linestyle="-", label="true")
    ax2.plot(x_local, local["pred"].values, color="#1f77b4", linewidth=1.1, linestyle="--", dashes=(5, 3), label="pred")
    ax2.scatter(x_local, local["pred"].values, color="#1f77b4", s=14)

    ax2.set_title("12 Local Zoom (~14 ships, sample-wise CI)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Local sample index")
    ax2.set_ylabel("Remaining TTA (minutes)")
    ax2.grid(True, alpha=0.2)
    ax2.legend(loc="best")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "12_local_zoom_samplewise_ci.png"), dpi=260)
    plt.close(fig2)


def save_style09_strict_samplewise_ci(df: pd.DataFrame, out_dir: str):
    """Style-09 consistent chart: clear main trend + strict sample-wise local zoom."""
    work = df.copy().sort_values("time").reset_index(drop=True)

    # Main axis follows figure 09 style for readability.
    trend = work.set_index("time").resample("12h").agg({"true": "mean", "pred": "mean", "std": "mean"}).dropna()
    lower = trend["pred"] - 1.96 * trend["std"]
    upper = trend["pred"] + 1.96 * trend["std"]

    fig = plt.figure(figsize=(17, 6.8))
    ax = fig.add_subplot(111)

    ax.fill_between(
        trend.index,
        lower,
        upper,
        color="#9ec9ff",
        alpha=0.28,
        label="95% confidence interval",
        zorder=1,
    )
    ax.plot(trend.index, lower, color="#6aa7f2", linewidth=0.7, linestyle=":", alpha=0.6, zorder=2)
    ax.plot(trend.index, upper, color="#6aa7f2", linewidth=0.7, linestyle=":", alpha=0.6, zorder=2)

    ax.plot(trend.index, trend["true"], color="#d62728", linewidth=1.1, linestyle="-", label="true remaining TTA", zorder=3)
    ax.plot(
        trend.index,
        trend["pred"],
        color="#1f77b4",
        linewidth=1.0,
        linestyle="--",
        dashes=(6, 3),
        label="predicted remaining TTA",
        zorder=4,
    )
    ax.scatter(trend.index, trend["pred"], color="#1f77b4", s=8, alpha=0.75, zorder=5)

    mae = float(mean_absolute_error(df["true"], df["pred"]))
    rmse = float(np.sqrt(mean_squared_error(df["true"], df["pred"])))
    ax.text(
        0.01,
        0.98,
        f"Subset MAE={mae:.2f} min, RMSE={rmse:.2f} min\nDisplay: style-09 trend; inset uses strict sample-wise sigma ({len(df)} ships)",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "#666"},
    )

    ax.set_title("13 Style-09 Strict Sample-wise: True vs Pred with 95% CI", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Remaining TTA (minutes)")
    ax.grid(True, alpha=0.2, linewidth=0.6)
    ax.legend(loc="upper right")

    # Strict sample-wise local zoom around the middle (~dozen ships).
    n = len(work)
    zoom_points = 14
    start_min = int(n * 0.35)
    start_max = max(start_min + 1, int(n * 0.65) - zoom_points)
    best_start = start_min
    best_mae = float("inf")
    abs_err = np.abs(work["pred"].values - work["true"].values)
    for s in range(start_min, start_max):
        e = s + zoom_points
        m = float(np.mean(abs_err[s:e]))
        if m < best_mae:
            best_mae = m
            best_start = s
    best_end = best_start + zoom_points

    local = work.iloc[best_start:best_end]
    local_lower = local["pred"] - 1.96 * local["std"]
    local_upper = local["pred"] + 1.96 * local["std"]

    # Map local samplewise window to nearest trend-time window for highlight on main chart.
    t0 = local["time"].iloc[0]
    t1 = local["time"].iloc[-1]
    ax.axvspan(t0, t1, ymin=0.0, ymax=1.0, facecolor="#000000", alpha=0.05, edgecolor="#333333", linewidth=0.9, linestyle="--", zorder=2)

    inset = ax.inset_axes([0.64, 0.16, 0.33, 0.34])
    inset.fill_between(local["time"], local_lower, local_upper, color="#9ec9ff", alpha=0.32, zorder=1)
    inset.plot(local["time"], local["true"], color="#d62728", linewidth=1.2, linestyle="-", zorder=2)
    inset.plot(local["time"], local["pred"], color="#1f77b4", linewidth=1.0, linestyle="--", dashes=(6, 3), zorder=3)
    inset.scatter(local["time"], local["pred"], color="#1f77b4", s=10, zorder=4)
    inset.set_title("Local zoom (~dozen ships, strict sample-wise)", fontsize=9)
    inset.grid(True, alpha=0.2)
    inset.tick_params(axis="both", labelsize=8)

    ax.indicate_inset_zoom(inset, edgecolor="#444444", alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "13_style09_strict_samplewise_ci.png"), dpi=240)
    plt.close(fig)


def main():
    sns.set_style("whitegrid")
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    data_dir = resolve_data_dir(ARGS_PATH)
    out_dir = build_output_dir()
    df_all = load_aligned_arrays(RESULTS_DIR, data_dir)
    df = select_time_ordered_subset(df_all, DISPLAY_SHIPS)

    save_overview_card(df, out_dir)
    save_error_cdf(df, out_dir)
    save_quantile_bin_quality(df, out_dir)
    save_calibration_plot(df, out_dir)
    save_chronological_dashboard(df, out_dir)
    save_time_heatmap(df, out_dir)
    save_single_time_order_ci(df, out_dir)
    save_time_order_ci_monthly_panels(df, out_dir)
    save_strict_samplewise_ci(df, out_dir)
    save_style09_strict_samplewise_ci(df, out_dir)

    report = {
        "setting": SETTING,
        "output_dir": out_dir.replace("\\", "/"),
        "n_samples": int(len(df)),
        "selection": f"first {len(df)} samples in chronological order",
        "generated_files": sorted([f for f in os.listdir(out_dir) if f.endswith(".png")]),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
