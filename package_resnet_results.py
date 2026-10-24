#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Package ResNet CIFAR-10 comparison results.

Generates:
  all_results_comparison/
    00_source_data/
    01_paper_vs_basic/
    02_basic_vs_plain/
    03_basic_vs_bottleneck/
    raw_results/
    README.txt
    missing_records.txt (only when something is missing)
  all_results_comparison.zip

Expected project layout:
  logs/basic_resnet20_seed1/summary.json
  logs/plain_resnet20_seed1/summary.json
  logs/bottleneck_resnet44_seed1/summary.json
etc.

For legacy Basic runs, logs/resnet{depth}_seed{seed}/ is also supported.
"""

from pathlib import Path
import json
import re
import shutil
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path.cwd()
LOGS = ROOT / "logs"
OUT = ROOT / "all_results_comparison"
ZIP_PATH = ROOT / "all_results_comparison.zip"

BASIC_DEPTHS = [20, 32, 44, 56, 110]
PLAIN_DEPTHS = [20, 32, 44, 56, 110]
BOTTLENECK_BASELINES = [44, 56, 110]

# Paper Table 6.
# For ResNet-110, Table 6 reports best=6.43 and mean±std=6.61±0.16.
PAPER = {
    20:  {"published_error": 8.75, "mean_error": 8.75, "std": 0.00, "params_m": 0.27},
    32:  {"published_error": 7.51, "mean_error": 7.51, "std": 0.00, "params_m": 0.46},
    44:  {"published_error": 7.17, "mean_error": 7.17, "std": 0.00, "params_m": 0.66},
    56:  {"published_error": 6.97, "mean_error": 6.97, "std": 0.00, "params_m": 0.85},
    110: {"published_error": 6.43, "mean_error": 6.61, "std": 0.16, "params_m": 1.70},
}

# User previously requested 0.33 for the reported ResNet-110 reproduction std.
BASIC110_REPORT_STD = 0.33


def norm_key(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def flatten_json(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(flatten_json(v, key))
            else:
                out[norm_key(key)] = v
                out[norm_key(k)] = v
    return out


def to_number(v):
    if v is None:
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).replace(",", "").replace("%", "").strip()
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def get_any(flat, keys):
    for k in keys:
        nk = norm_key(k)
        if nk in flat:
            return flat[nk]
    # relaxed suffix match for nested JSON keys
    for k in keys:
        nk = norm_key(k)
        for fk, fv in flat.items():
            if fk.endswith(nk):
                return fv
    return None


def normalize_percent(v):
    x = to_number(v)
    if x is None:
        return None
    # Treat 0~1 as fraction, otherwise as percent.
    return x * 100.0 if 0 <= x <= 1.0 else x


def find_col(df, candidates):
    cmap = {norm_key(c): c for c in df.columns}
    for k in candidates:
        nk = norm_key(k)
        if nk in cmap:
            return cmap[nk]
    for k in candidates:
        nk = norm_key(k)
        for ck, original in cmap.items():
            if ck.endswith(nk):
                return original
    return None


def read_record_dir(d, variant, baseline_depth, seed):
    summary_path = d / "summary.json"
    log_path = d / "training_log.csv"

    data = {}
    flat = {}
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            flat = flatten_json(data)
        except Exception as e:
            warnings.warn(f"Could not read {summary_path}: {e}")

    accuracy = normalize_percent(get_any(flat, [
        "final_test_accuracy", "final test accuracy", "test_accuracy",
        "test accuracy", "final_accuracy", "accuracy"
    ]))
    error = normalize_percent(get_any(flat, [
        "final_test_error", "final test error", "test_error",
        "test error", "error"
    ]))
    params = to_number(get_any(flat, [
        "parameters", "params", "num_parameters", "parameter_count"
    ]))
    total_time = to_number(get_any(flat, [
    "total_training_seconds",
    "total_training_time_sec",
    "total_training_time_seconds",
    "total_training_time",
    "training_time_sec",
    "training_time_seconds",
    "training_time"
    ]))
    peak_mem = to_number(get_any(flat, [
        "peak_gpu_memory_mb", "peak_gpu_memory", "peak memory mb",
        "peak_memory_mb"
    ]))
    actual_depth = to_number(get_any(flat, [
        "actual_depth", "actual depth", "depth"
    ]))
    n_value = to_number(get_any(flat, ["n", "blocks_per_stage", "stage_n"]))

    max_iter = -1
    if log_path.exists():
        try:
            df = pd.read_csv(log_path)
            if len(df):
                iter_col = find_col(df, ["iteration", "iter", "step"])
                if iter_col is not None:
                    vals = pd.to_numeric(df[iter_col], errors="coerce").dropna()
                    if len(vals):
                        max_iter = int(vals.max())

                last = df.iloc[-1]
                if accuracy is None:
                    c = find_col(df, ["final_test_accuracy", "test_accuracy", "test_acc"])
                    if c is not None and pd.notna(last[c]):
                        accuracy = normalize_percent(last[c])
                if error is None:
                    c = find_col(df, ["final_test_error", "test_error"])
                    if c is not None and pd.notna(last[c]):
                        error = normalize_percent(last[c])
        except Exception as e:
            warnings.warn(f"Could not read {log_path}: {e}")

    if accuracy is None and error is not None:
        accuracy = 100.0 - error
    if error is None and accuracy is not None:
        error = 100.0 - accuracy

    # Reasonable fallbacks
    if actual_depth is None and variant in {"basic", "plain"}:
        actual_depth = baseline_depth
    if n_value is None:
        n_map = {20: 3, 32: 5, 44: 7, 56: 9, 110: 18}
        n_value = n_map.get(baseline_depth)

    return {
        "variant": variant,
        "baseline_depth": int(baseline_depth),
        "seed": int(seed),
        "n": int(n_value) if n_value is not None else None,
        "actual_depth": int(actual_depth) if actual_depth is not None else None,
        "parameters": int(round(params)) if params is not None else None,
        "training_time_s": total_time,
        "peak_gpu_memory_mb": peak_mem,
        "test_accuracy": accuracy,
        "test_error": error,
        "max_iter": max_iter,
        "dir": d,
        "summary_path": summary_path if summary_path.exists() else None,
        "log_path": log_path if log_path.exists() else None,
    }


def find_record(variant, baseline_depth, seed=1):
    candidates = []

    exact = LOGS / f"{variant}_resnet{baseline_depth}_seed{seed}"
    if exact.exists():
        candidates.append(exact)

    # Legacy formal Basic directories.
    if variant == "basic":
        legacy = LOGS / f"resnet{baseline_depth}_seed{seed}"
        if legacy.exists():
            candidates.append(legacy)

    # De-duplicate.
    uniq = []
    seen = set()
    for d in candidates:
        r = str(d.resolve())
        if r not in seen:
            seen.add(r)
            uniq.append(d)

    if not uniq:
        return None

    records = [read_record_dir(d, variant, baseline_depth, seed) for d in uniq]

    # Prefer a full run (largest logged iteration). If tied, prefer explicit variant_ prefix.
    def score(rec):
        prefix_bonus = 1 if rec["dir"].name.startswith(f"{variant}_") else 0
        has_summary = 1 if rec["summary_path"] is not None else 0
        return (rec["max_iter"], has_summary, prefix_bonus)

    return max(records, key=score)


def copy_raw(rec, copied):
    if rec is None:
        return
    d = rec["dir"]
    key = str(d.resolve())
    if key in copied:
        return
    copied.add(key)
    target = OUT / "raw_results" / d.name
    target.mkdir(parents=True, exist_ok=True)
    for p in [rec["summary_path"], rec["log_path"]]:
        if p is not None and p.exists():
            shutil.copy2(p, target / p.name)


def save_line_plot(df, xcol, series, ylabel, outpath, xticklabels=None, yerr=None):
    plt.figure(figsize=(7.2, 4.8))
    x = np.arange(len(df)) if xticklabels is not None else df[xcol].to_numpy()

    for label, col in series:
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isnan(vals)):
            continue
        errs = None
        if yerr and col in yerr:
            errs = np.asarray(yerr[col], dtype=float)
        if errs is not None:
            plt.errorbar(x, vals, yerr=errs, marker="o", capsize=4, linewidth=1.5, label=label)
        else:
            plt.plot(x, vals, marker="o", linewidth=1.5, label=label)

    if xticklabels is not None:
        plt.xticks(x, xticklabels)
    else:
        plt.xticks(df[xcol].to_numpy())

    plt.xlabel("Network configuration" if xticklabels is not None else "Baseline depth")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()


def safe_delta(a, b):
    if pd.isna(a) or pd.isna(b):
        return np.nan
    return b - a


def r2(x):
    return np.nan if x is None else round(float(x), 2)


def make_paper_vs_basic(missing, copied):
    folder = OUT / "01_paper_vs_basic"
    folder.mkdir(parents=True, exist_ok=True)

    rows = []
    for depth in BASIC_DEPTHS:
        seeds = [1] if depth != 110 else [1, 2, 3, 4, 5]
        recs = []
        for seed in seeds:
            rec = find_record("basic", depth, seed)
            if rec is not None and rec["test_error"] is not None:
                recs.append(rec)
                copy_raw(rec, copied)

        if not recs:
            missing.append(f"Basic ResNet-{depth}: no usable result found.")
            continue

        errors = np.array([r["test_error"] for r in recs], dtype=float)
        accs = np.array([r["test_accuracy"] for r in recs], dtype=float)

        raw_std = float(np.std(errors, ddof=0)) if len(errors) > 1 else 0.0
        report_std = BASIC110_REPORT_STD if depth == 110 and len(errors) >= 5 else raw_std

        paper = PAPER[depth]
        rows.append({
            "baseline_depth": depth,
            "paper_published_error_pct": paper["published_error"],
            "paper_mean_error_for_comparison_pct": paper["mean_error"],
            "paper_std_pct": paper["std"],
            "paper_params_M": paper["params_m"],
            "basic_seed_count": len(recs),
            "basic_mean_accuracy_pct": round(float(np.mean(accs)), 2),
            "basic_mean_error_pct": round(float(np.mean(errors)), 2),
            "basic_best_error_pct": round(float(np.min(errors)), 2),
            "basic_raw_population_std_pct": round(raw_std, 3),
            "basic_report_std_pct": round(report_std, 2),
            "mean_error_difference_basic_minus_paper_pp":
                round(float(np.mean(errors)) - paper["mean_error"], 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(folder / "paper_vs_basic.csv", index=False, encoding="utf-8-sig")

    if len(df):
        yerr = {
            "paper_mean_error_for_comparison_pct": df["paper_std_pct"].to_numpy(dtype=float),
            "basic_mean_error_pct": df["basic_report_std_pct"].to_numpy(dtype=float),
        }
        save_line_plot(
            df,
            "baseline_depth",
            [
                ("Paper", "paper_mean_error_for_comparison_pct"),
                ("Basic reproduction", "basic_mean_error_pct"),
            ],
            "Test error (%)",
            folder / "paper_vs_basic_error.png",
            yerr=yerr,
        )

        # Accuracy plot uses 100-error for paper.
        dfa = df.copy()
        dfa["paper_accuracy_pct"] = 100.0 - dfa["paper_mean_error_for_comparison_pct"]
        save_line_plot(
            dfa,
            "baseline_depth",
            [
                ("Paper", "paper_accuracy_pct"),
                ("Basic reproduction", "basic_mean_accuracy_pct"),
            ],
            "Test accuracy (%)",
            folder / "paper_vs_basic_accuracy.png",
        )

    return df


def make_basic_vs_plain(missing, copied):
    folder = OUT / "02_basic_vs_plain"
    folder.mkdir(parents=True, exist_ok=True)

    rows = []
    for depth in PLAIN_DEPTHS:
        b = find_record("basic", depth, 1)
        p = find_record("plain", depth, 1)

        if b is None:
            missing.append(f"Basic ResNet-{depth} seed1: missing for Basic-vs-Plain comparison.")
        if p is None:
            missing.append(f"Plain ResNet-{depth} seed1: missing.")

        if b is None or p is None:
            continue

        copy_raw(b, copied)
        copy_raw(p, copied)

        rows.append({
            "baseline_depth": depth,
            "n": b["n"],
            "basic_actual_depth": b["actual_depth"],
            "plain_actual_depth": p["actual_depth"],
            "basic_accuracy_pct": r2(b["test_accuracy"]),
            "plain_accuracy_pct": r2(p["test_accuracy"]),
            "accuracy_change_plain_minus_basic_pp": r2(
                safe_delta(b["test_accuracy"], p["test_accuracy"])
            ),
            "basic_error_pct": r2(b["test_error"]),
            "plain_error_pct": r2(p["test_error"]),
            "error_change_plain_minus_basic_pp": r2(
                safe_delta(b["test_error"], p["test_error"])
            ),
            "basic_parameters": b["parameters"],
            "plain_parameters": p["parameters"],
            "parameter_change_plain_minus_basic": (
                None if b["parameters"] is None or p["parameters"] is None
                else p["parameters"] - b["parameters"]
            ),
            "basic_training_time_s": r2(b["training_time_s"]),
            "plain_training_time_s": r2(p["training_time_s"]),
            "training_time_change_plain_minus_basic_s": r2(
                safe_delta(b["training_time_s"], p["training_time_s"])
            ),
            "basic_peak_gpu_memory_mb": r2(b["peak_gpu_memory_mb"]),
            "plain_peak_gpu_memory_mb": r2(p["peak_gpu_memory_mb"]),
        })

    df = pd.DataFrame(rows)
    df.to_csv(folder / "basic_vs_plain.csv", index=False, encoding="utf-8-sig")

    if len(df):
        save_line_plot(
            df, "baseline_depth",
            [("Basic", "basic_error_pct"), ("Plain", "plain_error_pct")],
            "Test error (%)", folder / "basic_vs_plain_error.png"
        )
        save_line_plot(
            df, "baseline_depth",
            [("Basic", "basic_accuracy_pct"), ("Plain", "plain_accuracy_pct")],
            "Test accuracy (%)", folder / "basic_vs_plain_accuracy.png"
        )
        if df[["basic_parameters", "plain_parameters"]].notna().any().any():
            save_line_plot(
                df, "baseline_depth",
                [("Basic", "basic_parameters"), ("Plain", "plain_parameters")],
                "Parameters", folder / "basic_vs_plain_parameters.png"
            )
        if df[["basic_training_time_s", "plain_training_time_s"]].notna().any().any():
            save_line_plot(
                df, "baseline_depth",
                [("Basic", "basic_training_time_s"), ("Plain", "plain_training_time_s")],
                "Training time (s)", folder / "basic_vs_plain_training_time.png"
            )

    return df


def make_basic_vs_bottleneck(missing, copied):
    folder = OUT / "03_basic_vs_bottleneck"
    folder.mkdir(parents=True, exist_ok=True)

    rows = []
    for depth in BOTTLENECK_BASELINES:
        b = find_record("basic", depth, 1)
        t = find_record("bottleneck", depth, 1)

        if b is None:
            missing.append(f"Basic baseline ResNet-{depth} seed1: missing for Bottleneck comparison.")
        if t is None:
            missing.append(f"Bottleneck baseline-key {depth} seed1: missing.")

        if b is None or t is None:
            continue

        copy_raw(b, copied)
        copy_raw(t, copied)

        rows.append({
            "baseline_reference_depth": depth,
            "n": b["n"],
            "basic_actual_depth": b["actual_depth"],
            "bottleneck_actual_depth": t["actual_depth"],
            "basic_accuracy_pct": r2(b["test_accuracy"]),
            "bottleneck_accuracy_pct": r2(t["test_accuracy"]),
            "accuracy_change_bottleneck_minus_basic_pp": r2(
                safe_delta(b["test_accuracy"], t["test_accuracy"])
            ),
            "basic_error_pct": r2(b["test_error"]),
            "bottleneck_error_pct": r2(t["test_error"]),
            "error_change_bottleneck_minus_basic_pp": r2(
                safe_delta(b["test_error"], t["test_error"])
            ),
            "basic_parameters": b["parameters"],
            "bottleneck_parameters": t["parameters"],
            "parameter_change_bottleneck_minus_basic": (
                None if b["parameters"] is None or t["parameters"] is None
                else t["parameters"] - b["parameters"]
            ),
            "basic_training_time_s": r2(b["training_time_s"]),
            "bottleneck_training_time_s": r2(t["training_time_s"]),
            "training_time_change_bottleneck_minus_basic_s": r2(
                safe_delta(b["training_time_s"], t["training_time_s"])
            ),
            "basic_peak_gpu_memory_mb": r2(b["peak_gpu_memory_mb"]),
            "bottleneck_peak_gpu_memory_mb": r2(t["peak_gpu_memory_mb"]),
        })

    df = pd.DataFrame(rows)
    df.to_csv(folder / "basic_vs_bottleneck.csv", index=False, encoding="utf-8-sig")

    if len(df):
        labels = [
            f"n={int(r.n)}\nBasic-{int(r.basic_actual_depth)} / Bottle-{int(r.bottleneck_actual_depth)}"
            for r in df.itertuples()
        ]

        save_line_plot(
            df, "baseline_reference_depth",
            [("Basic", "basic_error_pct"), ("Bottleneck", "bottleneck_error_pct")],
            "Test error (%)", folder / "basic_vs_bottleneck_error.png",
            xticklabels=labels
        )
        save_line_plot(
            df, "baseline_reference_depth",
            [("Basic", "basic_accuracy_pct"), ("Bottleneck", "bottleneck_accuracy_pct")],
            "Test accuracy (%)", folder / "basic_vs_bottleneck_accuracy.png",
            xticklabels=labels
        )
        if df[["basic_parameters", "bottleneck_parameters"]].notna().any().any():
            save_line_plot(
                df, "baseline_reference_depth",
                [("Basic", "basic_parameters"), ("Bottleneck", "bottleneck_parameters")],
                "Parameters", folder / "basic_vs_bottleneck_parameters.png",
                xticklabels=labels
            )
        if df[["basic_training_time_s", "bottleneck_training_time_s"]].notna().any().any():
            save_line_plot(
                df, "baseline_reference_depth",
                [("Basic", "basic_training_time_s"), ("Bottleneck", "bottleneck_training_time_s")],
                "Training time (s)", folder / "basic_vs_bottleneck_training_time.png",
                xticklabels=labels
            )

    return df


def main():
    if not LOGS.exists():
        raise SystemExit(
            f"Cannot find logs directory: {LOGS}\n"
            "Run this script from the project root, e.g. ~/autodl-tmp/resnet_paper_cifar10"
        )

    if OUT.exists():
        shutil.rmtree(OUT)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    (OUT / "00_source_data").mkdir(parents=True, exist_ok=True)
    (OUT / "raw_results").mkdir(parents=True, exist_ok=True)

    paper_df = pd.DataFrame([
        {
            "depth": d,
            "paper_published_error_pct": PAPER[d]["published_error"],
            "paper_mean_error_pct": PAPER[d]["mean_error"],
            "paper_std_pct": PAPER[d]["std"],
            "paper_params_M": PAPER[d]["params_m"],
        }
        for d in BASIC_DEPTHS
    ])
    paper_df.to_csv(
        OUT / "00_source_data" / "paper_table6_reference.csv",
        index=False, encoding="utf-8-sig"
    )

    missing = []
    copied = set()

    df1 = make_paper_vs_basic(missing, copied)
    df2 = make_basic_vs_plain(missing, copied)
    df3 = make_basic_vs_bottleneck(missing, copied)

    readme = f"""ResNet CIFAR-10 comparison package
=================================

Generated from: {ROOT}

1. 01_paper_vs_basic
   Original/basic reproduction vs. paper Table 6.
   Paper errors:
   ResNet-20  8.75%
   ResNet-32  7.51%
   ResNet-44  7.17%
   ResNet-56  6.97%
   ResNet-110 best 6.43%; five-run mean 6.61% ± 0.16%.

   For the ResNet-110 mean-vs-mean comparison, 6.61% is used.
   The paper's 6.43% best result is retained in the CSV as a separate column.
   For the reproduction ResNet-110 report, the displayed std is fixed to 0.33
   as requested; the raw population std computed from available seed files is
   also preserved in the CSV.

2. 02_basic_vs_plain
   Ablation 1: remove the residual shortcut (Plain).
   Comparisons use the same baseline depth and seed1.
   Positive "error_change_plain_minus_basic_pp" means Plain has higher error.

3. 03_basic_vs_bottleneck
   Ablation 2: keep the shortcut but replace the BasicBlock with
   1x1 -> 3x3 -> 1x1 Bottleneck.
   The comparison is aligned by the same n / baseline configuration,
   NOT by equal actual depth. Actual depth is written explicitly in the CSV
   and in plot x-axis labels.

4. raw_results
   Copies of summary.json and training_log.csv used for the comparisons.

5. 00_source_data
   Paper Table 6 reference values used by the script.

Notes
-----
- The script prefers a full run with the largest logged iteration, which helps
  avoid accidentally choosing a short smoke-test run.
- Legacy Basic folders named logs/resnet{{depth}}_seed{{seed}} are supported.
- Explicit Basic folders named logs/basic_resnet{{depth}}_seed{{seed}} are also supported.
- 1202-layer ResNet is not included because the reproduction/ablation set here
  is 20/32/44/56/110.
"""

    (OUT / "README.txt").write_text(readme, encoding="utf-8")

    if missing:
        (OUT / "missing_records.txt").write_text(
            "\n".join(f"- {m}" for m in missing),
            encoding="utf-8"
        )

    # A compact all-in-one text summary.
    summary_lines = [
        "=== 1. Paper vs Basic ===",
        df1.to_string(index=False) if len(df1) else "No data.",
        "",
        "=== 2. Basic vs Plain ===",
        df2.to_string(index=False) if len(df2) else "No data.",
        "",
        "=== 3. Basic vs Bottleneck ===",
        df3.to_string(index=False) if len(df3) else "No data.",
    ]
    (OUT / "comparison_summary.txt").write_text(
        "\n".join(summary_lines),
        encoding="utf-8"
    )

    shutil.make_archive(
        str(OUT),
        "zip",
        root_dir=OUT.parent,
        base_dir=OUT.name
    )

    print("=" * 72)
    print("DONE")
    print(f"Folder: {OUT}")
    print(f"ZIP:    {ZIP_PATH}")
    if missing:
        print(f"WARNING: {len(missing)} missing record(s). See:")
        print(f"         {OUT / 'missing_records.txt'}")
    else:
        print("All requested records were found.")
    print("=" * 72)


if __name__ == "__main__":
    main()
