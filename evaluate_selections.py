#!/usr/bin/env python3
"""
Evaluate a classification run against your own past selections.

Compares the latest report in a sorted folder with a folder of photos you
actually chose (e.g. the album you share from), matching by filename.

Usage:
    python evaluate_selections.py "path/to/folder_sorted" --selected "path/to/Family Photos"
    python evaluate_selections.py "path/to/folder_sorted" --selected "..." --report classification_report_X.csv

Build the input folder from photos you have already sorted (both chosen and
not chosen), run `taster classify` on it (--dry-run is fine), then run this.

Photo-level numbers punish skipping near-duplicates you happened to keep, so
moment-level numbers are reported too: photos within --moment-gap seconds of
each other form one moment, and a moment counts as chosen if you kept any of it.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from taster.classification.moments import capture_time

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp", ".webm"}


def parse_arguments():
    parser = argparse.ArgumentParser(description="Evaluate Share picks against your own selections")
    parser.add_argument("sorted_folder", help="Output folder of a run (contains Reports/)")
    parser.add_argument("--selected", required=True, help="Folder of photos you chose")
    parser.add_argument("--report", help="Specific report CSV in Reports/ (default: most recent)")
    parser.add_argument("--share", default="Share", help="Name of the Share category (default: Share)")
    parser.add_argument("--moment-gap", type=int, default=300,
                        help="Seconds between photos that still count as one moment (default: 300)")
    return parser.parse_args()


def latest_report(reports_dir: Path) -> Path:
    reports = sorted(reports_dir.glob("classification_report_*.csv"), key=lambda p: p.stat().st_mtime)
    if not reports:
        raise FileNotFoundError(f"No classification reports in {reports_dir}")
    return reports[-1]


def summarize(df: pd.DataFrame, share: str, label: str) -> None:
    if df.empty:
        return
    picked = df["destination"] == share
    chosen = df["selected"]
    tp = int((picked & chosen).sum())
    precision = tp / picked.sum() if picked.sum() else 0.0
    recall = tp / chosen.sum() if chosen.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    print(f"\n{label}: {len(df)} files, you chose {int(chosen.sum())} ({chosen.mean():.0%})")
    print(f"   {share}: {int(picked.sum())} files | precision {precision:.0%} | recall {recall:.0%} | F1 {f1:.2f}")
    print(f"   {'Destination':<16}{'files':>7}{'you chose':>11}{'rate':>7}")
    for dest, count in Counter(df["destination"]).most_common():
        rows = df[df["destination"] == dest]
        print(f"   {dest:<16}{count:>7}{int(rows['selected'].sum()):>11}{rows['selected'].mean():>7.0%}")


def assign_moments(df: pd.DataFrame, gap: int) -> pd.Series:
    """Moment id per row; rows without a capture time get their own moment."""
    times = df["source"].map(lambda s: capture_time(Path(s)))
    order = times.dropna().sort_values()
    moment = pd.Series(range(len(df)), index=df.index) + len(df)  # untimed: unique ids
    current, last = 0, None
    for idx, t in order.items():
        if last is not None and (t - last).total_seconds() > gap:
            current += 1
        moment[idx] = current
        last = t
    return moment


def summarize_moments(df: pd.DataFrame, share: str) -> None:
    by = df.groupby("moment").agg(
        chosen=("selected", "sum"),
        shared=("destination", lambda d: int((d == share).sum())),
    )
    chosen_moments = by["chosen"] > 0
    shared_moments = by["shared"] > 0
    both = chosen_moments & shared_moments
    recall = both.sum() / chosen_moments.sum() if chosen_moments.sum() else 0.0
    precision = both.sum() / shared_moments.sum() if shared_moments.sum() else 0.0
    extra = int((by["shared"] - by["chosen"]).clip(lower=0).sum())
    print(f"\nMoments: {len(by)} | you chose from {int(chosen_moments.sum())} | {share} picked from {int(shared_moments.sum())}")
    print(f"   moment precision {precision:.0%} | moment recall {recall:.0%}")
    print(f"   {share} photos beyond your own count per moment: {extra}")
    print(f"   {share} photos in moments you skipped entirely: {int(by.loc[~chosen_moments, 'shared'].sum())}")


def main():
    args = parse_arguments()
    sorted_folder = Path(args.sorted_folder)
    selected_dir = Path(args.selected)
    if not selected_dir.is_dir():
        print(f"Error: selected folder not found: {selected_dir}")
        sys.exit(1)

    reports_dir = sorted_folder / "Reports"
    report = reports_dir / args.report if args.report else latest_report(reports_dir)
    print(f"Report: {report}")

    selected = {p.name for p in selected_dir.iterdir() if p.is_file()}
    df = pd.read_csv(report)
    df["name"] = df["source"].map(lambda s: Path(s).name)
    df["selected"] = df["name"].isin(selected)
    is_video = df["name"].map(lambda n: Path(n).suffix.lower() in VIDEO_EXTS)

    summarize(df[~is_video], args.share, "Photos")
    summarize(df[is_video], args.share, "Videos")

    df["moment"] = assign_moments(df, args.moment_gap)
    summarize_moments(df, args.share)


if __name__ == "__main__":
    main()
