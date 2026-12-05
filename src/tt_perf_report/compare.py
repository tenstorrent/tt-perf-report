# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Compare two performance reports op by op.

Takes two captures of the same workload, a baseline and a candidate, and lines their ops up
so each op's device time can be compared before and after a change. Each input is either a
report CSV written by ``tt-perf-report --csv`` or a raw profiler trace, which is first turned
into a report with the default settings. Ops are aligned on their op code (which includes the
matmul shape) with a longest-matching-subsequence match, so ops inserted, removed or fused by
the change show up as unmatched rather than shifting every later pairing. Matched ops whose
input memory, math fidelity, data types or core count changed are marked, since that is
usually what the change did.

``--max-regression PCT`` exits with status 1 when the candidate's total device time is more
than PCT percent above the baseline's, so the comparison can gate a CI job.
"""

import argparse
import contextlib
import difflib
import io
import os
import sys
import tempfile
from typing import List, NamedTuple, Optional

import pandas as pd

DEVICE_TIME = "Device Time [μs]"
GAP = "Op-to-Op Gap [μs]"
OP_CODE = "OP Code"
ID = "ID"

# Columns that describe how an op was configured. A difference here is reported next to the
# timing change, since it is usually the reason for it.
CONFIG_COLUMNS = [
    "Input 0 Memory",
    "Math Fidelity",
    "Output Datatype",
    "Input 0 Datatype",
    "Input 1 Datatype",
    "Cores",
]


class OpDelta(NamedTuple):
    baseline_id: int
    candidate_id: int
    op_code: str
    baseline_us: float
    candidate_us: float
    config_changes: str

    @property
    def delta_us(self) -> float:
        return self.candidate_us - self.baseline_us

    @property
    def delta_pct(self) -> Optional[float]:
        if self.baseline_us == 0:
            return None
        return self.delta_us / self.baseline_us * 100.0


class Comparison(NamedTuple):
    matched: List[OpDelta]
    baseline_only: pd.DataFrame
    candidate_only: pd.DataFrame
    baseline_device_us: float
    candidate_device_us: float
    baseline_gap_us: float
    candidate_gap_us: float

    @property
    def total_delta_pct(self) -> Optional[float]:
        if self.baseline_device_us == 0:
            return None
        return (self.candidate_device_us - self.baseline_device_us) / self.baseline_device_us * 100.0


def is_report_csv(path: str) -> bool:
    """True for a CSV written by ``tt-perf-report --csv``, False for a raw profiler trace."""
    columns = pd.read_csv(path, nrows=0).columns
    return DEVICE_TIME in columns and OP_CODE in columns


def report_from_trace(trace_path: str, workdir: str, name: str) -> str:
    """Run the default report on a raw trace and return the path of its report CSV."""
    from tt_perf_report.perf_report import generate_perf_report

    out = os.path.join(workdir, f"{name}.csv")
    with contextlib.redirect_stdout(io.StringIO()):
        generate_perf_report(
            [trace_path],
            start_signpost=None,
            end_signpost=None,
            ignore_signposts=False,
            print_signposts=False,
            min_percentage=0.5,
            id_range=None,
            arch=None,
            csv_output_file=out,
            no_advice=True,
            tracing_mode=False,
            raw_op_codes=False,
            no_host_ops=False,
            no_summary=True,
            group_by=None,
            classic_colors=False,
            summary_file=None,
            no_stacked_report=True,
            no_stack_by_in0=False,
            stacked_csv=None,
            no_merge_devices=False,
        )
    return out


def load_report(path: str) -> pd.DataFrame:
    """Load a report CSV, keeping only rows that ran on a device, in report order."""
    df = pd.read_csv(path)
    missing = [c for c in (ID, OP_CODE, DEVICE_TIME) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: not a tt-perf-report CSV (missing {', '.join(missing)})")
    if "Device Row IDs" in df.columns and "Device" in df.columns:
        if df["Device Row IDs"].isna().all() and df["Device"].nunique(dropna=True) > 1:
            raise ValueError(
                f"{path}: written with --no-merge-devices, so each op has one row per device. "
                "Compare reports with devices merged (the default)."
            )
    df = df[df[DEVICE_TIME].notna()].copy()
    df = df.sort_values(ID, kind="stable").reset_index(drop=True)
    return df


def _same_value(b, a) -> bool:
    # A column with blanks loads as float in one file and as int in another, so 64 and 64.0
    # must compare equal.
    try:
        return float(b) == float(a)
    except (TypeError, ValueError):
        return str(b) == str(a)


def _config_changes(before: pd.Series, after: pd.Series) -> str:
    changes = []
    for col in CONFIG_COLUMNS:
        if col not in before.index or col not in after.index:
            continue
        b, a = before[col], after[col]
        if pd.isna(b) and pd.isna(a):
            continue
        if pd.isna(b) or pd.isna(a) or not _same_value(b, a):
            changes.append(f"{col}: {'' if pd.isna(b) else b} -> {'' if pd.isna(a) else a}")
    return "; ".join(changes)


def compare_reports(baseline: pd.DataFrame, candidate: pd.DataFrame) -> Comparison:
    """Align two loaded reports op by op and compute per-op and total time changes."""
    base_ops = baseline[OP_CODE].astype(str).tolist()
    cand_ops = candidate[OP_CODE].astype(str).tolist()
    matcher = difflib.SequenceMatcher(a=base_ops, b=cand_ops, autojunk=False)

    matched = []
    base_matched = set()
    cand_matched = set()
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            i, j = block.a + k, block.b + k
            b_row, c_row = baseline.iloc[i], candidate.iloc[j]
            matched.append(
                OpDelta(
                    baseline_id=int(b_row[ID]),
                    candidate_id=int(c_row[ID]),
                    op_code=base_ops[i],
                    baseline_us=float(b_row[DEVICE_TIME]),
                    candidate_us=float(c_row[DEVICE_TIME]),
                    config_changes=_config_changes(b_row, c_row),
                )
            )
            base_matched.add(i)
            cand_matched.add(j)

    base_only = baseline.iloc[[i for i in range(len(baseline)) if i not in base_matched]]
    cand_only = candidate.iloc[[j for j in range(len(candidate)) if j not in cand_matched]]

    def gap_total(df):
        if GAP not in df.columns:
            return 0.0
        # Negative gaps come from concurrent subdevices and add no time, as in the report.
        return float(df[GAP].clip(lower=0).sum())

    return Comparison(
        matched=matched,
        baseline_only=base_only,
        candidate_only=cand_only,
        baseline_device_us=float(baseline[DEVICE_TIME].sum()),
        candidate_device_us=float(candidate[DEVICE_TIME].sum()),
        baseline_gap_us=gap_total(baseline),
        candidate_gap_us=gap_total(candidate),
    )


def _fmt_us(us: float) -> str:
    return f"{us:,.1f}"


def _fmt_pct(pct: Optional[float]) -> str:
    return "-" if pct is None else f"{pct:+.1f}%"


def format_comparison(cmp: Comparison, top_n: int = 15) -> str:
    lines = []
    total_delta = cmp.candidate_device_us - cmp.baseline_device_us
    lines.append("Device time (sum of ops):")
    lines.append(
        f"  baseline {_fmt_us(cmp.baseline_device_us)} μs, candidate {_fmt_us(cmp.candidate_device_us)} μs, "
        f"change {total_delta:+,.1f} μs ({_fmt_pct(cmp.total_delta_pct)})"
    )
    lines.append(
        f"Op-to-op gaps: baseline {_fmt_us(cmp.baseline_gap_us)} μs, candidate {_fmt_us(cmp.candidate_gap_us)} μs"
    )
    lines.append(
        f"Ops: {len(cmp.matched)} matched, {len(cmp.baseline_only)} only in baseline, "
        f"{len(cmp.candidate_only)} only in candidate"
    )

    ranked = sorted(cmp.matched, key=lambda d: abs(d.delta_us), reverse=True)[:top_n]
    if ranked:
        lines.append("")
        lines.append(f"Largest changes among matched ops (top {len(ranked)} by |change|):")
        header = ["Base ID", "Cand ID", "OP Code", "Base μs", "Cand μs", "Change μs", "Change", "Config change"]
        rows = [
            [
                str(d.baseline_id),
                str(d.candidate_id),
                d.op_code,
                _fmt_us(d.baseline_us),
                _fmt_us(d.candidate_us),
                f"{d.delta_us:+,.1f}",
                _fmt_pct(d.delta_pct),
                d.config_changes,
            ]
            for d in ranked
        ]
        widths = [max(len(header[c]), *(len(r[c]) for r in rows)) for c in range(len(header))]
        lines.append("  ".join(h.ljust(w) for h, w in zip(header, widths)).rstrip())
        for r in rows:
            lines.append("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip())

    for label, df in (("Only in baseline", cmp.baseline_only), ("Only in candidate", cmp.candidate_only)):
        if len(df):
            top = df.sort_values(DEVICE_TIME, ascending=False).head(5)
            lines.append("")
            lines.append(f"{label}: {len(df)} ops, {_fmt_us(float(df[DEVICE_TIME].sum()))} μs; longest:")
            for _, r in top.iterrows():
                lines.append(f"  ID {int(r[ID])}  {r[OP_CODE]}  {_fmt_us(float(r[DEVICE_TIME]))} μs")
    return "\n".join(lines)


def comparison_to_frame(cmp: Comparison) -> pd.DataFrame:
    """All matched ops, in baseline order, as a table for --csv."""
    return pd.DataFrame(
        [
            {
                "Baseline ID": d.baseline_id,
                "Candidate ID": d.candidate_id,
                "OP Code": d.op_code,
                "Baseline Device Time [μs]": d.baseline_us,
                "Candidate Device Time [μs]": d.candidate_us,
                "Change [μs]": d.delta_us,
                "Change [%]": d.delta_pct,
                "Config Change": d.config_changes,
            }
            for d in cmp.matched
        ]
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two performance reports op by op (baseline vs candidate)."
    )
    parser.add_argument("baseline", help="Report CSV from tt-perf-report --csv, or a raw profiler trace")
    parser.add_argument("candidate", help="Report CSV from tt-perf-report --csv, or a raw profiler trace")
    parser.add_argument("--top", type=int, default=15, help="Matched ops to list (default: 15)")
    parser.add_argument("--csv", metavar="OUTPUT_FILE", help="Write every matched op's change to a CSV")
    parser.add_argument(
        "--max-regression",
        type=float,
        metavar="PCT",
        help="Exit with status 1 if total device time grew by more than PCT percent",
    )
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as workdir:
        paths = []
        for name, path in (("baseline", args.baseline), ("candidate", args.candidate)):
            paths.append(path if is_report_csv(path) else report_from_trace(path, workdir, name))
        try:
            baseline, candidate = load_report(paths[0]), load_report(paths[1])
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2

    cmp = compare_reports(baseline, candidate)
    print(format_comparison(cmp, top_n=args.top))

    if args.csv:
        comparison_to_frame(cmp).to_csv(args.csv, index=False)

    if args.max_regression is not None and cmp.total_delta_pct is not None:
        if cmp.total_delta_pct > args.max_regression:
            print(
                f"\nTotal device time grew {cmp.total_delta_pct:.1f}%, above the "
                f"{args.max_regression:g}% limit.",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
