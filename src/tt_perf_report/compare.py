# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Compare two performance reports op by op.

Takes two captures of the same workload, a baseline and a candidate, and lines their ops up
so each op's device time can be compared before and after a change. Each input is either a
report CSV written by ``tt-perf-report --csv`` or a raw profiler trace, which is first turned
into a report with the default settings. Ops are aligned in report (execution) order on their
op code, which includes the matmul and convolution shape, with a longest common subsequence,
so ops inserted, removed or fused by the change show up as unmatched rather than shifting
every later pairing. A convolution's tuning block ("[ABH=..|.. ADB SR]") is left out of the
match and reported as a config change instead, as are changes to input memory, math fidelity,
data types and core count, since that is usually what the change did.

Both captures must have device time for at least one op, and a multi-device capture must
have its devices merged (the default) so each op is one row; anything else is an input error
(exit status 2) rather than a misleading total.

``--max-regression PCT`` exits with status 1 when the candidate's total device time is more
than PCT percent above the baseline's, so the comparison can gate a CI job.
"""

import argparse
import contextlib
import io
import os
import re
import sys
import tempfile
from typing import List, NamedTuple, Optional, Sequence, Tuple

import pandas as pd

DEVICE_TIME = "Device Time [μs]"
GAP = "Op-to-Op Gap [μs]"
OP_CODE = "OP Code"
ID = "ID"
DEVICE = "Device"
DEVICE_ROW_IDS = "Device Row IDs"

# A trailing bracketed block on an op code is tuning, not identity: conv ops append their
# act-block height and double-buffer/split-reader flags, e.g. "[ABH=19|19 ADB SR]".
_TUNING_SUFFIX = re.compile(r"\s*(\[[^\[\]]*\])\s*$")

CSV_COLUMNS = [
    "Baseline ID",
    "Candidate ID",
    "OP Code",
    "Baseline Device Time [μs]",
    "Candidate Device Time [μs]",
    "Change [μs]",
    "Change [%]",
    "Config Change",
]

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


def _check_merge_mode(df: pd.DataFrame, path: str) -> None:
    """Reject a multi-device report whose rows are not one per op.

    With devices merged (the default), each op is one row and Device names the device that
    supplied its time. With --no-merge-devices, each op is one row per device, so summing
    every row multiplies device time by the device count. tt-perf-report 1.6.0 and later
    write Device Row IDs on merged rows that stand for more than one device, which settles
    it. Older reports lack that column, so a report where the same op code ran on more than
    one device cannot be told apart from an unmerged one and is rejected rather than guessed.
    """
    if DEVICE not in df.columns:
        return
    devices = df[DEVICE].dropna()
    if devices.nunique() <= 1:
        return
    if DEVICE_ROW_IDS in df.columns and df[DEVICE_ROW_IDS].notna().any():
        return  # merged: some rows already stand for several devices
    ops_per_device = df.loc[devices.index].groupby(DEVICE)[OP_CODE].apply(list)
    if len({tuple(ops) for ops in ops_per_device}) == 1:
        raise ValueError(
            f"{path}: written with --no-merge-devices, so each op has one row per device. "
            "Compare reports with devices merged (the default)."
        )
    device_count = df.loc[devices.index].groupby(OP_CODE)[DEVICE].nunique()
    if (device_count > 1).any():
        if DEVICE_ROW_IDS in df.columns:
            # A merged 1.6.0+ report with ops on several devices would name their rows.
            raise ValueError(
                f"{path}: the same ops ran on several devices but no row is merged, so this "
                "looks like a --no-merge-devices report with uneven devices. Compare reports "
                "with devices merged (the default)."
            )
        raise ValueError(
            f"{path}: ops ran on several devices, but this report has no Device Row IDs "
            "column, so it cannot tell whether its devices were merged. Regenerate it with "
            "tt-perf-report 1.6.0 or later (devices merged, the default), or pass the raw trace."
        )
    # Every op ran on exactly one device: a merged report of disjoint per-device work.


def load_report(path: str) -> pd.DataFrame:
    """Load a report CSV, keeping only rows with a device time, in report (execution) order.

    ID is the source row in the profiler trace and need not follow execution order, so the
    CSV's own row order is kept.
    """
    df = pd.read_csv(path)
    missing = [c for c in (ID, OP_CODE, DEVICE_TIME) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: not a tt-perf-report CSV (missing {', '.join(missing)})")
    df = df[df[DEVICE_TIME].notna()].reset_index(drop=True)
    _check_merge_mode(df, path)
    if df.empty or not (df[DEVICE_TIME] > 0).any():
        raise ValueError(f"{path}: no op has a device time, so there is nothing to compare.")
    return df


def _same_value(b, a) -> bool:
    # A column with blanks loads as float in one file and as int in another, so 64 and 64.0
    # must compare equal.
    try:
        return float(b) == float(a)
    except (TypeError, ValueError):
        return str(b) == str(a)


def split_op_code(op_code: str) -> Tuple[str, str]:
    """Split an op code into its matching key and its trailing tuning block, if any."""
    m = _TUNING_SUFFIX.search(op_code)
    if not m:
        return op_code, ""
    return op_code[: m.start()], m.group(1)


def _config_changes(before: pd.Series, after: pd.Series) -> str:
    changes = []
    b_tuning = split_op_code(str(before[OP_CODE]))[1]
    a_tuning = split_op_code(str(after[OP_CODE]))[1]
    if b_tuning != a_tuning:
        changes.append(f"Tuning: {b_tuning} -> {a_tuning}")
    for col in CONFIG_COLUMNS:
        if col not in before.index or col not in after.index:
            continue
        b, a = before[col], after[col]
        if pd.isna(b) and pd.isna(a):
            continue
        if pd.isna(b) or pd.isna(a) or not _same_value(b, a):
            changes.append(f"{col}: {'' if pd.isna(b) else b} -> {'' if pd.isna(a) else a}")
    return "; ".join(changes)


def _lcs_pairs(a: Sequence[str], b: Sequence[str]) -> List[Tuple[int, int]]:
    """Index pairs (i, j) of a longest common subsequence of a and b, in order.

    Myers' O((N+M)D) diff in its linear-space form: it finds the middle snake of the edit
    path and recurses on both halves, so two long captures that differ in a few places are
    cheap and memory stays linear. Unlike difflib.SequenceMatcher, which grows the longest
    contiguous block first, this never gives up a match to keep a block together: inserting
    C into A A A pairs all three A's.
    """
    pairs: List[Tuple[int, int]] = []
    stack = [(0, len(a), 0, len(b))]
    while stack:
        a_lo, a_hi, b_lo, b_hi = stack.pop()
        # Common prefix and suffix match outright.
        while a_lo < a_hi and b_lo < b_hi and a[a_lo] == b[b_lo]:
            pairs.append((a_lo, b_lo))
            a_lo += 1
            b_lo += 1
        while a_lo < a_hi and b_lo < b_hi and a[a_hi - 1] == b[b_hi - 1]:
            a_hi -= 1
            b_hi -= 1
            pairs.append((a_hi, b_hi))
        if a_lo == a_hi or b_lo == b_hi:
            continue
        x, y, u, v = _middle_snake(a, a_lo, a_hi, b, b_lo, b_hi)
        pairs.extend((x + k, y + k) for k in range(u - x))
        # Both halves are strictly smaller: the edit distance here is at least 1, and the
        # snake splits it between them.
        stack.append((a_lo, x, b_lo, y))
        stack.append((u, a_hi, v, b_hi))
    pairs.sort()
    return pairs


def _middle_snake(a, a_lo, a_hi, b, b_lo, b_hi) -> Tuple[int, int, int, int]:
    """The middle snake (x, y) -> (u, v) of a shortest edit path between the two ranges."""
    n, m = a_hi - a_lo, b_hi - b_lo
    delta = n - m
    odd = delta % 2 != 0
    size = n + m + 2
    offset = size // 2 + 1
    vf = [0] * (2 * offset + 2)
    vb = [0] * (2 * offset + 2)
    for d in range((n + m + 1) // 2 + 1):
        # Forward search from the top-left corner.
        for k in range(-d, d + 1, 2):
            if k == -d or (k != d and vf[offset + k - 1] < vf[offset + k + 1]):
                x = vf[offset + k + 1]
            else:
                x = vf[offset + k - 1] + 1
            y = x - k
            x0, y0 = x, y
            while x < n and y < m and a[a_lo + x] == b[b_lo + y]:
                x += 1
                y += 1
            vf[offset + k] = x
            if odd and delta - (d - 1) <= k <= delta + (d - 1):
                # Backward diagonal delta - k reached this one at step d - 1.
                if x + vb[offset + delta - k] >= n:
                    return a_lo + x0, b_lo + y0, a_lo + x, b_lo + y
        # Backward search from the bottom-right corner, in reversed coordinates.
        for k in range(-d, d + 1, 2):
            if k == -d or (k != d and vb[offset + k - 1] < vb[offset + k + 1]):
                x = vb[offset + k + 1]
            else:
                x = vb[offset + k - 1] + 1
            y = x - k
            x0, y0 = x, y
            while x < n and y < m and a[a_hi - 1 - x] == b[b_hi - 1 - y]:
                x += 1
                y += 1
            vb[offset + k] = x
            if not odd and -d <= delta - k <= d:
                if x + vf[offset + delta - k] >= n:
                    return a_hi - x, b_hi - y, a_hi - x0, b_hi - y0
    raise AssertionError("no middle snake found")  # unreachable for finite inputs


def compare_reports(baseline: pd.DataFrame, candidate: pd.DataFrame) -> Comparison:
    """Align two loaded reports op by op and compute per-op and total time changes."""
    base_ops = baseline[OP_CODE].astype(str).tolist()
    cand_ops = candidate[OP_CODE].astype(str).tolist()
    base_keys = [split_op_code(op)[0] for op in base_ops]
    cand_keys = [split_op_code(op)[0] for op in cand_ops]

    matched = []
    base_matched = set()
    cand_matched = set()
    for i, j in _lcs_pairs(base_keys, cand_keys):
        b_row, c_row = baseline.iloc[i], candidate.iloc[j]
        matched.append(
            OpDelta(
                baseline_id=int(b_row[ID]),
                candidate_id=int(c_row[ID]),
                op_code=base_keys[i],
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
    """All matched ops, in baseline order, as a table for --csv. Always has the header row."""
    rows = [
        [
            d.baseline_id,
            d.candidate_id,
            d.op_code,
            d.baseline_us,
            d.candidate_us,
            d.delta_us,
            d.delta_pct,
            d.config_changes,
        ]
        for d in cmp.matched
    ]
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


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

    if args.max_regression is not None:
        # load_report guarantees both totals are positive, so the percentage is defined.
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
