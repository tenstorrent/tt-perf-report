# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Compare two performance reports op by op.

Takes two captures of the same workload, a baseline and a candidate, and lines their ops
up so each op's device time can be compared before and after a change. Each input is
either a report CSV written by ``tt-perf-report --csv`` or a raw profiler trace, which
is first turned into a report with the default settings. Ops are aligned in report
(execution) order on their op code, which includes the matmul and convolution shape,
with a longest common subsequence, so ops inserted, removed or fused by the change show
up as unmatched rather than shifting every later pairing. A convolution's tuning block
("[ABH=..|.. ADB SR]") is left out of the match and reported as a config change instead,
as are changes to input memory, math fidelity, data types and core count, since that is
usually what the change did.

Both captures must have a usable device time for at least one op, and no device time may
be negative, non-finite or text. A multi-device capture must have its devices merged
(the default) so each op is one row. Anything else, and any input that cannot be read,
is an input error (exit status 2) rather than a misleading total.

``--max-regression PCT`` exits with status 1 when the candidate's total device time is
more than PCT percent above the baseline's, so the comparison can gate a CI job. Totals
are only comparable when both captures cover the same window, so the gate warns when
either capture has ops the other lacks, and ``--strict`` turns that into exit status 2.
"""

import argparse
import contextlib
import io
import math
import os
import re
import sys
import tempfile
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tt_perf_report.csv_values import finite_float_column, sanitize_text
from tt_perf_report.report_columns import (
    DEVICE_ROW_IDS_HEADER,
    report_csv_column_labels,
)

DEVICE_TIME = report_csv_column_labels["Device Time"]
GAP = report_csv_column_labels["Op-to-Op Gap"]
DEVICE_ROW_IDS = DEVICE_ROW_IDS_HEADER
OP_CODE = "OP Code"
ID = "ID"
DEVICE = "Device"

# load_report needs all of these. A file with any of the report-only headers is read
# as a report (and gets a "missing ..." message if it lacks the rest) rather than being
# run through the raw-trace path, whose op code header is "OP CODE".
REQUIRED_COLUMNS = (ID, OP_CODE, DEVICE_TIME)
REPORT_MARKER_COLUMNS = (OP_CODE, DEVICE_TIME)

# A trailing bracketed block on an op code is tuning, not identity: conv ops append
# their act-block height and double-buffer/split-reader flags, as in
# "[ABH=19|19 ADB SR]".
_TUNING_SUFFIX = re.compile(r"\s*(\[[^\[\]]*\])\s*$")

# Alignment costs O((N + M) * D) for D differences. Captures this far apart are not two
# runs of one workload (or are reordered beyond what pairing ops can describe), so they
# are reported as an input error instead of running for minutes.
MAX_ALIGNMENT_DISTANCE = 2000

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

# Columns that describe how an op was configured. A difference here is reported next to
# the timing change, since it is usually the reason for it.
CONFIG_COLUMNS = [
    "Input 0 Memory",
    "Math Fidelity",
    "Output Datatype",
    "Input 0 Datatype",
    "Input 1 Datatype",
    "Cores",
]

# Where load_report keeps a report's op-to-op gap total, which counts every row,
# including the untimed rows it drops before alignment.
_GAP_TOTAL_ATTR = "gap_total_us"


class InputError(ValueError):
    """An input that cannot be compared: unreadable, not a report, or inconsistent."""


def percent_change(before: float, after: float) -> Optional[float]:
    """Change from before to after in percent, or None when before is zero."""
    if before == 0:
        return None
    return (after - before) / before * 100.0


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
        return percent_change(self.baseline_us, self.candidate_us)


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
        return percent_change(self.baseline_device_us, self.candidate_device_us)


def _read_columns(path: str) -> pd.Index:
    try:
        return pd.read_csv(path, nrows=0).columns
    except (OSError, UnicodeDecodeError) as e:
        raise InputError(f"{path}: cannot read file ({e})") from e
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        raise InputError(f"{path}: not a CSV file ({e})") from e


def is_report_csv(path: str) -> bool:
    """True for a CSV from ``tt-perf-report --csv``, False for a raw profiler trace."""
    columns = _read_columns(path)
    return any(c in columns for c in REPORT_MARKER_COLUMNS)


def report_from_trace(trace_path: str, workdir: str, name: str) -> str:
    """Run the default report on a raw trace and return the path of its report CSV.

    The report's own output is captured. If it fails, that output becomes the message of
    the InputError, so the reason is not lost.
    """
    from tt_perf_report.perf_report import generate_perf_report

    out = os.path.join(workdir, f"{name}.csv")
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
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
    except (SystemExit, Exception) as e:
        detail = captured.getvalue().strip() or str(e) or type(e).__name__
        raise InputError(f"{trace_path}: could not generate a report: {detail}") from e
    if not os.path.exists(out):
        raise InputError(f"{trace_path}: could not generate a report")
    return out


def _check_merge_mode(df: pd.DataFrame, path: str) -> None:
    """Reject a multi-device report whose rows are not one per op.

    With devices merged (the default), each op is one row and Device names the device
    that supplied its time. With --no-merge-devices, each op is one row per device, so
    summing every row multiplies device time by the device count. tt-perf-report 1.6.0
    and later write Device Row IDs on merged rows that stand for more than one device,
    which settles it. A report CSV records no merge mode otherwise, so when the same op
    code ran on more than one device and no row is marked as merged, the report is
    rejected rather than guessed at. A report compare generates itself from a raw trace
    is known to be merged and is not checked.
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
        raise InputError(
            f"{path}: written with --no-merge-devices, so each op has one row per "
            "device. Compare reports with devices merged (the default)."
        )
    device_count = df.loc[devices.index].groupby(OP_CODE)[DEVICE].nunique()
    if (device_count > 1).any():
        if DEVICE_ROW_IDS in df.columns:
            raise InputError(
                f"{path}: the same op ran on several devices but no row is marked as "
                "merged, so this looks like a --no-merge-devices report with uneven "
                "devices. Compare reports with devices merged (the default), or pass "
                "the raw trace."
            )
        raise InputError(
            f"{path}: the same op ran on several devices, but this report has no "
            "Device Row IDs column, so it cannot tell whether its devices were merged. "
            "Regenerate it with tt-perf-report 1.6.0 or later (devices merged, the "
            "default), or pass the raw trace."
        )
    # Every op ran on exactly one device: a merged report of disjoint per-device work.


def _check_device_times(df: pd.DataFrame, times: np.ndarray, path: str) -> None:
    """Reject device times that are present but unusable: text, infinite or negative."""
    raw = df[DEVICE_TIME]
    present = raw.notna() & (raw.astype(str).str.strip() != "")
    unusable = present.to_numpy() & np.isnan(times)
    if unusable.any():
        row = int(np.argmax(unusable))
        raise InputError(
            f"{path}: op ID {df[ID].iloc[row]} has an unusable device time "
            f"({sanitize_text(str(raw.iloc[row]))!r})."
        )
    negative = times < 0
    if negative.any():
        row = int(np.argmax(negative))
        raise InputError(
            f"{path}: op ID {df[ID].iloc[row]} has a negative device time "
            f"({times[row]:g})."
        )


def load_report(path: str, merged: bool = False) -> pd.DataFrame:
    """Load a report CSV, keeping only rows with a device time, in report order.

    ID is the source row in the profiler trace and need not follow execution order, so
    the CSV's own row order is kept. Text cells are stripped of control characters, as
    tt-perf-report does for the cells it reads. Pass merged=True for a report known to
    have its devices merged, such as one generated from a raw trace.
    """
    columns = _read_columns(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise InputError(
            f"{path}: not a tt-perf-report CSV (missing {', '.join(missing)})"
        )
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        raise InputError(f"{path}: not a CSV file ({e})") from e

    times = finite_float_column(df, DEVICE_TIME)
    _check_device_times(df, times, path)
    df[DEVICE_TIME] = times
    gaps = finite_float_column(df, GAP)
    if GAP in df.columns:
        df[GAP] = gaps
    for col in (OP_CODE, *CONFIG_COLUMNS):
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(sanitize_text)
    # Untimed rows can still carry a gap, and the report counts it, so the total is
    # taken before they are dropped. Negative gaps are overlap, not time between ops.
    gap_total = float(np.nansum(np.clip(gaps, 0, None)))

    df = df[df[DEVICE_TIME].notna()].reset_index(drop=True)
    if not merged:
        _check_merge_mode(df, path)
    if df.empty or not (df[DEVICE_TIME] > 0).any():
        raise InputError(
            f"{path}: no op has a device time, so there is nothing to compare."
        )
    df.attrs[_GAP_TOTAL_ATTR] = gap_total
    return df


def _same_value(before, after) -> bool:
    # A column with blanks loads as float in one file and as int in another, so 64 and
    # 64.0 must compare equal.
    try:
        return float(before) == float(after)
    except (TypeError, ValueError):
        return str(before) == str(after)


def split_op_code(op_code: str) -> Tuple[str, str]:
    """Split an op code into its matching key and its trailing tuning block, if any."""
    m = _TUNING_SUFFIX.search(op_code)
    if not m:
        return op_code, ""
    return op_code[: m.start()], m.group(1)


def _config_changes(
    before_tuning: str,
    after_tuning: str,
    before: Dict[str, object],
    after: Dict[str, object],
) -> str:
    changes = []
    if before_tuning != after_tuning:
        changes.append(f"Tuning: {before_tuning} -> {after_tuning}")
    for col, b in before.items():
        a = after[col]
        if pd.isna(b) and pd.isna(a):
            continue
        if pd.isna(b) or pd.isna(a) or not _same_value(b, a):
            changes.append(
                f"{col}: {'' if pd.isna(b) else b} -> {'' if pd.isna(a) else a}"
            )
    return "; ".join(changes)


def _lcs_pairs(
    a: Sequence[str], b: Sequence[str], max_distance: int = MAX_ALIGNMENT_DISTANCE
) -> List[Tuple[int, int]]:
    """Index pairs (i, j) of a longest common subsequence of a and b, in order.

    Items that never occur in the other sequence cannot be matched, so they are set
    aside first; that leaves the result unchanged and keeps captures whose shapes mostly
    changed cheap. The rest is Myers' O((N+M)D) diff in its linear-space form: it finds
    the middle snake of the edit path and recurses on both halves, so two long captures
    that differ in a few places are cheap and memory stays linear. Unlike
    difflib.SequenceMatcher, which grows the longest contiguous block first, this never
    gives up a match to keep a block together: inserting C into A A A pairs all three
    A's.
    Raises InputError when the remaining sequences are more than max_distance edits
    apart.
    """
    shared = set(a) & set(b)
    a_idx = [i for i, item in enumerate(a) if item in shared]
    b_idx = [j for j, item in enumerate(b) if item in shared]
    a_kept = [a[i] for i in a_idx]
    b_kept = [b[j] for j in b_idx]

    pairs: List[Tuple[int, int]] = []
    stack = [(0, len(a_kept), 0, len(b_kept))]
    while stack:
        a_lo, a_hi, b_lo, b_hi = stack.pop()
        # Common prefix and suffix match outright.
        while a_lo < a_hi and b_lo < b_hi and a_kept[a_lo] == b_kept[b_lo]:
            pairs.append((a_lo, b_lo))
            a_lo += 1
            b_lo += 1
        while a_lo < a_hi and b_lo < b_hi and a_kept[a_hi - 1] == b_kept[b_hi - 1]:
            a_hi -= 1
            b_hi -= 1
            pairs.append((a_hi, b_hi))
        if a_lo == a_hi or b_lo == b_hi:
            continue
        x, y, u, v = _middle_snake(a_kept, a_lo, a_hi, b_kept, b_lo, b_hi, max_distance)
        pairs.extend((x + k, y + k) for k in range(u - x))
        # Both halves are strictly smaller: the edit distance here is at least 1, and
        # the snake splits it between them.
        stack.append((a_lo, x, b_lo, y))
        stack.append((u, a_hi, v, b_hi))
    pairs.sort()
    return [(a_idx[i], b_idx[j]) for i, j in pairs]


def _middle_snake(
    a, a_lo, a_hi, b, b_lo, b_hi, max_distance: int
) -> Tuple[int, int, int, int]:
    """The middle snake (x, y) -> (u, v) of a shortest edit path between the ranges."""
    n, m = a_hi - a_lo, b_hi - b_lo
    delta = n - m
    odd = delta % 2 != 0
    size = n + m + 2
    offset = size // 2 + 1
    vf = [0] * (2 * offset + 2)
    vb = [0] * (2 * offset + 2)
    for d in range((n + m + 1) // 2 + 1):
        if 2 * d > max_distance:
            raise InputError(
                f"the captures differ in more than {max_distance} places after "
                "removing ops found in only one of them, so they cannot be aligned op "
                "by op. Check that both are captures of the same workload and window."
            )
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


class _Ops(NamedTuple):
    """One report's columns as plain lists, read once for the alignment loop."""

    keys: List[str]
    tunings: List[str]
    ids: list
    times: List[float]
    config: Dict[str, list]


def _ops(df: pd.DataFrame, config_columns: Sequence[str]) -> _Ops:
    split = [split_op_code(op) for op in df[OP_CODE].astype(str)]
    return _Ops(
        keys=[key for key, _ in split],
        tunings=[tuning for _, tuning in split],
        ids=df[ID].tolist(),
        times=df[DEVICE_TIME].astype(float).tolist(),
        config={col: df[col].tolist() for col in config_columns},
    )


def _gap_total(df: pd.DataFrame) -> float:
    if _GAP_TOTAL_ATTR in df.attrs:
        return df.attrs[_GAP_TOTAL_ATTR]
    if GAP not in df.columns:
        return 0.0
    # Negative gaps come from concurrent subdevices and add no time, as in the report.
    return float(df[GAP].clip(lower=0).sum())


def compare_reports(baseline: pd.DataFrame, candidate: pd.DataFrame) -> Comparison:
    """Align two loaded reports op by op and compute per-op and total time changes."""
    config_columns = [
        c for c in CONFIG_COLUMNS if c in baseline.columns and c in candidate.columns
    ]
    base, cand = _ops(baseline, config_columns), _ops(candidate, config_columns)

    matched = []
    base_matched = set()
    cand_matched = set()
    for i, j in _lcs_pairs(base.keys, cand.keys):
        matched.append(
            OpDelta(
                baseline_id=int(base.ids[i]),
                candidate_id=int(cand.ids[j]),
                op_code=base.keys[i],
                baseline_us=base.times[i],
                candidate_us=cand.times[j],
                config_changes=_config_changes(
                    base.tunings[i],
                    cand.tunings[j],
                    {col: base.config[col][i] for col in config_columns},
                    {col: cand.config[col][j] for col in config_columns},
                ),
            )
        )
        base_matched.add(i)
        cand_matched.add(j)

    base_only = baseline.iloc[
        [i for i in range(len(baseline)) if i not in base_matched]
    ]
    cand_only = candidate.iloc[
        [j for j in range(len(candidate)) if j not in cand_matched]
    ]

    return Comparison(
        matched=matched,
        baseline_only=base_only,
        candidate_only=cand_only,
        baseline_device_us=float(baseline[DEVICE_TIME].sum()),
        candidate_device_us=float(candidate[DEVICE_TIME].sum()),
        baseline_gap_us=_gap_total(baseline),
        candidate_gap_us=_gap_total(candidate),
    )


def _fmt_us(us: float) -> str:
    return f"{us:,.1f}"


def _fmt_pct(pct: Optional[float]) -> str:
    return "-" if pct is None else f"{pct:+.1f}%"


def format_comparison(cmp: Comparison, top_n: int = 15) -> str:
    """The text report: totals, the top_n matched ops by |change|, and unmatched ops.

    Ops found in only one capture are summarised per side (count and summed time) with
    the five longest listed; --csv carries matched ops only.
    """
    lines = []
    total_delta = cmp.candidate_device_us - cmp.baseline_device_us
    lines.append("Device time (sum of ops):")
    lines.append(
        f"  baseline {_fmt_us(cmp.baseline_device_us)} μs, "
        f"candidate {_fmt_us(cmp.candidate_device_us)} μs, "
        f"change {total_delta:+,.1f} μs ({_fmt_pct(cmp.total_delta_pct)})"
    )
    lines.append(
        f"Op-to-op gaps: baseline {_fmt_us(cmp.baseline_gap_us)} μs, "
        f"candidate {_fmt_us(cmp.candidate_gap_us)} μs"
    )
    lines.append(
        f"Ops: {len(cmp.matched)} matched, {len(cmp.baseline_only)} only in baseline, "
        f"{len(cmp.candidate_only)} only in candidate"
    )

    ranked = sorted(cmp.matched, key=lambda d: abs(d.delta_us), reverse=True)[:top_n]
    if ranked:
        lines.append("")
        lines.append(
            f"Largest changes among matched ops (top {len(ranked)} by |change|):"
        )
        header = [
            "Base ID",
            "Cand ID",
            "OP Code",
            "Base μs",
            "Cand μs",
            "Change μs",
            "Change",
            "Config change",
        ]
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
        widths = [
            max(len(header[c]), *(len(r[c]) for r in rows)) for c in range(len(header))
        ]
        lines.append("  ".join(h.ljust(w) for h, w in zip(header, widths)).rstrip())
        for r in rows:
            lines.append("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip())

    for label, df in (
        ("Only in baseline", cmp.baseline_only),
        ("Only in candidate", cmp.candidate_only),
    ):
        if len(df):
            top = df.sort_values(DEVICE_TIME, ascending=False, kind="stable").head(5)
            lines.append("")
            total = _fmt_us(float(df[DEVICE_TIME].sum()))
            lines.append(f"{label}: {len(df)} ops, {total} μs; longest:")
            for _, r in top.iterrows():
                time_us = _fmt_us(float(r[DEVICE_TIME]))
                lines.append(f"  ID {int(r[ID])}  {r[OP_CODE]}  {time_us} μs")
    return "\n".join(lines)


def comparison_to_frame(cmp: Comparison) -> pd.DataFrame:
    """Every matched op, in baseline order, as the --csv table, with its header."""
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


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _finite_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite percentage, got {text!r}")
    return value


def _load(path: str, workdir: str, name: str) -> pd.DataFrame:
    if is_report_csv(path):
        return load_report(path)
    return load_report(report_from_trace(path, workdir, name), merged=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two performance reports op by op (baseline vs candidate)."
    )
    parser.add_argument(
        "baseline", help="Report CSV from tt-perf-report --csv, or a raw profiler trace"
    )
    parser.add_argument(
        "candidate",
        help="Report CSV from tt-perf-report --csv, or a raw profiler trace",
    )
    parser.add_argument(
        "--top",
        type=_positive_int,
        default=15,
        help="Matched ops to list (default: 15)",
    )
    parser.add_argument(
        "--csv", metavar="OUTPUT_FILE", help="Write every matched op's change to a CSV"
    )
    parser.add_argument(
        "--max-regression",
        type=_finite_float,
        metavar="PCT",
        help="Exit with status 1 if total device time grew by more than PCT percent",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="With --max-regression, exit with status 2 if either capture has ops the "
        "other lacks, instead of only warning",
    )
    args = parser.parse_args(argv)

    try:
        with tempfile.TemporaryDirectory() as workdir:
            baseline = _load(args.baseline, workdir, "baseline")
            candidate = _load(args.candidate, workdir, "candidate")
        cmp = compare_reports(baseline, candidate)
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(format_comparison(cmp, top_n=args.top))

    if args.csv:
        comparison_to_frame(cmp).to_csv(args.csv, index=False)

    if args.max_regression is not None:
        unmatched = len(cmp.baseline_only) + len(cmp.candidate_only)
        if unmatched:
            print(
                f"\nwarning: {len(cmp.baseline_only)} ops only in baseline and "
                f"{len(cmp.candidate_only)} only in candidate; the totals compare "
                "different sets of ops.",
                file=sys.stderr,
            )
            if args.strict:
                return 2
        pct = cmp.total_delta_pct
        if pct is None or not math.isfinite(pct):
            # load_report requires a positive, finite baseline, so this is a guard only.
            print("error: total device time change is undefined.", file=sys.stderr)
            return 2
        if pct > args.max_regression:
            print(
                f"\nTotal device time grew {pct:.1f}%, above the "
                f"{args.max_regression:g}% limit.",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
