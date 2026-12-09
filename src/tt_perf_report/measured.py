# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""
Measured figures for any op, and the per-op "Bound By" verdict.

DRAM bytes come from NoC event traces, chip arrival from synchronized clocks;
perf counters and sum zones are columns of the ops CSV already. Everything here
is optional, and a column is filled only when its input is present:
- NoC traces: noc_trace_dev<D>[_<op>]_ID<global call count>[_traceID<n>].json,
  written by `python -m tracy -r --collect-noc-traces` into <profiler dir>/.logs.
- Chip sync: sync_device_info.csv, written by `python -m tracy -r
  --sync-host-device` into the same folder, or SYNCED START [ns] / SYNCED END
  [ns] columns in the ops CSV.

The inputs are untrusted files: a malformed one is skipped with a warning and
costs only the columns it would have filled.
"""

import glob
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tt_perf_report.csv_values import (
    finite_float_column,
    get_numeric_value,
    whole_number,
)

try:  # optional: streams large NoC traces instead of loading each file whole
    import ijson
except ImportError:  # pragma: no cover - depends on the environment
    ijson = None

# Columns annotate_measured adds to the ops dataframe, per device, before merging.
MEAS_DRAM_READ = "MEASURED DRAM READ [B]"
MEAS_DRAM_WRITE = "MEASURED DRAM WRITE [B]"
MEAS_UNATTRIBUTED = "MEASURED UNATTRIBUTED NOC [B]"
MEAS_DRAM_GB_S = "MEASURED DRAM [GB/s]"
MEAS_CB_WAIT = "MEASURED CB WAIT [%]"
XCHIP_LAST_IN = "XCHIP LAST IN"
XCHIP_IN_SPREAD = "XCHIP IN SPREAD [ns]"
XCHIP_LAST_OUT = "XCHIP LAST OUT"
XCHIP_OUT_SPREAD = "XCHIP OUT SPREAD [ns]"
XCHIP_SELF_WAIT = "XCHIP SELF ARRIVAL LEAD [ns]"
XCHIP_SYNC_ERROR = "XCHIP SYNC ERROR [ns]"
XCHIP_COLUMNS = (
    XCHIP_LAST_IN,
    XCHIP_IN_SPREAD,
    XCHIP_LAST_OUT,
    XCHIP_OUT_SPREAD,
    XCHIP_SELF_WAIT,
    XCHIP_SYNC_ERROR,
)

# Set by merge_perf_traces: which input CSV a row came from, and the offset it
# added to that file's device ids. The files a CSV's tracy run wrote name its
# own device ids, so matching them needs the id before the offset.
SOURCE_FILE_COLUMN = "SOURCE FILE INDEX"
DEVICE_OFFSET_COLUMN = "SOURCE DEVICE OFFSET"

NOC_TRACE_GLOB = "noc_trace_dev*.json"
SYNC_FILE_NAME = "sync_device_info.csv"
SYNCED_START = "SYNCED START [ns]"
SYNCED_END = "SYNCED END [ns]"

_READS = {
    "READ",
    "READ_WITH_STATE",
    "READ_WITH_STATE_AND_TRID",
    "READ_DRAM_SHARDED_WITH_STATE",
}
_WRITES = {
    "WRITE_",
    "WRITE_WITH_TRID",
    "WRITE_INLINE",
    "WRITE_WITH_STATE",
    "WRITE_WITH_TRID_WITH_STATE",
}
_SET_STATE = {
    "READ_SET_STATE": "r",
    "READ_DRAM_SHARDED_SET_STATE": "r",
    "WRITE_SET_STATE": "w",
    "WRITE_WITH_TRID_SET_STATE": "w",
}
_TRACE_NAME = re.compile(
    r"^noc_trace_dev(\d+)(?:_.*?)?_ID(\d+)(?:_traceID(\d+))?\.json$"
)
_OPS_CSV_NAME = re.compile(r"^ops_perf_results.*\.csv$")
_TRACE_ID_SHIFT = 32
_DEVICE_ID_BITS = 10
_DEVICE_OP_ID_BITS = 31

# Reading a trace fails with these: a truncated or non-JSON file, bad UTF-8, or
# an event of the wrong shape.
_TRACE_ERRORS = (OSError, ValueError) + ((ijson.JSONError,) if ijson else ())


@dataclass(frozen=True)
class MeasuredSource:
    """Where the measured inputs of one input CSV are."""

    csv_path: str
    noc_folder: Optional[str] = None
    sync_file: Optional[str] = None


@dataclass(frozen=True)
class _RowIds:
    """Per-row ids of the ops frame, None where a cell is not a usable id."""

    sources: List[Optional[int]]
    devices: List[Optional[int]]
    local_devices: List[Optional[int]]
    call_counts: List[Optional[int]]
    trace_ids: List[Optional[int]]
    session_ids: List[Optional[int]]


def find_profiler_logs(csv_path: str) -> Optional[str]:
    """
    The .logs folder of the tracy run that wrote csv_path, or None.

    tracy writes <dir>/reports/<date>/ops_perf_results_<date>.csv and
    <dir>/.logs. The folder two levels up is only tried when the CSV still sits
    in that layout, so a CSV copied into another tree does not pick up an
    unrelated run's logs; <csv dir>/.logs is tried either way.
    """
    here = os.path.dirname(os.path.abspath(csv_path))
    candidates = []
    if (
        _OPS_CSV_NAME.match(os.path.basename(csv_path))
        and os.path.basename(os.path.dirname(here)) == "reports"
    ):
        candidates.append(os.path.join(here, "..", "..", ".logs"))
    candidates.append(os.path.join(here, ".logs"))
    for folder in candidates:
        if os.path.isdir(folder):
            return os.path.normpath(folder)
    return None


def has_noc_traces(folder: str) -> bool:
    pattern = os.path.join(glob.escape(folder), NOC_TRACE_GLOB)
    return next(glob.iglob(pattern), None) is not None


def discover_source(csv_path: str, noc_folder=None, sync_file=None) -> MeasuredSource:
    """csv_path's inputs: the ones given, else those in its tracy run's .logs folder."""
    logs = find_profiler_logs(csv_path)
    if logs:
        if noc_folder is None and has_noc_traces(logs):
            noc_folder = logs
        if sync_file is None and os.path.isfile(os.path.join(logs, SYNC_FILE_NAME)):
            sync_file = os.path.join(logs, SYNC_FILE_NAME)
    return MeasuredSource(csv_path, noc_folder, sync_file)


def index_noc_traces(folder: str) -> Dict[Tuple[int, int], Dict[Optional[int], str]]:
    """
    The trace files in folder by (device, global call count), then by the
    trace suffix (None for an untraced program). Only file names are read.
    """
    index = defaultdict(dict)
    for path in glob.iglob(os.path.join(glob.escape(folder), NOC_TRACE_GLOB)):
        match = _TRACE_NAME.match(os.path.basename(path))
        if not match:
            continue
        trace = int(match.group(3)) if match.group(3) else None
        index[(int(match.group(1)), int(match.group(2)))][trace] = path
    return dict(index)


def match_noc_trace(
    candidates: Optional[Dict[Optional[int], str]],
    trace_id: Optional[int],
    session_id: Optional[int],
) -> Optional[str]:
    """
    The trace file of one ops-CSV row among its (device, call count) files.

    A traced program writes one file per replay, suffixed with
    (trace id << 32) | replay counter, and the counter is the row's METAL TRACE
    REPLAY SESSION ID. So a row with both ids takes its own replay's file. A
    row with a trace id but no session id takes its trace's file only when
    there is exactly one; an untraced row takes the file without a suffix.
    """
    if not candidates:
        return None
    if trace_id is None:
        return candidates.get(None)
    if session_id is not None:
        return candidates.get((trace_id << _TRACE_ID_SHIFT) | session_id)
    replays = [
        path
        for key, path in candidates.items()
        if key is not None and key >> _TRACE_ID_SHIFT == trace_id
    ]
    if len(replays) == 1:
        return replays[0]
    return candidates.get(None) if not replays else None


def _trace_events(f):
    """The events of an open trace file, streamed when ijson is installed."""
    if ijson is None:
        events = json.load(f)
        if not isinstance(events, list):
            raise ValueError("top level is not a list of events")
        yield from events
        return
    first = f.read(64).lstrip()[:1]
    if first != b"[":
        raise ValueError("top level is not a list of events")
    f.seek(0)
    yield from ijson.items(f, "item", use_float=True)


def _endpoint_x(event):
    x = whole_number(event["dx"])
    if x is None:
        raise ValueError(f"dx {event['dx']!r} is not a coordinate")
    return x


def dram_bytes_from_noc_trace(path: str, dram_x) -> Dict[str, int]:
    """
    DRAM read/write bytes of one program's NoC trace: transfers whose remote
    endpoint is a DRAM endpoint. A transfer that carries no coordinates
    (with-state) takes those of the last set-state on its core, RISC and NoC.

    Raises ValueError (or OSError) for a file that is not a well-formed trace,
    so that the caller can skip it rather than report partial counts.
    """
    out = {"r": 0, "w": 0, "unattributed": 0}
    state = {}
    with open(path, "rb") as f:
        for event in _trace_events(f):
            if not isinstance(event, dict):
                raise ValueError("an event is not an object")
            kind = event.get("type")
            if kind is None:
                continue
            source = (
                event.get("sx"),
                event.get("sy"),
                event.get("proc"),
                event.get("noc"),
            )
            if not all(isinstance(v, (str, int, float, type(None))) for v in source):
                raise ValueError("an event's source is not a coordinate")
            if kind in _SET_STATE:
                if "dx" in event:
                    state[(source, _SET_STATE[kind])] = _endpoint_x(event)
                continue
            if kind in _READS:
                direction = "r"
            elif kind in _WRITES:
                direction = "w"
            else:
                continue
            num_bytes = whole_number(event.get("num_bytes", 0))
            if num_bytes is None or num_bytes < 0:
                raise ValueError(
                    f"num_bytes {event.get('num_bytes')!r} is not a byte count"
                )
            x = _endpoint_x(event) if "dx" in event else state.get((source, direction))
            if x is None:
                out["unattributed"] += num_bytes
            elif x in dram_x:
                out[direction] += num_bytes
    return out


def load_sync_file(path: str) -> Dict[int, list]:
    """
    sync_device_info.csv: besides the host-sync rows, one
    '<device>,,,...,<scale>,<shift>' row per device and device sync (one at
    device open, one at close), mapping the device's cycles onto the root
    device's: t_root = t * scale + shift. Returns every fit per device, in file
    order.
    """
    maps = defaultdict(list)
    with open(path) as f:
        for line in f:
            fields = [x.strip() for x in line.split(",")]
            if len(fields) < 4 or not fields[0].isdigit() or any(fields[1:-2]):
                continue
            try:
                fit = (float(fields[-2]), float(fields[-1]))
            except ValueError:
                continue
            if all(np.isfinite(fit)) and fit[0] > 0:
                maps[int(fields[0])].append(fit)
    return dict(maps)


def _base_op_id(global_call_count: int) -> int:
    return (global_call_count & ((1 << _DEVICE_OP_ID_BITS) - 1)) >> _DEVICE_ID_BITS


def _ids(values: np.ndarray) -> List[Optional[int]]:
    """Whole, non-negative values as ints, else None (csv_values.get_int's rule)."""
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(values) & (values >= 0) & (values % 1 == 0)
    return [int(v) if ok else None for v, ok in zip(values.tolist(), usable.tolist())]


def _optional(values) -> list:
    """A float array as a list with None for NaN, for an object column."""
    return [None if v != v else v for v in np.asarray(values, dtype="float64").tolist()]


def _cycles_per_ns(fw_start, fw_end, fw_ns) -> Optional[float]:
    """The device clock in cycles/ns from the rows' FW spans, or None without one."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratios = (fw_end - fw_start) / fw_ns
        usable = np.isfinite(ratios) & (fw_ns > 0) & (ratios > 0)
    return float(np.median(ratios[usable])) if usable.any() else None


def _relative(path: str, csv_path: str) -> str:
    return os.path.relpath(path, os.path.dirname(os.path.abspath(csv_path)))


def annotate_measured(
    df: pd.DataFrame,
    sources: Sequence[MeasuredSource],
    dram_noc0_x,
    duration_ns: np.ndarray,
    wanted: Optional[np.ndarray] = None,
    warn: Callable[[str], None] = print,
) -> Dict[str, list]:
    """
    Adds the measured columns to df in place and returns the inputs used.

    It runs per device, before devices are merged, so that every rate is over
    the row's own duration. sources holds one entry per input CSV, indexed by
    the rows' SOURCE_FILE_COLUMN (every row is source 0 without it).
    duration_ns is each row's device kernel duration, NaN where it is not
    valid. NoC traces are parsed only for the rows wanted marks.
    """
    n = len(df)
    inputs = {
        "noc_traces": [],
        "chip_sync": [],
        "perf_counters": [
            c for c in PERF_COUNTER_COLUMNS if c in df.columns and df[c].notna().any()
        ],
        "sum_zones": [c for c in CB_WAITS if c in df.columns and df[c].notna().any()],
    }
    if n == 0:
        return inputs
    with np.errstate(invalid="ignore"):
        duration_ns = np.where(duration_ns > 0, duration_ns, np.nan)
    offsets = np.nan_to_num(finite_float_column(df, DEVICE_OFFSET_COLUMN))
    global_devices = finite_float_column(df, "DEVICE ID")
    wanted = (
        np.ones(n, dtype=bool) if wanted is None else np.asarray(wanted, dtype=bool)
    )

    ids = _RowIds(
        sources=(
            _ids(finite_float_column(df, SOURCE_FILE_COLUMN))
            if SOURCE_FILE_COLUMN in df.columns
            else [0] * n
        ),
        devices=_ids(global_devices),
        local_devices=_ids(global_devices - offsets),
        call_counts=_ids(finite_float_column(df, "GLOBAL CALL COUNT")),
        trace_ids=_ids(finite_float_column(df, "METAL TRACE ID")),
        session_ids=_ids(finite_float_column(df, "METAL TRACE REPLAY SESSION ID")),
    )
    _annotate_noc_traces(
        df, sources, dram_noc0_x, duration_ns, wanted, ids, inputs, warn
    )

    cb_columns = [c for c in CB_WAITS if c in df.columns]
    if cb_columns:
        waits = np.stack([finite_float_column(df, c) for c in cb_columns])
        cores = finite_float_column(df, "CORE COUNT")
        with np.errstate(invalid="ignore", divide="ignore"):
            total = np.where(
                np.isnan(waits).all(axis=0), np.nan, np.nansum(waits, axis=0)
            )
            share = np.minimum(100.0, total / (duration_ns * cores) * 100)
            share[~(cores > 0)] = np.nan
        df[MEAS_CB_WAIT] = _optional(share)

    _annotate_chip_sync(df, sources, ids, inputs, warn)
    return inputs


def _annotate_noc_traces(
    df, sources, dram_noc0_x, duration_ns, wanted, ids, inputs, warn
):
    """The measured DRAM columns, from each source's NoC traces."""
    if not any(source.noc_folder for source in sources):
        return
    if not dram_noc0_x:
        warn(
            "NoC traces ignored: the DRAM endpoints of this architecture are not known."
        )
        return
    n = len(df)
    reads, writes, unattributed = [None] * n, [None] * n, [None] * n
    found = False
    for index, source in enumerate(sources):
        if not source.noc_folder:
            continue
        traces = index_noc_traces(source.noc_folder)
        if not traces:
            continue
        paths = {}
        for i, (s, device, gcc, trace, session, keep) in enumerate(
            zip(
                ids.sources,
                ids.local_devices,
                ids.call_counts,
                ids.trace_ids,
                ids.session_ids,
                wanted,
            )
        ):
            if s != index or not keep or device is None or gcc is None:
                continue
            path = match_noc_trace(traces.get((device, gcc)), trace, session)
            if path:
                paths[i] = path
        parsed, malformed = {}, []
        for path in set(paths.values()):
            try:
                parsed[path] = dram_bytes_from_noc_trace(path, dram_noc0_x)
            except _TRACE_ERRORS as exc:
                malformed.append(f"{os.path.basename(path)} ({exc})")
        if malformed:
            warn(
                f"Skipped {len(malformed)} malformed NoC trace(s) in {source.noc_folder}, "
                f"e.g. {sorted(malformed)[0]}"
            )
        for i, path in paths.items():
            counts = parsed.get(path)
            if counts is not None:
                reads[i], writes[i] = counts["r"], counts["w"]
                unattributed[i] = counts["unattributed"]
        found = True
        inputs["noc_traces"].append(
            {
                "csv": os.path.basename(source.csv_path),
                "path": _relative(source.noc_folder, source.csv_path),
                "programs": len(parsed),
            }
        )
    if not found:
        return
    df[MEAS_DRAM_READ] = reads
    df[MEAS_DRAM_WRITE] = writes
    df[MEAS_UNATTRIBUTED] = unattributed
    total = np.array(
        [np.nan if r is None else r + w for r, w in zip(reads, writes)], dtype="float64"
    )
    with np.errstate(invalid="ignore"):
        df[MEAS_DRAM_GB_S] = _optional(total / duration_ns)  # bytes/ns = GB/s


def _annotate_chip_sync(df, sources, ids, inputs, warn):
    """The chip arrival columns, on one clock per source."""
    synced = SYNCED_START in df.columns and SYNCED_END in df.columns
    n = len(df)
    starts = ends = None
    errors = [None] * n
    maps_by_source = {}
    if synced:
        starts = finite_float_column(df, SYNCED_START)
        ends = finite_float_column(df, SYNCED_END)
        inputs["chip_sync"].append({"columns": [SYNCED_START, SYNCED_END]})
    else:
        fw_start = finite_float_column(df, "DEVICE FW START CYCLE")
        fw_end = finite_float_column(df, "DEVICE FW END CYCLE")
        fw_ns = finite_float_column(df, "DEVICE FW DURATION [ns]")
        source_array = np.array([-1 if s is None else s for s in ids.sources])
        starts, ends = np.full(n, np.nan), np.full(n, np.nan)
        for index, source in enumerate(sources):
            if not source.sync_file:
                continue
            try:
                maps = load_sync_file(source.sync_file)
            except (OSError, ValueError) as exc:
                warn(f"Chip sync file {source.sync_file} skipped: {exc}")
                continue
            if not maps:
                continue
            rows = source_array == index
            cycles_per_ns = _cycles_per_ns(fw_start[rows], fw_end[rows], fw_ns[rows])
            if cycles_per_ns is None:
                # Converting cycles to ns needs the clock; a guess would scale
                # every spread and sync error by how far off it was.
                warn(
                    f"Chip sync file {source.sync_file} skipped: no FW span in "
                    f"{os.path.basename(source.csv_path)} gives the device clock."
                )
                continue
            maps_by_source[index] = maps
            for i in np.flatnonzero(rows):
                fits = maps.get(ids.local_devices[i])
                start, end = fw_start[i], fw_end[i]
                if not fits or np.isnan(start) or np.isnan(end):
                    continue
                # the last fit places the op; the first and last fits disagree
                # by about their error where it ran
                scale, shift = fits[-1]
                starts[i] = (start * scale + shift) / cycles_per_ns
                ends[i] = (end * scale + shift) / cycles_per_ns
                if len(fits) > 1:
                    first_scale, first_shift = fits[0]
                    errors[i] = (
                        abs(start * (scale - first_scale) + shift - first_shift)
                        / cycles_per_ns
                    )
            inputs["chip_sync"].append(
                {
                    "csv": os.path.basename(source.csv_path),
                    "path": _relative(source.sync_file, source.csv_path),
                    "devices": len(maps),
                }
            )
        if not maps_by_source:
            return

    groups = defaultdict(dict)
    for i, (s, device, gcc, trace, session, start, end) in enumerate(
        zip(
            ids.sources,
            ids.devices,
            ids.call_counts,
            ids.trace_ids,
            ids.session_ids,
            starts,
            ends,
        )
    ):
        if device is None or gcc is None or start != start or end != end:
            continue
        # Clocks are only comparable within one input's run.
        groups[(s, _base_op_id(gcc), trace, session)][device] = i

    columns = {c: [None] * n for c in XCHIP_COLUMNS}
    for members in groups.values():
        if len(members) < 2:
            continue
        first_in = min(starts[i] for i in members.values())
        first_out = min(ends[i] for i in members.values())
        last_in = max(members, key=lambda d: starts[members[d]])
        last_out = max(members, key=lambda d: ends[members[d]])
        member_errors = [errors[i] for i in members.values()]
        # The largest sync error of the chips compared bounds the comparison;
        # it is unknown when any of them is.
        sync_error = None if None in member_errors else max(member_errors)
        for device, i in members.items():
            columns[XCHIP_LAST_IN][i] = last_in
            columns[XCHIP_IN_SPREAD][i] = starts[members[last_in]] - first_in
            columns[XCHIP_LAST_OUT][i] = last_out
            columns[XCHIP_OUT_SPREAD][i] = ends[members[last_out]] - first_out
            columns[XCHIP_SELF_WAIT][i] = starts[members[last_in]] - starts[i]
            columns[XCHIP_SYNC_ERROR][i] = sync_error
    for column, values in columns.items():
        df[column] = pd.Series(values, index=df.index, dtype=object)


# ---------------------------------------------------------------- verdict

# Perf-counter columns (process_ops_logs, from --profiler-capture-perf-counters):
# mean over the cores that ran a compute kernel. Data-movement-only cores have
# no counters.
FPU_UTIL = "FPU Util Avg (%)"
SFPU_UTIL = "SFPU Util Avg (%)"
MATH_UTIL = "MATH Util Avg (%)"
PACK_UTIL = "Packer Utilization Avg (%)"
UNPACK_WAIT = "Math Waiting on Unpack (T1) Avg (%)"
STALLS = (
    "Thread 0 Stall Rate Avg (%)",
    "Thread 1 Stall Rate Avg (%)",
    "Thread 2 Stall Rate Avg (%)",
)
PERF_COUNTER_COLUMNS = (FPU_UTIL, SFPU_UTIL, MATH_UTIL, PACK_UTIL, UNPACK_WAIT, *STALLS)
# Sum zones (--enable-sum-profiling): compute-side CB waits summed over cores
CB_WAITS = ("DEVICE COMPUTE CB WAIT FRONT [ns]", "DEVICE COMPUTE CB RESERVE BACK [ns]")

# The counter figures of an op, by the key counter_values and bound_by use, and
# the report column each is written to.
COUNTER_HEADERS = (
    ("fpu", "FPU Util"),
    ("sfpu", "SFPU Util"),
    ("math", "Math Util"),
    ("pack", "Packer Util"),
    ("unpack_wait", "Unpack Wait"),
    ("stall", "Thread Stall"),
    ("cb_wait", "CB Wait"),
)

# Utilization from which DRAM or math explains an op's duration; also the Bound
# column's threshold.
BOUND_THRESHOLD_PCT = 65.0
WAIT_CHIP_MIN_NS = 2000.0
WAIT_CHIP_SHARE = 0.2
CB_WAIT_SHARE_PCT = 30.0
# Measured DRAM bytes further than this from the modelled bytes flag the model.
DRAM_MODEL_MISMATCH = 0.2


def counter_values(row) -> Dict[str, Optional[float]]:
    """The op's counter figures by COUNTER_HEADERS key; None where not captured."""
    stalls = [v for v in (get_numeric_value(row, c) for c in STALLS) if v is not None]
    return {
        "fpu": get_numeric_value(row, FPU_UTIL),
        "sfpu": get_numeric_value(row, SFPU_UTIL),
        "math": get_numeric_value(row, MATH_UTIL),
        "pack": get_numeric_value(row, PACK_UTIL),
        "unpack_wait": get_numeric_value(row, UNPACK_WAIT),
        "stall": max(stalls) if stalls else None,
        "cb_wait": get_numeric_value(row, MEAS_CB_WAIT),
    }


def bound_by(
    device,
    duration_ns,
    gap_ns,
    dram_pct,
    counters,
    last_in,
    self_lead_ns,
    declared_bound="",
    sync_error_ns=None,
) -> str:
    """
    One-line verdict for an op: the measured figures first, in order DRAM,
    math, waiting on another chip, waiting on a CB and dispatch, and the
    modelled roofline only when none of them explains the op.

    An unknown sync error adds no margin to the chip-wait test.
    """
    if dram_pct is not None and dram_pct >= BOUND_THRESHOLD_PCT:
        return f"DRAM ({dram_pct:.0f}% of peak)"
    math_util = max(
        (
            counters.get(k)
            for k in ("math", "fpu", "sfpu")
            if counters.get(k) is not None
        ),
        default=None,
    )
    if math_util is not None and math_util >= BOUND_THRESHOLD_PCT:
        return f"math ({math_util:.0f}% util)"
    if (
        last_in is not None
        and device is not None
        and last_in != device
        and self_lead_ns is not None
        and duration_ns
        and self_lead_ns
        >= max(
            WAIT_CHIP_MIN_NS, WAIT_CHIP_SHARE * duration_ns, 2 * (sync_error_ns or 0.0)
        )
    ):
        return f"waiting on chip {int(last_in)} ({self_lead_ns / 1000:.1f} μs)"
    cb_wait = counters.get("cb_wait")
    if cb_wait is not None and cb_wait >= CB_WAIT_SHARE_PCT:
        return f"waiting on CB ({cb_wait:.0f}% of compute time)"
    if gap_ns is not None and duration_ns and gap_ns > duration_ns:
        return f"dispatch (gap {gap_ns / 1000:.1f} μs > op {duration_ns / 1000:.1f} μs)"
    if declared_bound:
        return f"{declared_bound} (modelled roofline)"
    return "unexplained"
