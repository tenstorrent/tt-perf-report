#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import csv
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from tt_perf_report import measured, perf_report
from tt_perf_report.perf_report import (
    Cell,
    analyze_measured,
    ArchitectureSpec,
    generate_perf_report,
    report_csv_column_labels as CSV_COLUMN,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
# One Matmul (GLOBAL CALL COUNT 1024 + device) then one ReduceScatter (2048 + device) on 8 devices.
CCL_FIXTURE = os.path.join(DATA_DIR, "bh_8xp150_deepseek_v3_d_p.csv")
MATMUL_GCC = 1024
REDUCE_SCATTER_GCC = 2048
BLACKHOLE = ArchitectureSpec.from_name("blackhole")

pytestmark = pytest.mark.usefixtures("reset_classification_cache")


@pytest.fixture(params=["ijson", "json"])
def trace_reader(request, monkeypatch):
    """Run a test with streamed NoC-trace parsing and again with the json fallback."""
    if request.param == "ijson":
        pytest.importorskip("ijson")
    else:
        monkeypatch.setattr(measured, "ijson", None)
    return request.param


def _fixture_frame():
    return pd.read_csv(CCL_FIXTURE)


def _tracy_layout(root, frame=None):
    """The folder layout `python -m tracy -r -o DIR` writes: DIR/reports/<date>/ops_perf_results_*.csv, DIR/.logs."""
    report_dir = root / "reports" / "2026_11_07_00_00_00"
    report_dir.mkdir(parents=True)
    csv_path = report_dir / "ops_perf_results_2026_11_07_00_00_00.csv"
    (frame if frame is not None else _fixture_frame()).to_csv(csv_path, index=False)
    logs = root / ".logs"
    logs.mkdir()
    return csv_path, logs


def _write_noc_trace(
    logs, device, global_call_count, events, op="MatmulDeviceOperation", trace=None
):
    suffix = f"_traceID{trace}" if trace is not None else ""
    path = logs / f"noc_trace_dev{device}_{op}_ID{global_call_count}{suffix}.json"
    path.write_text(events if isinstance(events, str) else json.dumps(events))
    return path


def _values(series):
    return [None if pd.isna(v) else v for v in series]


def _dram_read(num_bytes):
    return [{"type": "READ", "dx": 0, "dy": 1, "num_bytes": num_bytes}]


def _report_kwargs(**overrides):
    kwargs = dict(
        start_signpost=None,
        end_signpost=None,
        ignore_signposts=True,
        print_signposts=False,
        min_percentage=0,
        id_range=None,
        arch=None,
        no_advice=True,
        tracing_mode=False,
        raw_op_codes=False,
        no_host_ops=False,
        no_summary=True,
        group_by=None,
        classic_colors=False,
        summary_file=None,
        no_stacked_report=True,
        no_stack_by_in0=True,
        stacked_csv=None,
        no_merge_devices=True,
    )
    kwargs.update(overrides)
    return kwargs


def _run(csv_paths, tmp_path, capsys=None, **kwargs):
    if not isinstance(csv_paths, list):
        csv_paths = [csv_paths]
    out = tmp_path / "report.csv"
    out_json = tmp_path / "report.json"
    generate_perf_report(
        csv_files=[str(p) for p in csv_paths],
        csv_output_file=str(out),
        json_output_file=str(out_json),
        **_report_kwargs(**kwargs),
    )
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, json.loads(out_json.read_text())


def _by_call_count(rows, base):
    return [
        r for r in rows if r["Global Call Count"] in {str(base + d) for d in range(8)}
    ]


def _fw_starts(frame, base):
    calls = frame[frame["GLOBAL CALL COUNT"] == base + frame["DEVICE ID"]]
    return dict(
        zip(calls["DEVICE ID"].astype(int), calls["DEVICE FW START CYCLE"].astype(int))
    )


# ---------------------------------------------------------------- NoC traces


def test_noc_trace_dram_bytes_with_state_and_l1(tmp_path, trace_reader):
    core = {"sx": 1, "sy": 2, "proc": "NCRISC", "noc": "NOC_0"}
    events = [
        {"type": "READ", "dx": 0, "dy": 3, "num_bytes": 16384, **core},
        {"type": "READ_SET_STATE", "dx": 9, "dy": 5, "num_bytes": 0, **core},
        {"type": "READ_WITH_STATE", "num_bytes": 8192, **core},
        {"type": "READ_WITH_STATE", "num_bytes": 64, **core, "sx": 2},
        {
            "type": "WRITE_",
            "dx": 3,
            "dy": 3,
            "num_bytes": 2048,
            **core,
            "proc": "BRISC",
        },
        {
            "type": "WRITE_",
            "dx": 9,
            "dy": 1,
            "num_bytes": 4096,
            **core,
            "proc": "BRISC",
        },
    ]
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(events))

    assert measured.dram_bytes_from_noc_trace(str(path), {0, 9}) == {
        "r": 24576,
        "w": 4096,
        "unattributed": 64,
    }


MALFORMED_TRACES = {
    "truncated": '[{"type": "READ", "dx": 0, "num_bytes": 64}, {"type": "RE',
    "not json": "not a trace",
    "object top level": json.dumps({"type": "READ", "dx": 0, "num_bytes": 64}),
    "list-valued dx": json.dumps([{"type": "READ", "dx": [0], "num_bytes": 64}]),
    "text num_bytes": json.dumps([{"type": "READ", "dx": 0, "num_bytes": "lots"}]),
    "infinite num_bytes": '[{"type": "READ", "dx": 0, "num_bytes": 1e999}]',
    "negative num_bytes": json.dumps([{"type": "READ", "dx": 0, "num_bytes": -1}]),
    "event not an object": json.dumps(["READ"]),
}


@pytest.mark.parametrize(
    "content", MALFORMED_TRACES.values(), ids=MALFORMED_TRACES.keys()
)
def test_malformed_trace_is_rejected(tmp_path, trace_reader, content):
    path = tmp_path / "trace.json"
    path.write_text(content)

    with pytest.raises(measured._TRACE_ERRORS):
        measured.dram_bytes_from_noc_trace(str(path), {0, 9})


@pytest.mark.profiler_logs
@pytest.mark.parametrize(
    "content", MALFORMED_TRACES.values(), ids=MALFORMED_TRACES.keys()
)
def test_malformed_trace_is_skipped_with_a_warning(
    tmp_path, capsys, trace_reader, content
):
    csv_path, logs = _tracy_layout(tmp_path)
    _write_noc_trace(logs, 0, MATMUL_GCC, content)
    _write_noc_trace(logs, 1, MATMUL_GCC + 1, _dram_read(1000))

    rows, report = _run(csv_path, tmp_path)

    assert "Skipped 1 malformed NoC trace(s)" in capsys.readouterr().out
    matmul = {r["Device"]: r for r in _by_call_count(rows, MATMUL_GCC)}
    assert matmul["0"][CSV_COLUMN["Measured DRAM Bytes"]] == ""
    assert matmul["1"][CSV_COLUMN["Measured DRAM Bytes"]] == "1000"
    assert report["inputs"]["noc_traces"][0]["programs"] == 1


def _traced_frame():
    # (global call count, trace id, replay session id) for one device
    rows = [
        (1024, 5, 1),  # its own replay
        (1024, 5, 2),  # its own replay
        (1024, 5, None),  # trace 5 has two replays: ambiguous
        (2048, 6, None),  # trace 6 has one file
        (3072, None, None),  # untraced
        (4096, None, None),  # no file
    ]
    return pd.DataFrame(
        {
            "DEVICE ID": [0] * len(rows),
            "GLOBAL CALL COUNT": [r[0] for r in rows],
            "METAL TRACE ID": [r[1] for r in rows],
            "METAL TRACE REPLAY SESSION ID": [r[2] for r in rows],
            "DEVICE KERNEL DURATION [ns]": [1000.0] * len(rows),
        }
    )


def test_traced_rows_match_their_own_replay(tmp_path):
    _write_noc_trace(tmp_path, 0, 1024, _dram_read(100), trace=(5 << 32) | 1)
    _write_noc_trace(tmp_path, 0, 1024, _dram_read(200), trace=(5 << 32) | 2)
    _write_noc_trace(tmp_path, 0, 2048, _dram_read(300), trace=(6 << 32) | 1)
    _write_noc_trace(tmp_path, 0, 3072, _dram_read(400))
    df = _traced_frame()

    inputs = measured.annotate_measured(
        df,
        [measured.MeasuredSource("ops.csv", noc_folder=str(tmp_path))],
        {0},
        df["DEVICE KERNEL DURATION [ns]"].to_numpy(),
    )

    assert _values(df[measured.MEAS_DRAM_READ]) == [100, 200, None, 300, 400, None]
    assert _values(df[measured.MEAS_DRAM_GB_S]) == [0.1, 0.2, None, 0.3, 0.4, None]
    assert inputs["noc_traces"][0]["programs"] == 4


def test_match_noc_trace_falls_back_to_the_untraced_file():
    candidates = {None: "plain.json"}
    assert measured.match_noc_trace(candidates, 7, None) == "plain.json"
    assert measured.match_noc_trace(candidates, 7, 1) is None
    assert measured.match_noc_trace({(7 << 32) | 1: "replay.json"}, None, None) is None
    assert measured.match_noc_trace(None, None, None) is None


def test_only_trace_files_of_reported_rows_are_parsed(tmp_path, mocker):
    df = _traced_frame()
    # a broken file no row names is never opened
    _write_noc_trace(tmp_path, 3, 1024, "not a trace")
    _write_noc_trace(tmp_path, 0, 3072, _dram_read(400))
    _write_noc_trace(tmp_path, 0, 2048, _dram_read(300), trace=(6 << 32) | 1)
    parse = mocker.spy(measured, "dram_bytes_from_noc_trace")
    warnings = []

    measured.annotate_measured(
        df,
        [measured.MeasuredSource("ops.csv", noc_folder=str(tmp_path))],
        {0},
        df["DEVICE KERNEL DURATION [ns]"].to_numpy(),
        wanted=np.array([True, True, True, False, True, True]),
        warn=warnings.append,
    )

    assert [os.path.basename(c.args[0]) for c in parse.call_args_list] == [
        "noc_trace_dev0_MatmulDeviceOperation_ID3072.json"
    ]
    assert warnings == []


def test_unknown_dram_endpoints_skip_the_traces(tmp_path):
    _write_noc_trace(tmp_path, 0, 3072, _dram_read(400))
    df = _traced_frame()
    warnings = []

    inputs = measured.annotate_measured(
        df,
        [measured.MeasuredSource("ops.csv", noc_folder=str(tmp_path))],
        frozenset(),
        df["DEVICE KERNEL DURATION [ns]"].to_numpy(),
        warn=warnings.append,
    )

    assert measured.MEAS_DRAM_READ not in df.columns
    assert inputs["noc_traces"] == []
    assert warnings == [
        "NoC traces ignored: the DRAM endpoints of this architecture are not known."
    ]


def test_dram_endpoints_come_from_the_architecture():
    assert ArchitectureSpec.from_name("wormhole_b0").dram_noc0_x == {0, 5}
    assert ArchitectureSpec.from_name("p150b").dram_noc0_x == {0, 9}
    assert ArchitectureSpec.from_name("blackhole_p100").dram_noc0_x == {0, 9}
    assert ArchitectureSpec.from_name("n1").dram_noc0_x == frozenset()


def test_non_finite_ids_and_counters_omit_only_their_figures():
    df = pd.DataFrame(
        {
            "DEVICE ID": [np.inf, 0, 1],
            "GLOBAL CALL COUNT": [1024, np.inf, 1025],
            "SYNCED START [ns]": [0.0, 0.0, 10.0],
            "SYNCED END [ns]": [100.0, 100.0, 110.0],
            measured.FPU_UTIL: [np.inf, 50.0, "n/a"],
        }
    )

    measured.annotate_measured(
        df, [measured.MeasuredSource("ops.csv")], {0}, np.full(3, 100.0)
    )

    assert df[measured.XCHIP_LAST_IN].tolist() == [None, None, None]
    assert [measured.counter_values(row)["fpu"] for _, row in df.iterrows()] == [
        None,
        50.0,
        None,
    ]


# ---------------------------------------------------------------- end to end


def _write_sync_file(logs, starts, delays, disagree_cycles=20):
    with open(logs / "sync_device_info.csv", "w") as f:
        for device, start in starts.items():
            shift = starts[0] - start + delays.get(device, 0)
            f.write(
                f"{device:5},    1,    2, 97888290008, 33720, 11240.15, 33720, 63058, 1007.8, 3.5, 0.33, 63058,1.0,0\n"
            )
            # the device sync at open and the one at close
            f.write(
                f"{device:5},,,,,,,,,,,,{1.0:20.15f},{shift - disagree_cycles:20}\n"
            )
            f.write(f"{device:5},,,,,,,,,,,,{1.0:20.15f},{shift:20}\n")


@pytest.mark.profiler_logs
def test_measured_dram_and_chip_arrival_from_tracy_logs(tmp_path):
    csv_path, logs = _tracy_layout(tmp_path)
    # device 0's matmul (93,591 ns) reads 46,795,500 bytes from DRAM: 500 GB/s
    _write_noc_trace(logs, 0, MATMUL_GCC, _dram_read(46_795_500))
    # put every device on device 0's clock at the matmul start, then delay device 3 by 10 μs (13,500 cycles);
    # the two fits disagree by 20 cycles (about 0.015 μs)
    _write_sync_file(logs, _fw_starts(_fixture_frame(), MATMUL_GCC), {3: 13_500})

    rows, report = _run(csv_path, tmp_path)

    assert report["schema"] == "tt-perf-report/ops/v1"
    assert report["inputs"]["noc_traces"] == [
        {"csv": csv_path.name, "path": os.path.join("..", "..", ".logs"), "programs": 1}
    ]
    assert report["inputs"]["chip_sync"] == [
        {
            "csv": csv_path.name,
            "path": os.path.join("..", "..", ".logs", "sync_device_info.csv"),
            "devices": 8,
        }
    ]
    matmul = _by_call_count(rows, MATMUL_GCC)
    assert len(matmul) == 8
    dev0 = next(r for r in matmul if r["Device"] == "0")
    assert float(dev0[CSV_COLUMN["Measured DRAM"]]) == pytest.approx(500, rel=1e-3)
    assert float(dev0[CSV_COLUMN["Measured DRAM %"]]) == pytest.approx(
        500 / 512 * 100, rel=1e-3
    )
    assert dev0["Bound By"] == "DRAM (98% of peak)"
    assert [r["Last Chip In"] for r in matmul] == ["3"] * 8
    assert float(dev0[CSV_COLUMN["Arrival Spread"]]) == pytest.approx(10, abs=0.05)
    assert float(dev0[CSV_COLUMN["Chip Sync Error"]]) == pytest.approx(
        20 / 1350, abs=0.005
    )
    lead = {r["Device"]: float(r[CSV_COLUMN["Self Arrival Lead"]]) for r in matmul}
    assert lead.pop("3") == pytest.approx(0)
    assert all(v == pytest.approx(10, abs=0.05) for v in lead.values())


@pytest.mark.profiler_logs
def test_single_device_sync_leaves_the_sync_error_blank(tmp_path):
    csv_path, logs = _tracy_layout(tmp_path)
    starts = _fw_starts(_fixture_frame(), MATMUL_GCC)
    with open(logs / "sync_device_info.csv", "w") as f:
        for device, start in starts.items():
            f.write(f"{device:5},,,,,,,,,,,,{1.0:20.15f},{starts[0] - start:20}\n")

    rows, _ = _run(csv_path, tmp_path)

    matmul = _by_call_count(rows, MATMUL_GCC)
    assert all(r["Last Chip In"] != "" for r in matmul)
    assert all(r[CSV_COLUMN["Chip Sync Error"]] == "" for r in matmul)


@pytest.mark.profiler_logs
def test_short_fw_spans_still_give_the_clock(tmp_path):
    frame = _fixture_frame()
    # FW spans of 900 ns at 1.35 cycles/ns
    frame["DEVICE FW DURATION [ns]"] = 900
    frame["DEVICE FW END CYCLE"] = frame["DEVICE FW START CYCLE"] + 1215
    csv_path, logs = _tracy_layout(tmp_path, frame)
    _write_sync_file(logs, _fw_starts(frame, MATMUL_GCC), {3: 13_500})

    rows, _ = _run(csv_path, tmp_path)

    dev0 = next(r for r in _by_call_count(rows, MATMUL_GCC) if r["Device"] == "0")
    assert float(dev0[CSV_COLUMN["Arrival Spread"]]) == pytest.approx(10, abs=0.05)


@pytest.mark.profiler_logs
def test_without_a_device_clock_chip_columns_stay_blank(tmp_path, capsys):
    frame = _fixture_frame()
    frame["DEVICE FW DURATION [ns]"] = np.nan
    csv_path, logs = _tracy_layout(tmp_path, frame)
    _write_sync_file(logs, _fw_starts(frame, MATMUL_GCC), {3: 13_500})

    rows, report = _run(csv_path, tmp_path)

    assert "no FW span" in capsys.readouterr().out
    assert report["inputs"]["chip_sync"] == []
    assert all(r["Last Chip In"] == "" for r in rows)


def _synced_frame(matmul_delays, reduce_scatter_delays):
    """The fixture with SYNCED START/END [ns] columns: each op starts at its own base time plus a per-device delay."""
    frame = _fixture_frame()
    base_ns = (frame["GLOBAL CALL COUNT"] // 1024) * 10_000_000
    delays = {
        MATMUL_GCC // 1024: matmul_delays,
        REDUCE_SCATTER_GCC // 1024: reduce_scatter_delays,
    }
    delay_ns = [
        delays.get(gcc // 1024, {}).get(device, 0)
        for gcc, device in zip(frame["GLOBAL CALL COUNT"], frame["DEVICE ID"])
    ]
    frame["SYNCED START [ns]"] = base_ns + delay_ns
    frame["SYNCED END [ns]"] = (
        frame["SYNCED START [ns]"] + frame["DEVICE KERNEL DURATION [ns]"]
    )
    return frame


@pytest.mark.profiler_logs
def test_default_device_merge_keeps_one_devices_measured_figures(tmp_path):
    frame = _synced_frame({3: 30_000}, {6: 100_000})
    csv_path, logs = _tracy_layout(tmp_path, frame)
    for device in range(8):
        _write_noc_trace(
            logs, device, MATMUL_GCC + device, _dram_read((device + 1) * 1_000_000)
        )
        _write_noc_trace(
            logs,
            device,
            REDUCE_SCATTER_GCC + device,
            _dram_read((device + 1) * 2_000_000),
            op="ReduceScatterMinimalAsyncDeviceOperation",
        )
    durations = {
        (int(d), int(g)): float(t)
        for d, g, t in zip(
            frame["DEVICE ID"],
            frame["GLOBAL CALL COUNT"],
            frame["DEVICE KERNEL DURATION [ns]"],
        )
    }

    rows, report = _run(csv_path, tmp_path, no_merge_devices=False)

    assert report["inputs"]["chip_sync"] == [
        {"columns": ["SYNCED START [ns]", "SYNCED END [ns]"]}
    ]
    # A matmul keeps its slowest device's row, and so that device's bytes and rate.
    matmul = next(r for r in rows if r["OP Code"].startswith("MatmulDeviceOperation"))
    slowest = max(range(8), key=lambda d: durations[(d, MATMUL_GCC + d)])
    assert slowest != 3
    assert matmul["Device"] == str(slowest)
    assert matmul[CSV_COLUMN["Measured DRAM Bytes"]] == str((slowest + 1) * 1_000_000)
    assert float(matmul[CSV_COLUMN["Measured DRAM"]]) == pytest.approx(
        (slowest + 1) * 1_000_000 / durations[(slowest, MATMUL_GCC + slowest)], rel=1e-3
    )
    assert matmul["Last Chip In"] == "3"
    assert float(matmul[CSV_COLUMN["Self Arrival Lead"]]) == pytest.approx(30)
    assert matmul[CSV_COLUMN["Chip Sync Error"]] == ""
    assert matmul["Bound By"] == "waiting on chip 3 (30.0 μs)"

    # A collective keeps the first device's row with the averaged duration, but its
    # measured rate is over that device's own duration, not the average.
    reduce_scatter = next(r for r in rows if r["OP Code"].startswith("ReduceScatter"))
    assert reduce_scatter["Device"] == "0"
    assert reduce_scatter[CSV_COLUMN["Measured DRAM Bytes"]] == "2000000"
    assert float(reduce_scatter[CSV_COLUMN["Measured DRAM"]]) == pytest.approx(
        2_000_000 / durations[(0, REDUCE_SCATTER_GCC)], rel=1e-3
    )
    assert reduce_scatter["Last Chip In"] == "6"
    assert float(reduce_scatter[CSV_COLUMN["Arrival Spread"]]) == pytest.approx(100)
    assert reduce_scatter["Bound By"] == "waiting on chip 6 (100.0 μs)"


@pytest.mark.profiler_logs
def test_each_csv_uses_its_own_logs(tmp_path):
    csv_paths = []
    for run, num_bytes in (("run_a", 1_000_000), ("run_b", 3_000_000)):
        root = tmp_path / run
        root.mkdir()
        csv_path, logs = _tracy_layout(root)
        _write_noc_trace(logs, 0, MATMUL_GCC, _dram_read(num_bytes))
        csv_paths.append(csv_path)

    rows, report = _run(csv_paths, tmp_path)

    measured_bytes = {
        r["Device"]: r[CSV_COLUMN["Measured DRAM Bytes"]]
        for r in rows
        if r["OP Code"].startswith("Matmul") and r[CSV_COLUMN["Measured DRAM Bytes"]]
    }
    # the second file's device 0 is reported as device 8
    assert measured_bytes == {"0": "1000000", "8": "3000000"}
    assert [entry["programs"] for entry in report["inputs"]["noc_traces"]] == [1, 1]


@pytest.mark.profiler_logs
def test_no_auto_logs_ignores_the_tracy_logs(tmp_path):
    csv_path, logs = _tracy_layout(tmp_path)
    _write_noc_trace(logs, 0, MATMUL_GCC, _dram_read(1000))

    rows, report = _run(csv_path, tmp_path, auto_logs=False)

    assert report["inputs"]["noc_traces"] == []
    assert all(r[CSV_COLUMN["Measured DRAM Bytes"]] == "" for r in rows)


@pytest.mark.profiler_logs
def test_explicit_noc_traces_override_the_tracy_logs(tmp_path):
    csv_path, logs = _tracy_layout(tmp_path)
    _write_noc_trace(logs, 0, MATMUL_GCC, _dram_read(1000))
    other = tmp_path / "elsewhere"
    other.mkdir()
    _write_noc_trace(other, 0, MATMUL_GCC, _dram_read(2000))

    rows, _ = _run(csv_path, tmp_path, noc_traces=str(other))

    dev0 = next(r for r in _by_call_count(rows, MATMUL_GCC) if r["Device"] == "0")
    assert dev0[CSV_COLUMN["Measured DRAM Bytes"]] == "2000"


@pytest.mark.profiler_logs
def test_logs_next_to_the_csv_are_found(tmp_path):
    csv_path = tmp_path / "copied.csv"
    _fixture_frame().to_csv(csv_path, index=False)
    (tmp_path / ".logs").mkdir()
    _write_noc_trace(tmp_path / ".logs", 0, MATMUL_GCC, _dram_read(1000))

    rows, _ = _run(csv_path, tmp_path)

    dev0 = next(r for r in _by_call_count(rows, MATMUL_GCC) if r["Device"] == "0")
    assert dev0[CSV_COLUMN["Measured DRAM Bytes"]] == "1000"


@pytest.mark.profiler_logs
def test_logs_two_levels_up_need_the_tracy_layout(tmp_path):
    (tmp_path / ".logs").mkdir()
    copied = tmp_path / "a" / "b" / "ops_perf_results_x.csv"
    copied.parent.mkdir(parents=True)
    tracy = tmp_path / "reports" / "2026_11_07" / "ops_perf_results_x.csv"
    tracy.parent.mkdir(parents=True)
    renamed = tmp_path / "reports" / "2026_11_07" / "mine.csv"

    assert measured.find_profiler_logs(str(copied)) is None
    assert measured.find_profiler_logs(str(renamed)) is None
    assert measured.find_profiler_logs(str(tracy)) == str(tmp_path / ".logs")


def test_main_passes_the_measured_options(mocker, monkeypatch):
    report = mocker.patch("tt_perf_report.perf_report.generate_perf_report")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tt-perf-report",
            "ops.csv",
            "--noc-traces",
            "traces",
            "--sync-file",
            "sync.csv",
            "--json",
            "out.json",
            "--no-auto-logs",
        ],
    )

    perf_report.main()

    assert report.call_args.kwargs == {
        "noc_traces": "traces",
        "sync_file": "sync.csv",
        "json_output_file": "out.json",
        "auto_logs": False,
    }


def test_without_inputs_measured_columns_are_blank(tmp_path):
    rows, report = _run(CCL_FIXTURE, tmp_path)

    assert report["inputs"] == {
        "noc_traces": [],
        "chip_sync": [],
        "perf_counters": [],
        "sum_zones": [],
    }
    assert all(
        r[CSV_COLUMN["Measured DRAM"]] == "" and r["Last Chip In"] == "" for r in rows
    )
    # Without measured inputs only dispatch and the modelled roofline are left.
    for r in rows:
        gap = float(r[CSV_COLUMN["Op-to-Op Gap"]] or 0)
        if gap > float(r[CSV_COLUMN["Device Time"]]):
            expected = f"dispatch (gap {gap:.1f} μs > op {float(r[CSV_COLUMN['Device Time']]):.1f} μs)"
        elif r["Bound"] in perf_report.MODELLED_BOUND_BY:
            expected = (
                f"{perf_report.MODELLED_BOUND_BY[r['Bound']]} (modelled roofline)"
            )
        else:
            expected = "unexplained"
        assert r["Bound By"] == expected


def test_json_has_the_csv_columns(tmp_path):
    frame = _fixture_frame()
    frame[measured.FPU_UTIL] = np.where(frame["DEVICE ID"] == 0, 42.5, np.nan)
    csv_path = tmp_path / "ops.csv"
    frame.to_csv(csv_path, index=False)

    rows, report = _run(csv_path, tmp_path, no_advice=False, raw_op_codes=True)
    with open(tmp_path / "report.csv", newline="") as f:
        headers = next(csv.reader(f))

    assert len(report["ops"]) == len(rows)
    assert all(list(op) == headers for op in report["ops"])
    assert headers[-2:] == ["Advice", "Raw OP Code"]
    assert report["inputs"]["perf_counters"] == [measured.FPU_UTIL]
    for op, row in zip(report["ops"], rows):
        for header in headers:
            if row[header] == "":
                assert op[header] in (None, ""), header
        assert op[CSV_COLUMN["FPU Util"]] == (42.5 if row["Device"] == "0" else None)
        assert isinstance(op["Device"], int)
        assert isinstance(op["DRAM Sharded"], bool)


# ---------------------------------------------------------------- measured cells


@pytest.mark.parametrize(
    "measured_bytes, modelled_bytes, ratio, mismatch",
    [
        (1_100, 1_000, 1.1, False),
        (1_300, 1_000, 1.3, True),
        (700, 1_000, 0.7, True),
        (64, 0, None, True),
        (0, 0, None, False),
        (None, 1_000, None, None),
        (1_000, None, None, None),
    ],
)
def test_measured_vs_modelled_ratio_and_mismatch(
    measured_bytes, modelled_bytes, ratio, mismatch
):
    row = pd.Series({measured.MEAS_DRAM_READ: measured_bytes})
    cells = analyze_measured(row, {"DRAM Bytes": Cell(modelled_bytes)}, BLACKHOLE)

    assert cells["Measured/Modelled DRAM"].raw_value == pytest.approx(ratio)
    assert cells["DRAM Model Mismatch"].raw_value is mismatch


def test_cb_wait_is_a_share_of_each_devices_own_core_time():
    df = pd.DataFrame(
        {
            "DEVICE ID": [0, 1, 2],
            "CORE COUNT": [10, 10, 0],
            "DEVICE COMPUTE CB WAIT FRONT [ns]": [2_000, np.nan, 1.0],
            "DEVICE COMPUTE CB RESERVE BACK [ns]": [1_000, np.nan, 1.0],
        }
    )

    inputs = measured.annotate_measured(
        df,
        [measured.MeasuredSource("ops.csv")],
        {0},
        np.array([1_000.0, 1_000.0, 1_000.0]),
    )

    assert _values(df[measured.MEAS_CB_WAIT]) == [30.0, None, None]
    assert inputs["sum_zones"] == list(measured.CB_WAITS)


# ---------------------------------------------------------------- verdict

QUIET = {"math": None, "fpu": None, "sfpu": None, "cb_wait": None}


def _bound_by(**overrides):
    args = dict(
        device=0,
        duration_ns=10_000,
        gap_ns=None,
        dram_pct=None,
        counters=QUIET,
        last_in=None,
        self_lead_ns=None,
        declared_bound="",
        sync_error_ns=None,
    )
    args.update(overrides)
    return measured.bound_by(**args)


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"dram_pct": 70.0, "counters": {**QUIET, "math": 80.0}}, "DRAM (70% of peak)"),
        ({"dram_pct": 10.0, "counters": {**QUIET, "math": 80.0}}, "math (80% util)"),
        ({"counters": {**QUIET, "sfpu": 65.0}}, "math (65% util)"),
        ({"last_in": 2, "self_lead_ns": 4_000}, "waiting on chip 2 (4.0 μs)"),
        # the lead must reach 20 % of the op as well as 2 μs
        ({"duration_ns": 100_000, "last_in": 2, "self_lead_ns": 19_999}, "unexplained"),
        (
            {"duration_ns": 100_000, "last_in": 2, "self_lead_ns": 20_000},
            "waiting on chip 2 (20.0 μs)",
        ),
        ({"last_in": 2, "self_lead_ns": 1_999}, "unexplained"),
        # and twice the sync error
        ({"last_in": 2, "self_lead_ns": 4_000, "sync_error_ns": 2_500}, "unexplained"),
        (
            {"last_in": 2, "self_lead_ns": 5_000, "sync_error_ns": 2_500},
            "waiting on chip 2 (5.0 μs)",
        ),
        # the last chip in does not wait on itself
        ({"last_in": 0, "self_lead_ns": 4_000}, "unexplained"),
        (
            {"counters": {**QUIET, "cb_wait": 30.0}},
            "waiting on CB (30% of compute time)",
        ),
        ({"counters": {**QUIET, "cb_wait": 29.0}}, "unexplained"),
        ({"gap_ns": 30_000}, "dispatch (gap 30.0 μs > op 10.0 μs)"),
        ({"declared_bound": "math"}, "math (modelled roofline)"),
        ({}, "unexplained"),
    ],
)
def test_bound_by(overrides, expected):
    assert _bound_by(**overrides) == expected


def test_measured_evidence_comes_before_the_modelled_roofline():
    # 80 % modelled FLOPs (Bound FLOP), 5 % measured math, 50 % CB wait
    op = {
        "Bound": Cell("FLOP"),
        "Device": Cell(0),
        "Device Time": Cell(10.0),
        "FLOPs %": Cell(80.0),
        "Math Util": Cell(5.0),
        "CB Wait": Cell(50.0),
    }
    assert perf_report.verdict(op) == "waiting on CB (50% of compute time)"
    op["CB Wait"] = Cell(None)
    assert perf_report.verdict(op) == "math (modelled roofline)"
