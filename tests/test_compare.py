# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import os

import pandas as pd
import pytest

from tt_perf_report import compare

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TRACE = os.path.join(DATA_DIR, "wh_clip_encoder_2.csv")


def _report(rows, path):
    """Write a minimal report CSV with the columns tt-perf-report --csv emits that compare reads."""
    df = pd.DataFrame(
        rows,
        columns=[
            "ID",
            "OP Code",
            "Device",
            "Device Time [μs]",
            "Op-to-Op Gap [μs]",
            "Cores",
            "Math Fidelity",
            "Input 0 Memory",
            "Device Row IDs",
        ],
    )
    df.to_csv(path, index=False)
    return str(path)


def test_report_compared_with_itself_has_no_changes(tmp_path):
    report = str(tmp_path / "report.csv")
    assert compare.main([TRACE, TRACE, "--csv", report]) == 0
    out = pd.read_csv(report)
    assert len(out) > 1000
    assert (out["Change [μs]"] == 0).all()
    assert out["Config Change"].isna().all()


def test_raw_trace_and_its_report_csv_load_the_same(tmp_path):
    report_csv = compare.report_from_trace(TRACE, str(tmp_path), "base")
    assert compare.is_report_csv(report_csv)
    assert not compare.is_report_csv(TRACE)
    from_report = compare.load_report(report_csv)
    cmp = compare.compare_reports(from_report, from_report)
    assert len(cmp.baseline_only) == 0 and len(cmp.candidate_only) == 0
    assert cmp.total_delta_pct == 0


def test_alignment_survives_inserted_and_removed_ops(tmp_path):
    base = _report(
        [
            (1, "EmbeddingsDeviceOperation", 0, 10.0, 1.0, 8, "", "DRAM", None),
            (2, "Matmul 32 x 64 x 64", 0, 40.0, 2.0, 32, "HiFi4", "DRAM", None),
            (3, "SoftmaxDeviceOperation", 0, 20.0, 1.0, 16, "", "DRAM", None),
            (4, "LayerNormDeviceOperation", 0, 30.0, 1.0, 16, "", "DRAM", None),
        ],
        tmp_path / "base.csv",
    )
    cand = _report(
        [
            (1, "EmbeddingsDeviceOperation", 0, 10.0, 1.0, 8, "", "DRAM", None),
            # Same op, now sharded and on lower fidelity: faster.
            (2, "Matmul 32 x 64 x 64", 0, 25.0, 2.0, 64, "HiFi2", "L1_SHARDED", None),
            # Softmax was replaced by a different op.
            (3, "MorehSoftmaxOperation", 0, 15.0, 1.0, 16, "", "DRAM", None),
            (4, "LayerNormDeviceOperation", 0, 33.0, -5.0, 16, "", "DRAM", None),
        ],
        tmp_path / "cand.csv",
    )
    cmp = compare.compare_reports(compare.load_report(base), compare.load_report(cand))

    pairs = {(d.baseline_id, d.candidate_id): d for d in cmp.matched}
    assert set(pairs) == {(1, 1), (2, 2), (4, 4)}
    matmul = pairs[(2, 2)]
    assert matmul.delta_us == pytest.approx(-15.0)
    assert matmul.delta_pct == pytest.approx(-37.5)
    assert "Math Fidelity: HiFi4 -> HiFi2" in matmul.config_changes
    assert "Input 0 Memory: DRAM -> L1_SHARDED" in matmul.config_changes
    assert "Cores: 32 -> 64" in matmul.config_changes
    assert pairs[(1, 1)].config_changes == ""

    assert cmp.baseline_only["OP Code"].tolist() == ["SoftmaxDeviceOperation"]
    assert cmp.candidate_only["OP Code"].tolist() == ["MorehSoftmaxOperation"]
    assert cmp.baseline_device_us == pytest.approx(100.0)
    assert cmp.candidate_device_us == pytest.approx(83.0)
    # The negative gap (concurrent subdevices) adds nothing, as in the report itself.
    assert cmp.candidate_gap_us == pytest.approx(4.0)

    text = compare.format_comparison(cmp)
    assert "3 matched, 1 only in baseline, 1 only in candidate" in text
    assert "-17.0%" in text


def test_max_regression_gates_on_total_device_time(tmp_path, capsys):
    base = _report([(1, "OpA", 0, 100.0, 0.0, 8, "", "DRAM", None)], tmp_path / "b.csv")
    slower = _report([(1, "OpA", 0, 108.0, 0.0, 8, "", "DRAM", None)], tmp_path / "s.csv")
    assert compare.main([base, slower, "--max-regression", "10"]) == 0
    assert compare.main([base, slower, "--max-regression", "5"]) == 1
    assert "above the 5% limit" in capsys.readouterr().err
    # A speedup never trips the gate.
    assert compare.main([slower, base, "--max-regression", "0"]) == 0


def test_rows_without_device_time_are_ignored(tmp_path):
    base = _report(
        [
            (1, "signpost_start", None, None, None, None, "", "", None),
            (2, "OpA", 0, 5.0, 0.0, 8, "", "DRAM", None),
        ],
        tmp_path / "b.csv",
    )
    df = compare.load_report(base)
    assert df["OP Code"].tolist() == ["OpA"]


def test_unmerged_multi_device_report_is_rejected(tmp_path, capsys):
    unmerged = _report(
        [
            (1, "OpA", 0, 5.0, 0.0, 8, "", "DRAM", None),
            (2, "OpA", 1, 5.1, 0.0, 8, "", "DRAM", None),
        ],
        tmp_path / "u.csv",
    )
    with pytest.raises(ValueError, match="--no-merge-devices"):
        compare.load_report(unmerged)
    assert compare.main([unmerged, unmerged]) == 2
    assert "--no-merge-devices" in capsys.readouterr().err


def test_cores_read_as_float_in_one_file_is_not_a_config_change(tmp_path):
    # A blank Cores cell (a signpost row) makes pandas load the column as float.
    base = _report(
        [
            (1, "signpost", None, None, None, None, "", "", None),
            (2, "OpA", 0, 5.0, 0.0, 64, "", "DRAM", None),
        ],
        tmp_path / "b.csv",
    )
    cand = _report([(1, "OpA", 0, 4.0, 0.0, 64, "", "DRAM", None)], tmp_path / "c.csv")
    cmp = compare.compare_reports(compare.load_report(base), compare.load_report(cand))
    assert [d.config_changes for d in cmp.matched] == [""]


def test_not_a_report(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"ID": [1], "OP Code": ["OpA"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="not a tt-perf-report CSV"):
        compare.load_report(str(path))


def test_report_row_order_is_kept_even_when_ids_are_not_increasing(tmp_path):
    # ID is the trace's source row, which need not follow execution order. Pairing must use
    # the report's row order, or reordered IDs break the alignment.
    rows = [(i, f"Op{i}", 0, 10.0 * i, 0.0, 8, "", "DRAM", None) for i in range(1, 9)]
    base = _report(rows, tmp_path / "b.csv")
    reversed_ids = [(9 - i, op, *rest) for (i, op, *rest) in rows]
    cand = _report(reversed_ids, tmp_path / "c.csv")
    cmp = compare.compare_reports(compare.load_report(base), compare.load_report(cand))
    assert len(cmp.matched) == 8
    assert all(d.delta_us == 0 for d in cmp.matched)
    assert [d.op_code for d in cmp.matched] == [f"Op{i}" for i in range(1, 9)]


def test_inserted_op_keeps_every_repeated_op_matched(tmp_path):
    base = _report(
        [(i, "A", 0, t, 0.0, 8, "", "DRAM", None) for i, t in ((1, 10.0), (2, 20.0), (3, 30.0))],
        tmp_path / "b.csv",
    )
    cand = _report(
        [
            (1, "A", 0, 10.0, 0.0, 8, "", "DRAM", None),
            (2, "C", 0, 5.0, 0.0, 8, "", "DRAM", None),
            (3, "A", 0, 20.0, 0.0, 8, "", "DRAM", None),
            (4, "A", 0, 30.0, 0.0, 8, "", "DRAM", None),
        ],
        tmp_path / "c.csv",
    )
    cmp = compare.compare_reports(compare.load_report(base), compare.load_report(cand))
    assert [(d.baseline_id, d.candidate_id) for d in cmp.matched] == [(1, 1), (2, 3), (3, 4)]
    assert all(d.delta_us == 0 for d in cmp.matched)
    assert cmp.candidate_only["OP Code"].tolist() == ["C"]


@pytest.mark.parametrize("seed", range(5))
def test_alignment_keeps_a_longest_common_subsequence(seed):
    import random

    rng = random.Random(seed)
    for _ in range(300):
        a = [rng.choice("ABC") for _ in range(rng.randint(0, 10))]
        b = [rng.choice("ABCD") for _ in range(rng.randint(0, 10))]
        # Longest common subsequence length by dynamic programming.
        dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(len(a)):
            for j in range(len(b)):
                dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
        pairs = compare._lcs_pairs(a, b)
        assert len(pairs) == dp[-1][-1]
        assert all(a[i] == b[j] for i, j in pairs)
        assert all(p[0] < q[0] and p[1] < q[1] for p, q in zip(pairs, pairs[1:]))


@pytest.mark.parametrize("cleared", ["candidate", "baseline"])
def test_capture_without_device_times_is_an_input_error(tmp_path, capsys, cleared):
    timed = _report([(i, f"Op{i}", 0, 10.0, 0.0, 8, "", "DRAM", None) for i in (1, 2)], tmp_path / "t.csv")
    untimed = _report([(i, f"Op{i}", 0, None, None, 8, "", "DRAM", None) for i in (1, 2)], tmp_path / "u.csv")
    args = [timed, untimed] if cleared == "candidate" else [untimed, timed]
    assert compare.main([*args, "--max-regression", "0"]) == 2
    assert "no op has a device time" in capsys.readouterr().err


def test_all_zero_device_times_are_an_input_error(tmp_path):
    zero = _report([(1, "OpA", 0, 0.0, 0.0, 8, "", "DRAM", None)], tmp_path / "z.csv")
    with pytest.raises(ValueError, match="no op has a device time"):
        compare.load_report(zero)


def _report_without_row_ids(rows, path):
    """A report as tt-perf-report 1.5.x wrote it, before the Device Row IDs column."""
    df = pd.DataFrame(rows, columns=["ID", "OP Code", "Device", "Device Time [μs]", "Op-to-Op Gap [μs]"])
    df.to_csv(path, index=False)
    return str(path)


def test_unmerged_report_without_device_row_ids_column_is_rejected(tmp_path):
    rows = []
    for dev in range(8):
        rows += [(10 * dev + 1, "OpA", dev, 5.0, 0.0), (10 * dev + 2, "OpB", dev, 7.0, 0.0)]
    with pytest.raises(ValueError, match="--no-merge-devices"):
        compare.load_report(_report_without_row_ids(rows, tmp_path / "u.csv"))


def test_old_report_with_ops_on_several_devices_is_rejected_as_ambiguous(tmp_path):
    # A merged 1.5.x report: Device is whichever device ran each op longest, so the same op
    # shows up under several devices and nothing marks the rows as merged.
    rows = [(1, "OpA", 0, 5.0, 0.0), (2, "OpB", 3, 7.0, 0.0), (3, "OpA", 5, 5.5, 0.0)]
    with pytest.raises(ValueError, match="1.6.0"):
        compare.load_report(_report_without_row_ids(rows, tmp_path / "m.csv"))


def test_merged_report_with_different_ops_per_device_is_accepted(tmp_path):
    merged = _report(
        [
            (1, "OpA", 0, 5.0, 0.0, 8, "", "DRAM", None),
            (2, "OpB", 1, 7.0, 0.0, 8, "", "DRAM", None),
        ],
        tmp_path / "m.csv",
    )
    assert compare.load_report(merged)["OP Code"].tolist() == ["OpA", "OpB"]


def test_merged_multi_device_report_is_accepted(tmp_path):
    merged = _report(
        [
            (1, "OpA", 2, 5.0, 0.0, 8, "", "DRAM", "1 9 17"),
            (2, "OpA", 0, 5.2, 0.0, 8, "", "DRAM", "2 10 18"),
            (3, "OpB", 1, 7.0, 0.0, 8, "", "DRAM", None),
        ],
        tmp_path / "m.csv",
    )
    assert len(compare.load_report(merged)) == 3


def test_conv_tuning_change_is_a_config_change_not_a_new_op(tmp_path):
    conv = "Conv2dDeviceOperation 65536 x 576 x 64"
    base = _report([(1, f"{conv} [ABH=19|19 SR]", 0, 50.0, 0.0, 64, "", "L1_HEIGHT_SHARDED", None)], tmp_path / "b.csv")
    cand = _report([(1, f"{conv} [ABH=19|19 ADB SR]", 0, 42.0, 0.0, 64, "", "L1_HEIGHT_SHARDED", None)], tmp_path / "c.csv")
    cmp = compare.compare_reports(compare.load_report(base), compare.load_report(cand))
    assert len(cmp.matched) == 1 and len(cmp.baseline_only) == 0 and len(cmp.candidate_only) == 0
    d = cmp.matched[0]
    assert d.op_code == conv
    assert d.config_changes == "Tuning: [ABH=19|19 SR] -> [ABH=19|19 ADB SR]"
    assert d.delta_us == pytest.approx(-8.0)


def test_csv_has_a_header_even_with_no_matched_ops(tmp_path):
    base = _report([(1, "OpA", 0, 5.0, 0.0, 8, "", "DRAM", None)], tmp_path / "b.csv")
    cand = _report([(1, "OpB", 0, 5.0, 0.0, 8, "", "DRAM", None)], tmp_path / "c.csv")
    out = tmp_path / "out.csv"
    assert compare.main([base, cand, "--csv", str(out)]) == 0
    df = pd.read_csv(out)
    assert df.empty
    assert list(df.columns) == compare.CSV_COLUMNS
