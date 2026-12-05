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
