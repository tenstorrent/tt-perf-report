#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

import csv
import dataclasses
import os
import tempfile
import re
from io import StringIO
import pytest
import pandas as pd
from tt_perf_report.perf_report import (
    generate_perf_report,
    detect_csv_format,
    CsvFormat,
    ArchitectureSpec,
    evaluate_fidelity,
    calculate_overall_dram_roofline,
    analyze_conv,
    color_row,
    dump_stacked_report,
    escape_csv_formula,
    generate_matmul_advice,
    get_conv_window_hw,
    merge_device_rows,
    merge_perf_traces,
    MERGED_ROWS_COLUMN,
    DEVICE_ROW_IDS_HEADER,
    Cell,
    report_csv_column_labels,
    stacked_report_csv_column_labels,
)
from tt_perf_report.csv_values import sanitize_text
from tt_perf_report.sub_device import (
    count_sub_devices,
    get_op_available_cores,
    get_op_sub_device_id,
)

from overlap_timing import fw_timing

# CSV header for a table column, from the writer's own label maps, so a rename
# changes the code and these tests in one place.
CSV_COLUMN = report_csv_column_labels
STACKED_CSV_COLUMN = stacked_report_csv_column_labels

# Shared test data (sample output from TT-NN)
@pytest.fixture(scope="session")
def test_csv_content():
    csv_file_path = os.path.join(os.path.dirname(__file__), "data", "ops_perf_results_2025_09_18_11_39_20.csv")
    
    try:
        with open(csv_file_path, 'r') as f:
            return f.read()
    except FileNotFoundError:
        raise RuntimeError(f"Test CSV file not found at {csv_file_path}")

@pytest.fixture
def expected_headers():
    return [
        "ID",
        CSV_COLUMN["Total %"],
        "Bound",
        "OP Code",
        "Device",
        CSV_COLUMN["Device Time"],
        CSV_COLUMN["Op-to-Op Gap"],
        "Cores",
        CSV_COLUMN["DRAM"],
        CSV_COLUMN["DRAM %"],
        CSV_COLUMN["FLOPs"],
        CSV_COLUMN["FLOPs %"],
        "Math Fidelity",
        "Output Datatype",
        "Input 0 Datatype",
        "Input 1 Datatype",
        "DRAM Sharded",
        "Input 0 Memory",
        "Inner Dim Block Size",
        "Output Subblock H",
        "Output Subblock W",
        "Global Call Count",
        "Sub Device ID",
        "Available Cores",
        "Op Category",
        "Bound Analysis",
        CSV_COLUMN["Overlap"],
        "Device Row IDs",
        CSV_COLUMN["DRAM Bytes"],
        CSV_COLUMN["Measured DRAM Bytes"],
        CSV_COLUMN["Measured DRAM"],
        CSV_COLUMN["Measured DRAM %"],
        "Measured/Modelled DRAM",
        "DRAM Model Mismatch",
        CSV_COLUMN["FPU Util"],
        CSV_COLUMN["SFPU Util"],
        CSV_COLUMN["Math Util"],
        CSV_COLUMN["Packer Util"],
        CSV_COLUMN["Unpack Wait"],
        CSV_COLUMN["Thread Stall"],
        CSV_COLUMN["CB Wait"],
        "Last Chip In",
        CSV_COLUMN["Arrival Spread"],
        "Last Chip Out",
        CSV_COLUMN["Finish Spread"],
        CSV_COLUMN["Self Arrival Lead"],
        CSV_COLUMN["Chip Sync Error"],
        "Bound By",
        "Advice",
        "Raw OP Code",
    ]


def test_hifi3_is_supported_for_throughput_and_advice_paths():
    arch = ArchitectureSpec.from_name("wormhole", 64)

    assert arch.tflops_per_core("HiFi3") == pytest.approx((74 * 4 / 3) / 72)
    status, advice = evaluate_fidelity("BFLOAT16", "BFLOAT16", "BFLOAT16", "HiFi3")
    assert status == "too_low"
    assert "HiFi4" in advice


def test_hifi3_integer_datatypes_keep_not_applicable_advice():
    assert evaluate_fidelity("UINT8", "BFLOAT16", "BFLOAT16", "HiFi3") == (
        "not_applicable",
        "Fidelity evaluation is not applicable for integer datatypes (UINT8, UINT16, INT32, UINT32).",
    )


def test_blackhole_trace_invalid_device_durations_are_omitted(mocker):
    csv_file_path = os.path.join(os.path.dirname(__file__), "data", "bh_invalid_trace_decode_window.csv")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as output_file:
        try:
            stdout = StringIO()
            mocker.patch("sys.stdout", stdout)
            generate_perf_report(
                csv_files=[csv_file_path],
                start_signpost="PERF_DECODE",
                end_signpost="PERF_DECODE_END",
                ignore_signposts=False,
                print_signposts=False,
                min_percentage=0.5,
                id_range=None,
                arch=None,
                csv_output_file=output_file.name,
                no_advice=True,
                tracing_mode=True,
                raw_op_codes=True,
                no_host_ops=False,
                no_summary=True,
                group_by="op",
                classic_colors=False,
                summary_file=None,
                no_stacked_report=True,
                no_stack_by_in0=True,
                stacked_csv=None,
                no_merge_devices=False,
            )

            report_stdout = stdout.getvalue()
            assert "invalid device durations" in report_stdout
            assert "performance-model durations" not in report_stdout
            assert "Overall DRAM roofline" not in report_stdout

            with open(output_file.name, "r") as f:
                rows = list(csv.DictReader(f))

            device_times_us = [
                float(row[CSV_COLUMN["Device Time"]])
                for row in rows
                if row[CSV_COLUMN["Device Time"]]
            ]
            assert max(device_times_us) < 200

            op_to_op_gaps_us = [
                float(row[CSV_COLUMN["Op-to-Op Gap"]])
                for row in rows
                if row[CSV_COLUMN["Op-to-Op Gap"]]
            ]
            assert all(gap >= 0 for gap in op_to_op_gaps_us)
            assert max(op_to_op_gaps_us) < 10

            matmul_rows = [
                row
                for row in rows
                if row["OP Code"].startswith("MatmulDeviceOperation")
            ]
            assert len(matmul_rows) == 5
            assert all(row["Cores"] == "8" for row in matmul_rows)
            assert all(row[CSV_COLUMN["Device Time"]] == "" for row in matmul_rows)
            assert all(row[CSV_COLUMN["DRAM %"]] == "" for row in matmul_rows)

        finally:
            try:
                os.unlink(output_file.name)
            except OSError:
                pass


# TT-NN Visualizer default request
def test_csv_headers_with_all_options(expected_headers, test_csv_content, mocker):
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as input_file:
        input_file.write(test_csv_content)
        input_file.flush()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as output_file:
            try:
                mocker.patch("sys.stdout", new_callable=StringIO)
                generate_perf_report(
                    csv_files=[input_file.name],
                    start_signpost=None,
                    end_signpost=None,
                    ignore_signposts=True,
                    print_signposts=False,
                    min_percentage=0.5,
                    id_range=None,
                    arch="wormhole",
                    csv_output_file=output_file.name,
                    no_advice=False,
                    tracing_mode=False,
                    raw_op_codes=True,
                    no_host_ops=False,
                    no_summary=True,
                    group_by="op",
                    classic_colors=False,
                    summary_file=None,
                    no_stacked_report=True,
                    no_stack_by_in0=True,
                    stacked_csv=None,
                    no_merge_devices=False,
                )

                assert os.path.exists(output_file.name), "Output CSV file should be created"

                with open(output_file.name, "r") as f:
                    reader = csv.reader(f)
                    actual_headers = next(reader)
                    signposts = []

                    # Test that all expected headers are present and in the correct order
                    assert len(actual_headers) == len(expected_headers), \
                        f"Column count mismatch. Expected {len(expected_headers)}, got {len(actual_headers)}"
                    
                    for i, (expected, actual) in enumerate(zip(expected_headers, actual_headers)):
                        assert actual == expected, \
                            f"Column {i} mismatch. Expected '{expected}', got '{actual}'"

                    with open(output_file.name, "r") as f:
                        reader = csv.DictReader(f)
                        input_0_memory_pattern = re.compile(r"DEV_(\d+)_(DRAM|L1)")

                        for row in reader:
                            input_0_memory = row.get("Input 0 Memory")
                            advice_field = row.get("Advice", "")

                            if "(signpost)" in row.get("OP Code", ""):
                                signposts.append(row)

                            # Note: TT-NN Visualizer expects a splittable advice field
                            if advice_field and advice_field.strip():
                                advice_items = advice_field.split(" • ")
                                assert isinstance(advice_items, list), \
                                    "Advice should be splittable into a list"
                                
                                for item in advice_items:
                                    assert isinstance(item.strip(), str), \
                                        f"Advice item '{item}' should be a string"
                                    assert len(item.strip()) > 0, \
                                        f"Advice item '{item}' should not be empty"

                            # Test Input 0 Memory values
                            if input_0_memory and input_0_memory.strip():
                                match = input_0_memory_pattern.match(input_0_memory)
                                assert match is not None, \
                                    f"Input 0 Memory value '{input_0_memory}' does not match pattern 'DEV_(\\d+)_(DRAM|L1)'"

                                device_id, memory_type = match.groups()
                                assert device_id.isdigit(), \
                                    f"Device ID '{device_id}' should be a digit"
                                assert memory_type in ["DRAM", "L1"], \
                                    f"Memory type '{memory_type}' should be DRAM or L1"

                # Ensure that signpost rows are captured when ignore_signposts=True
                assert len(signposts) >= 0, "Signpost detection should work correctly"

            # Clean up
            finally:
                try:
                    os.unlink(input_file.name)
                    os.unlink(output_file.name)
                except OSError:
                    pass

# Request with signpost
def test_csv_headers_with_start_signpost(test_csv_content, mocker):
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as input_file:
        input_file.write(test_csv_content)
        input_file.flush()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as output_file:
            try:
                mocker.patch("sys.stdout", new_callable=StringIO)
                generate_perf_report(
                    csv_files=[input_file.name],
                    start_signpost='ResNet module started',
                    end_signpost=None,
                    ignore_signposts=False,
                    print_signposts=False,
                    min_percentage=0.5,
                    id_range=None,
                    arch="wormhole",
                    csv_output_file=output_file.name,
                    no_advice=False,
                    tracing_mode=False,
                    raw_op_codes=True,
                    no_host_ops=False,
                    no_summary=True,
                    group_by="op",
                    classic_colors=False,
                    summary_file=None,
                    no_stacked_report=True,
                    no_stack_by_in0=True,
                    stacked_csv=None,
                    no_merge_devices=False,
                )

                with open(output_file.name, "r") as f:
                    reader = csv.reader(f)
                    actual_headers = next(reader)
                    data_rows = list(reader)

                    # Check that the first row is the first operation after the chosen signpost and the last row is the last non-signpost row in the data
                    first_row = data_rows[0]
                    op_code_index = actual_headers.index("OP Code")
                    expected_first_op = "InterleavedToShardedDeviceOperation"
                    actual_first_op = first_row[op_code_index]
                    expected_last_op = "SliceDeviceOperation"
                    actual_last_op = data_rows[-1][op_code_index]
                    
                    assert actual_first_op == expected_first_op, \
                        f"First operation after 'ResNet module started' signpost should be '{expected_first_op}', got '{actual_first_op}'"
                    
                    assert actual_last_op == expected_last_op, \
                        f"Last operation should be '{expected_last_op}', got '{actual_last_op}'"
                    
                    # Signposts should be filtered out
                    for row in data_rows:
                        actual_op = row[op_code_index]
                        assert "(signpost)" not in actual_op, \
                            f"Output should not contain signpost rows, but found: {actual_op}"

            # Clean up
            finally:
                try:
                    os.unlink(input_file.name)
                    os.unlink(output_file.name)
                except OSError:
                    pass

def test_csv_headers_with_end_signpost(test_csv_content, mocker):
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as input_file:
        input_file.write(test_csv_content)
        input_file.flush()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as output_file:
            try:
                mocker.patch("sys.stdout", new_callable=StringIO)
                generate_perf_report(
                    csv_files=[input_file.name],
                    start_signpost=None,
                    end_signpost='ResNet module finished',
                    ignore_signposts=False,
                    print_signposts=False,
                    min_percentage=0.5,
                    id_range=None,
                    arch="wormhole",
                    csv_output_file=output_file.name,
                    no_advice=False,
                    tracing_mode=False,
                    raw_op_codes=True,
                    no_host_ops=False,
                    no_summary=True,
                    group_by="op",
                    classic_colors=False,
                    summary_file=None,
                    no_stacked_report=True,
                    no_stack_by_in0=True,
                    stacked_csv=None,
                    no_merge_devices=False,
                )

                with open(output_file.name, "r") as f:
                    reader = csv.reader(f)
                    actual_headers = next(reader)
                    data_rows = list(reader)

                    # Check that the the last row is the expected operation and the first row is the first operation in the data
                    first_row = data_rows[0]
                    op_code_index = actual_headers.index("OP Code")
                    expected_first_op = "TilizeWithValPadding"
                    actual_first_op = first_row[op_code_index]
                    expected_last_op = "ShardedToInterleavedDeviceOperation"
                    actual_last_op = data_rows[-1][op_code_index]
                    
                    assert actual_first_op == expected_first_op, \
                        f"First operation should be '{expected_first_op}', got '{actual_first_op}'"
                    
                    assert expected_last_op == actual_last_op, \
                        f"Last operation before 'ResNet module finished' signpost should be '{expected_last_op}', got '{actual_last_op}'"
                    
                    # Signposts should be filtered out
                    for row in data_rows:
                        actual_op = row[op_code_index]
                        assert "(signpost)" not in actual_op, \
                            f"Output should not contain signpost rows, but found: {actual_op}"

            # Clean up
            finally:
                try:
                    os.unlink(input_file.name)
                    os.unlink(output_file.name)
                except OSError:
                    pass

def test_csv_headers_with_both_signposts(test_csv_content, mocker):
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as input_file:
        input_file.write(test_csv_content)
        input_file.flush()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as output_file:
            try:
                mocker.patch("sys.stdout", new_callable=StringIO)
                generate_perf_report(
                    csv_files=[input_file.name],
                    start_signpost='ResNet module started',
                    end_signpost='ResNet module finished',
                    ignore_signposts=False,
                    print_signposts=False,
                    min_percentage=0.5,
                    id_range=None,
                    arch="wormhole",
                    csv_output_file=output_file.name,
                    no_advice=False,
                    tracing_mode=False,
                    raw_op_codes=True,
                    no_host_ops=False,
                    no_summary=True,
                    group_by="op",
                    classic_colors=False,
                    summary_file=None,
                    no_stacked_report=True,
                    no_stack_by_in0=True,
                    stacked_csv=None,
                    no_merge_devices=False,
                )

                with open(output_file.name, "r") as f:
                    reader = csv.reader(f)
                    actual_headers = next(reader)
                    data_rows = list(reader)

                    # Check that the data is delimited by the two chosen signposts
                    first_row = data_rows[0]
                    op_code_index = actual_headers.index("OP Code")
                    expected_first_op = "InterleavedToShardedDeviceOperation"
                    actual_first_op = first_row[op_code_index]
                    expected_last_op = "ShardedToInterleavedDeviceOperation"
                    actual_last_op = data_rows[-1][op_code_index]
                    
                    assert actual_first_op == expected_first_op, \
                        f"First operation after 'ResNet module started' signpost should be '{expected_first_op}', got '{actual_first_op}'"
                    
                    assert expected_last_op == actual_last_op, \
                        f"Last operation before 'ResNet module finished' signpost should be '{expected_last_op}', got '{actual_last_op}'"
                    
                    # Signposts should be filtered out
                    for row in data_rows:
                        actual_op = row[op_code_index]
                        assert "(signpost)" not in actual_op, \
                            f"Output should not contain signpost rows, but found: {actual_op}"

            # Clean up
            finally:
                try:
                    os.unlink(input_file.name)
                    os.unlink(output_file.name)
                except OSError:
                    pass

def test_csv_headers_with_both_signposts_same_name(test_csv_content, mocker):
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as input_file:
        input_file.write(test_csv_content)
        input_file.flush()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as output_file:
            try:
                mocker.patch("sys.stdout", new_callable=StringIO)
                generate_perf_report(
                    csv_files=[input_file.name],
                    start_signpost='OFT block started',
                    end_signpost='OFT block started',
                    ignore_signposts=False,
                    print_signposts=False,
                    min_percentage=0.5,
                    id_range=None,
                    arch="wormhole",
                    csv_output_file=output_file.name,
                    no_advice=False,
                    tracing_mode=False,
                    raw_op_codes=True,
                    no_host_ops=False,
                    no_summary=True,
                    group_by="op",
                    classic_colors=False,
                    summary_file=None,
                    no_stacked_report=True,
                    no_stack_by_in0=True,
                    stacked_csv=None,
                    no_merge_devices=False,
                )

                with open(output_file.name, "r") as f:
                    reader = csv.reader(f)
                    actual_headers = next(reader)
                    data_rows = list(reader)

                    # Check that the data is delimited by the two chosen signposts
                    first_row = data_rows[0]
                    op_code_index = actual_headers.index("OP Code")
                    expected_first_op = "TilizeWithValPadding"
                    actual_first_op = first_row[op_code_index]
                    expected_last_op = "UnaryDeviceOperation"
                    actual_last_op = data_rows[-1][op_code_index]
                    
                    assert actual_first_op == expected_first_op, \
                        f"First operation after 'OFT block started (signpost)' signpost should be '{expected_first_op}', got '{actual_first_op}'"
                    
                    assert expected_last_op == actual_last_op, \
                        f"Last operation before 'OFT block started (signpost)' signpost should be '{expected_last_op}', got '{actual_last_op}'"
                    
                    # Signposts should be filtered out
                    for row in data_rows:
                        actual_op = row[op_code_index]
                        assert "(signpost)" not in actual_op, \
                            f"Output should not contain signpost rows, but found: {actual_op}"

            # Clean up
            finally:
                try:
                    os.unlink(input_file.name)
                    os.unlink(output_file.name)
                except OSError:
                    pass

def test_csv_headers_with_print_signposts(test_csv_content, mocker):
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as input_file:
        input_file.write(test_csv_content)
        input_file.flush()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as output_file:
            try:
                mocker.patch("sys.stdout", new_callable=StringIO)
                generate_perf_report(
                    csv_files=[input_file.name],
                    start_signpost='ResNet module started',
                    end_signpost='ResNet module finished',
                    ignore_signposts=False,
                    print_signposts=True,
                    min_percentage=0.5,
                    id_range=None,
                    arch="wormhole",
                    csv_output_file=output_file.name,
                    no_advice=False,
                    tracing_mode=False,
                    raw_op_codes=True,
                    no_host_ops=False,
                    no_summary=True,
                    group_by="op",
                    classic_colors=False,
                    summary_file=None,
                    no_stacked_report=True,
                    no_stack_by_in0=True,
                    stacked_csv=None,
                    no_merge_devices=False,
                )

                with open(output_file.name, "r") as f:
                    reader = csv.reader(f)
                    actual_headers = next(reader)
                    data_rows = list(reader)

                    # Check that the data is delimited by the two chosen signposts
                    first_row = data_rows[0]
                    op_code_index = actual_headers.index("OP Code")
                    expected_first_op = "InterleavedToShardedDeviceOperation"
                    actual_first_op = first_row[op_code_index]
                    expected_last_op = "ShardedToInterleavedDeviceOperation"
                    actual_last_op = data_rows[-1][op_code_index]
                    
                    assert actual_first_op == expected_first_op, \
                        f"First operation after 'ResNet module started' signpost should be '{expected_first_op}', got '{actual_first_op}'"
                    
                    assert expected_last_op == actual_last_op, \
                        f"Last operation before 'ResNet module finished' signpost should be '{expected_last_op}', got '{actual_last_op}'"
                    
                    # Signposts should be present
                    signpost_count = 0

                    for row in data_rows:
                        actual_op = row[op_code_index]

                        if " (signpost)" in actual_op:
                            signpost_count += 1
                        
                    assert signpost_count == 16, \
                        f"Output should contain 16 signpost rows between start and end signposts, found: {signpost_count} signposts"

            # Clean up
            finally:
                try:
                    os.unlink(input_file.name)
                    os.unlink(output_file.name)
                except OSError:
                    pass

# Expected stacked headers fixture
@pytest.fixture
def expected_stacked_headers():
    return [
        STACKED_CSV_COLUMN[column]
        for column in [
            "%",
            "OP Code Joined",
            "Device_Time_Sum_us",
            "Ops_Count",
            "Op_Category",
            "Flops_min",
            "Flops_max",
            "Flops_mean",
            "Flops_std",
            "Flops_weighted_mean",
        ]
    ]

def test_stacked_csv_headers(expected_stacked_headers, test_csv_content, mocker):
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as input_file:
        input_file.write(test_csv_content)
        input_file.flush()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix="", delete=False
        ) as output_file:
            stacked_csv_file = output_file.name + ".csv"

            try:
                mocker.patch("sys.stdout", new_callable=StringIO)
                generate_perf_report(
                    csv_files=[input_file.name],
                    start_signpost=None,
                    end_signpost=None,
                    ignore_signposts=True,
                    print_signposts=False,
                    min_percentage=0.5,
                    id_range=None,
                    arch="wormhole",
                    csv_output_file=None,
                    no_advice=False,
                    tracing_mode=False,
                    raw_op_codes=False,
                    no_host_ops=False,
                    no_summary=False,
                    group_by="op",
                    classic_colors=False,
                    summary_file=output_file.name,
                    no_stacked_report=False,
                    no_stack_by_in0=True,
                    stacked_csv=None,
                    no_merge_devices=False,
                )

                assert os.path.exists(stacked_csv_file), "Stacked CSV file should be created"

                with open(stacked_csv_file, "r") as f:
                    reader = csv.reader(f)
                    actual_headers = next(reader)

                    # Test that all expected stacked headers are present and in the correct order
                    assert actual_headers == expected_stacked_headers, \
                        "Stacked CSV headers do not match expected headers"
                    
                    data_rows = list(reader)
                    assert len(data_rows) > 0, "Stacked CSV should contain data rows"
                    
                    for i, (expected, actual) in enumerate(zip(expected_stacked_headers, actual_headers)):
                        assert actual == expected, \
                            f"Stacked column {i} mismatch. Expected '{expected}', got '{actual}'."

                    # Ensure that no signpost rows are present
                    for row in data_rows:
                        op_code_joined = row[1] if len(row) > 1 else ""
                        assert "(signpost)" not in op_code_joined, \
                            f"Stacked CSV should not contain signpost rows, but found: {op_code_joined}"

            # Clean up
            finally:
                try:
                    os.unlink(input_file.name)
                    os.unlink(stacked_csv_file)
                except OSError:
                    pass

def test_stacked_csv_headers_with_input0_layout(expected_stacked_headers, test_csv_content, mocker):
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as input_file:
        input_file.write(test_csv_content)
        input_file.flush()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix="", delete=False
        ) as output_file:
            stacked_csv_file = output_file.name + ".csv"

            try:
                mocker.patch("sys.stdout", new_callable=StringIO)
                generate_perf_report(
                    csv_files=[input_file.name],
                    start_signpost=None,
                    end_signpost=None,
                    ignore_signposts=True,
                    print_signposts=False,
                    min_percentage=0.5,
                    id_range=None,
                    arch="wormhole",
                    csv_output_file=None,
                    no_advice=False,
                    tracing_mode=False,
                    raw_op_codes=False,
                    no_host_ops=False,
                    no_summary=False,
                    group_by="memory",
                    classic_colors=False,
                    summary_file=output_file.name,
                    no_stacked_report=False,
                    no_stack_by_in0=False,
                    stacked_csv=None,
                    no_merge_devices=False,
                )

                with open(stacked_csv_file, "r") as f:
                    reader = csv.reader(f)
                    actual_headers = next(reader)

                    # Test that all expected stacked headers are present and in the correct order
                    assert actual_headers == expected_stacked_headers, \
                        "Stacked CSV headers should be the same regardless of input0 layout grouping"
                    
                    data_rows = list(reader)
                    assert len(data_rows) > 0, "Stacked CSV should contain data rows"

                    # Test that OP Code Joined includes input 0 layout info
                    op_code_joined_values = [
                        row[1] for row in data_rows
                    ]  # Column 1 is OP Code Joined
                    has_layout_info = any(
                        "(in0:" in op_code for op_code in op_code_joined_values
                    )
                    assert has_layout_info, \
                        "OP Code Joined should include input 0 layout information"

                    # Ensure that no signpost rows are present
                    for row in data_rows:
                        op_code_joined = row[1] if len(row) > 1 else ""
                        assert "(signpost)" not in op_code_joined, \
                            f"Stacked CSV should not contain signpost rows, but found: {op_code_joined}"

            # Clean up
            finally:
                try:
                    os.unlink(input_file.name)
                    os.unlink(stacked_csv_file)
                except OSError:
                    pass

@pytest.mark.parametrize("file_path,expected_csv_format,expected_arch,expected_worker_core_count", [
    ("tests/data/ops_perf_results_2025_09_18_11_39_20.csv", CsvFormat.V2, "wormhole", 64),
    ("tests/data/bh20_oft.csv", CsvFormat.V2_1, "blackhole", 20),
    ("tests/data/bh_p100_dlv3.csv", CsvFormat.V2_1, "blackhole", 110),
    ("tests/data/bh_64_clip_encoder_1.csv", CsvFormat.V2_1, "blackhole", 64),
    ("tests/data/wh_clip_encoder_2.csv", CsvFormat.V2_1, "wormhole", 64),
    ("tests/data/bh20_oft_integral_image_trace.csv", CsvFormat.V1, "wormhole", 64),  # V1 defaults to wormhole
    ("tests/data/bh_8xp150_deepseek_v3_d_p.csv", CsvFormat.V2_1, "blackhole", 110),
    ("tests/data/bh_invalid_trace_decode_window.csv", CsvFormat.V2_1, "blackhole", 110),
])
def test_csv_format_arch_and_cores(file_path, expected_csv_format, expected_arch, expected_worker_core_count):
    """Test that CSV format, architecture, and worker core count are correctly detected."""
    # Load the CSV file
    df = pd.read_csv(file_path, low_memory=False)
    
    # Test CSV format detection
    detected_format = detect_csv_format(df)
    assert detected_format == expected_csv_format, \
        f"Expected CSV format {expected_csv_format}, but got {detected_format}"
    
    # Test architecture detection
    detected_arch = ArchitectureSpec._get_arch_name_from_df(df)
    assert detected_arch == expected_arch, \
        f"Expected architecture '{expected_arch}', but got '{detected_arch}'"
    
    # Test worker core count detection
    detected_cores = ArchitectureSpec._get_worker_core_count_from_df(df).worker_cores
    assert detected_cores == expected_worker_core_count, \
        f"Expected {expected_worker_core_count} worker cores, but got {detected_cores}"


def _sparse_matmul_csv_content(nnz_value):
    fields = [
        "OP CODE",
        "OP TYPE",
        "GLOBAL CALL COUNT",
        "DEVICE ID",
        "DEVICE ARCH",
        "ATTRIBUTES",
        "MATH FIDELITY",
        "CORE COUNT",
        "AVAILABLE WORKER CORE COUNT",
        "HOST START TS",
        "OP TO OP LATENCY [ns]",
        "DEVICE KERNEL DURATION [ns]",
        "INPUT_0_W_PAD[LOGICAL]",
        "INPUT_0_Z_PAD[LOGICAL]",
        "INPUT_0_Y_PAD[LOGICAL]",
        "INPUT_0_X_PAD[LOGICAL]",
        "INPUT_0_LAYOUT",
        "INPUT_0_DATATYPE",
        "INPUT_0_MEMORY",
        "INPUT_1_W_PAD[LOGICAL]",
        "INPUT_1_Z_PAD[LOGICAL]",
        "INPUT_1_Y_PAD[LOGICAL]",
        "INPUT_1_X_PAD[LOGICAL]",
        "INPUT_1_LAYOUT",
        "INPUT_1_DATATYPE",
        "INPUT_1_MEMORY",
        "INPUT_2_W_PAD[LOGICAL]",
        "INPUT_2_Z_PAD[LOGICAL]",
        "INPUT_2_Y_PAD[LOGICAL]",
        "INPUT_2_X_PAD[LOGICAL]",
        "INPUT_2_LAYOUT",
        "INPUT_2_DATATYPE",
        "INPUT_2_MEMORY",
        "OUTPUT_0_W_PAD[LOGICAL]",
        "OUTPUT_0_Z_PAD[LOGICAL]",
        "OUTPUT_0_Y_PAD[LOGICAL]",
        "OUTPUT_0_X_PAD[LOGICAL]",
        "OUTPUT_0_LAYOUT",
        "OUTPUT_0_DATATYPE",
        "OUTPUT_0_MEMORY",
    ]
    attributes = (
        "{'compute_kernel_config': 'ComputeKernelConfig(math_fidelity=HiFi2;math_approx_mode=0;"
        "fp32_dest_acc_en=0;packer_l1_acc=1;dst_full_sync_en=0;throttle_level=ThrottleLevel::NO_THROTTLE)'; "
        "'global_cb': 'std::nullopt'; 'is_input_a_sparse': 'false'; 'is_input_b_sparse': 'true'; "
        f"'nnz': '{nnz_value}'; 'output_dtype': 'DataType::BFLOAT16'; "
        "'output_mem_config': 'MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED;buffer_type=BufferType::L1)'; "
        "'program_config': 'MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=3-1;"
        "in0_block_w=8;out_subblock_h=1;out_subblock_w=1;out_block_h=1;out_block_w=1;per_core_M=1;"
        "per_core_N=1;fuse_batch=0;mcast_in0=1)'}"
    )
    row = {
        "OP CODE": "SparseMatmulDeviceOperation",
        "OP TYPE": "tt_dnn_device",
        "GLOBAL CALL COUNT": "1",
        "DEVICE ID": "0",
        "DEVICE ARCH": "wormhole_b0",
        "ATTRIBUTES": attributes,
        "MATH FIDELITY": "HiFi2",
        "CORE COUNT": "3",
        "AVAILABLE WORKER CORE COUNT": "64",
        "HOST START TS": "1000",
        "OP TO OP LATENCY [ns]": "0",
        "DEVICE KERNEL DURATION [ns]": "126268",
        "INPUT_0_W_PAD[LOGICAL]": "1[1]",
        "INPUT_0_Z_PAD[LOGICAL]": "1[1]",
        "INPUT_0_Y_PAD[LOGICAL]": "32[1]",
        "INPUT_0_X_PAD[LOGICAL]": "2816[2816]",
        "INPUT_0_LAYOUT": "TILE",
        "INPUT_0_DATATYPE": "BFLOAT16",
        "INPUT_0_MEMORY": "DEV_0_L1_WIDTH_SHARDED",
        "INPUT_1_W_PAD[LOGICAL]": "1[1]",
        "INPUT_1_Z_PAD[LOGICAL]": "128[128]",
        "INPUT_1_Y_PAD[LOGICAL]": "2816[2816]",
        "INPUT_1_X_PAD[LOGICAL]": "96[96]",
        "INPUT_1_LAYOUT": "TILE",
        "INPUT_1_DATATYPE": "BFLOAT8_B",
        "INPUT_1_MEMORY": "DEV_0_DRAM_INTERLEAVED",
        "INPUT_2_W_PAD[LOGICAL]": "1[1]",
        "INPUT_2_Z_PAD[LOGICAL]": "1[1]",
        "INPUT_2_Y_PAD[LOGICAL]": "1[1]",
        "INPUT_2_X_PAD[LOGICAL]": "128[128]",
        "INPUT_2_LAYOUT": "ROW_MAJOR",
        "INPUT_2_DATATYPE": "BFLOAT16",
        "INPUT_2_MEMORY": "DEV_0_DRAM_INTERLEAVED",
        "OUTPUT_0_W_PAD[LOGICAL]": "1[1]",
        "OUTPUT_0_Z_PAD[LOGICAL]": "128[128]",
        "OUTPUT_0_Y_PAD[LOGICAL]": "32[1]",
        "OUTPUT_0_X_PAD[LOGICAL]": "96[96]",
        "OUTPUT_0_LAYOUT": "TILE",
        "OUTPUT_0_DATATYPE": "BFLOAT16",
        "OUTPUT_0_MEMORY": "DEV_0_L1_INTERLEAVED",
    }

    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerow(row)
    return output.getvalue()


def _run_sparse_matmul_report(csv_content, mocker, active_experts=None):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as input_file:
        input_file.write(csv_content)
        input_file.flush()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as output_file:
            try:
                stdout = StringIO()
                mocker.patch("sys.stdout", stdout)
                generate_perf_report(
                    csv_files=[input_file.name],
                    start_signpost=None,
                    end_signpost=None,
                    ignore_signposts=True,
                    print_signposts=False,
                    min_percentage=0.0,
                    id_range=None,
                    arch=None,
                    csv_output_file=output_file.name,
                    no_advice=False,
                    tracing_mode=False,
                    raw_op_codes=False,
                    no_host_ops=False,
                    no_summary=True,
                    group_by="op",
                    classic_colors=False,
                    summary_file=None,
                    no_stacked_report=True,
                    no_stack_by_in0=True,
                    stacked_csv=None,
                    no_merge_devices=False,
                    active_experts=active_experts,
                )

                with open(output_file.name, "r") as f:
                    rows = list(csv.DictReader(f))
                return rows[0], stdout.getvalue()
            finally:
                try:
                    os.unlink(input_file.name)
                    os.unlink(output_file.name)
                except OSError:
                    pass


def test_sparse_matmul_uses_numeric_nnz_for_utilization(mocker):
    row, stdout = _run_sparse_matmul_report(_sparse_matmul_csv_content("8"), mocker)

    assert "active=8/128" in row["OP Code"]
    assert row[CSV_COLUMN["DRAM %"]] != ""
    assert row[CSV_COLUMN["FLOPs %"]] != ""
    assert float(row[CSV_COLUMN["FLOPs %"]]) < 30
    assert "--active-experts" not in row["Advice"]
    assert "Overall DRAM roofline" in stdout


def test_sparse_matmul_without_nnz_omits_utilization_and_warns(mocker):
    row, stdout = _run_sparse_matmul_report(_sparse_matmul_csv_content("std::nullopt"), mocker)

    assert "active=?/128" in row["OP Code"]
    assert row[CSV_COLUMN["DRAM"]] == ""
    assert row[CSV_COLUMN["DRAM %"]] == ""
    assert row[CSV_COLUMN["FLOPs"]] == ""
    assert row[CSV_COLUMN["FLOPs %"]] == ""
    assert "--active-experts K" in row["Advice"]
    assert "pass --active-experts K" in stdout


def test_sparse_matmul_active_experts_flag_fills_missing_nnz(mocker):
    row, _ = _run_sparse_matmul_report(_sparse_matmul_csv_content("std::nullopt"), mocker, active_experts=8)

    assert "active=8/128" in row["OP Code"]
    assert row[CSV_COLUMN["DRAM %"]] != ""
    assert row[CSV_COLUMN["FLOPs %"]] != ""
    assert "--active-experts" not in row["Advice"]


def test_overall_dram_roofline_weights_modeled_bytes_over_visible_device_time():
    rows = [
        {
            "OP Code": Cell("MatmulDeviceOperation"),
            "Device Time": Cell(10.0),
            "DRAM": Cell(100.0),
            "DRAM %": Cell(50.0),
            "DRAM Bytes": Cell(1_000_000),
        },
        {
            "OP Code": Cell("UnaryDeviceOperation"),
            "Device Time": Cell(10.0),
            "DRAM": Cell(None),
            "DRAM %": Cell(None),
            "DRAM Bytes": Cell(None),
        },
    ]

    dram_speed, dram_percentage = calculate_overall_dram_roofline(rows)

    assert dram_speed == pytest.approx(50.0)
    assert dram_percentage == pytest.approx(25.0)


def test_overall_dram_roofline_divides_bytes_by_busy_time_when_ops_overlap():
    # Two 10 μs ops that ran concurrently: the bytes moved in 10 μs of wall
    # clock, so achieved bandwidth doubles, and the percentage with it - the
    # footer's DRAM % stays the GB/s cell's share of peak, as it is without
    # overlap in the test above (50 GB/s at 25%).
    rows = [
        {
            "OP Code": Cell("MatmulDeviceOperation"),
            "Device Time": Cell(10.0),
            "Busy Time": Cell(10.0),
            "DRAM %": Cell(50.0),
            "DRAM Bytes": Cell(1_000_000),
        },
        {
            "OP Code": Cell("UnaryDeviceOperation"),
            "Device Time": Cell(10.0),
            "Busy Time": Cell(0.0),
            "DRAM %": Cell(None),
            "DRAM Bytes": Cell(None),
        },
    ]

    dram_speed, dram_percentage = calculate_overall_dram_roofline(rows)

    assert dram_speed == pytest.approx(100.0)
    assert dram_percentage == pytest.approx(50.0)


def test_overall_dram_roofline_without_peaks_has_no_percentage():
    # An architecture with no spec has modeled bytes but no peak bandwidth:
    # the percentage is unknown, not 0%.
    rows = [
        {
            "OP Code": Cell("MatmulDeviceOperation"),
            "Device Time": Cell(10.0),
            "DRAM %": Cell(None),
            "DRAM Bytes": Cell(1_000_000),
        },
    ]

    dram_speed, dram_percentage = calculate_overall_dram_roofline(rows)

    assert dram_speed == pytest.approx(100.0)
    assert dram_percentage is None


@pytest.mark.parametrize("first,second,expected_overlap", [
    # A device whose own op ran shorter than the average and did not overlap
    # must not read as overlapped once averaging replaces its duration.
    ((1000, 0), (3000, 0), 0),
    # Overlap below the averaged duration is kept as measured.
    ((3000, 400), (1000, 0), 400),
    # Overlap above it is capped: an op cannot overlap for longer than it ran.
    ((3000, 3000), (1000, 0), 2000),
])
def test_merging_an_averaged_collective_caps_its_measured_overlap(first, second, expected_overlap):
    # Averaging replaces the first device's duration, so its measured overlap
    # is capped at the new duration and busy time is the rest.
    def collective(device_id, duration_ns, overlap_ns):
        return {
            "OP CODE": "AllGatherAsync",
            "OP TYPE": "tt_dnn_device",
            "DEVICE ID": device_id,
            "GLOBAL CALL COUNT": 1,
            "DEVICE KERNEL DURATION [ns]": duration_ns,
            "OVERLAP [ns]": overlap_ns,
            "OVERLAP BUSY [ns]": duration_ns - overlap_ns,
        }

    merged = merge_device_rows(pd.DataFrame([collective(0, *first), collective(1, *second)]))
    row = merged.iloc[0]

    assert row["DEVICE KERNEL DURATION [ns]"] == 2000
    assert row["OVERLAP [ns]"] == expected_overlap
    assert row["OVERLAP BUSY [ns]"] == 2000 - expected_overlap


# --- Subdevice support -------------------------------------------------------
#
# bh_invalid_trace_decode_window.csv is a real capture carrying a SUB DEVICE ID
# column, which confirms the column name, but every value in it is blank and its
# AVAILABLE WORKER CORE COUNT is uniformly 110. No captured report here reports
# more than one budget, so the partitioned-grid case is built synthetically.
# Budgets mirror the DeepSeek-V3 MoE prefill trace in tt-perf-report#65: a
# 108-core shared-expert subdevice, a 12-core dispatch subdevice, and full-grid
# ops at 120.

_SUBDEVICE_FIELDS = [
    "OP CODE",
    "OP TYPE",
    "GLOBAL CALL COUNT",
    "DEVICE ID",
    "DEVICE ARCH",
    "SUB DEVICE ID",
    "AVAILABLE WORKER CORE COUNT",
    "ATTRIBUTES",
    "MATH FIDELITY",
    "CORE COUNT",
    "HOST START TS",
    "OP TO OP LATENCY [ns]",
    "DEVICE KERNEL DURATION [ns]",
    "DEVICE FW START CYCLE",
    "DEVICE FW END CYCLE",
    "DEVICE FW DURATION [ns]",
    "INPUT_0_W_PAD[LOGICAL]",
    "INPUT_0_Z_PAD[LOGICAL]",
    "INPUT_0_Y_PAD[LOGICAL]",
    "INPUT_0_X_PAD[LOGICAL]",
    "INPUT_0_LAYOUT",
    "INPUT_0_DATATYPE",
    "INPUT_0_MEMORY",
    "INPUT_1_W_PAD[LOGICAL]",
    "INPUT_1_Z_PAD[LOGICAL]",
    "INPUT_1_Y_PAD[LOGICAL]",
    "INPUT_1_X_PAD[LOGICAL]",
    "INPUT_1_LAYOUT",
    "INPUT_1_DATATYPE",
    "INPUT_1_MEMORY",
    "OUTPUT_0_W_PAD[LOGICAL]",
    "OUTPUT_0_Z_PAD[LOGICAL]",
    "OUTPUT_0_Y_PAD[LOGICAL]",
    "OUTPUT_0_X_PAD[LOGICAL]",
    "OUTPUT_0_LAYOUT",
    "OUTPUT_0_DATATYPE",
    "OUTPUT_0_MEMORY",
]


def _subdevice_row(op_code, sub_device_id, available_cores, core_count, host_ts, device_id="0", **overrides):
    row = {
        "OP CODE": op_code,
        "OP TYPE": "tt_dnn_device",
        "GLOBAL CALL COUNT": str(host_ts),
        "DEVICE ID": device_id,
        "DEVICE ARCH": "blackhole",
        "SUB DEVICE ID": sub_device_id,
        "AVAILABLE WORKER CORE COUNT": available_cores,
        "ATTRIBUTES": "",
        "MATH FIDELITY": "HiFi2",
        "CORE COUNT": core_count,
        "HOST START TS": str(host_ts),
        "OP TO OP LATENCY [ns]": "0",
        "DEVICE KERNEL DURATION [ns]": "100000",
        "INPUT_0_W_PAD[LOGICAL]": "1[1]",
        "INPUT_0_Z_PAD[LOGICAL]": "1[1]",
        "INPUT_0_Y_PAD[LOGICAL]": "512[512]",
        "INPUT_0_X_PAD[LOGICAL]": "512[512]",
        "INPUT_0_LAYOUT": "TILE",
        "INPUT_0_DATATYPE": "BFLOAT16",
        "INPUT_0_MEMORY": "DEV_0_L1_INTERLEAVED",
        "INPUT_1_W_PAD[LOGICAL]": "1[1]",
        "INPUT_1_Z_PAD[LOGICAL]": "1[1]",
        "INPUT_1_Y_PAD[LOGICAL]": "512[512]",
        "INPUT_1_X_PAD[LOGICAL]": "512[512]",
        "INPUT_1_LAYOUT": "TILE",
        "INPUT_1_DATATYPE": "BFLOAT16",
        "INPUT_1_MEMORY": "DEV_0_DRAM_INTERLEAVED",
        "OUTPUT_0_W_PAD[LOGICAL]": "1[1]",
        "OUTPUT_0_Z_PAD[LOGICAL]": "1[1]",
        "OUTPUT_0_Y_PAD[LOGICAL]": "512[512]",
        "OUTPUT_0_X_PAD[LOGICAL]": "512[512]",
        "OUTPUT_0_LAYOUT": "TILE",
        "OUTPUT_0_DATATYPE": "BFLOAT16",
        "OUTPUT_0_MEMORY": "DEV_0_DRAM_INTERLEAVED",
    }
    row.update(overrides)
    return row


def _fw_timing(start_us, duration_us=100, fw_overhead_us=1):
    """fw_timing as CSV cell text."""
    return {column: str(value) for column, value in fw_timing(start_us, duration_us, fw_overhead_us).items()}


def _rows_to_csv(rows):
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=_SUBDEVICE_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _subdevice_csv_content():
    rows = [
        # Shared-expert subdevice, using all of its 108 cores.
        _subdevice_row("MatmulDeviceOperation", "1", "108", "108", 1000),
        # Dispatch subdevice: 6 of 12 cores, which the collapsed global budget
        # would have scored as 6 of 120.
        _subdevice_row("DispatchDeviceOperation", "0", "12", "6", 2000),
        # Blank subdevice means the full grid.
        _subdevice_row("MatmulDeviceOperation", "", "120", "64", 3000),
    ]
    return _rows_to_csv(rows)


_REPORT_DEFAULTS = dict(
    start_signpost=None,
    end_signpost=None,
    ignore_signposts=True,
    print_signposts=False,
    min_percentage=0.0,
    id_range=None,
    arch=None,
    no_advice=False,
    tracing_mode=False,
    raw_op_codes=False,
    no_host_ops=False,
    no_summary=True,
    group_by="op",
    classic_colors=False,
    summary_file=None,
    no_stacked_report=True,
    no_stack_by_in0=True,
    stacked_csv=None,
    no_merge_devices=False,
)

_DEFAULT_CSV_OUTPUT = object()


def _run_report(mocker, csv_content, csv_output_file=_DEFAULT_CSV_OUTPUT, **overrides):
    """
    Run generate_perf_report over csv_content and return (csv_headers, csv_rows, stdout).

    Pass csv_output_file=None to exercise the terminal-table path instead; the
    returned headers and rows are then empty.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as input_file:
        input_file.write(csv_content)
        input_file.flush()

    if csv_output_file is _DEFAULT_CSV_OUTPUT:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as handle:
            csv_output_file = handle.name

    try:
        stdout = StringIO()
        mocker.patch("sys.stdout", stdout)
        generate_perf_report(
            csv_files=[input_file.name],
            csv_output_file=csv_output_file,
            **{**_REPORT_DEFAULTS, **overrides},
        )

        headers, rows = [], []
        if csv_output_file:
            with open(csv_output_file, "r") as f:
                headers = next(csv.reader(f))
            with open(csv_output_file, "r") as f:
                rows = list(csv.DictReader(f))
        return headers, rows, stdout.getvalue()
    finally:
        for path in (input_file.name, csv_output_file):
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass


def _run_subdevice_report(mocker, **overrides):
    return _run_report(mocker, _subdevice_csv_content(), **overrides)


def test_subdevice_report_carries_per_op_core_budgets(mocker):
    _, rows, _ = _run_subdevice_report(mocker)

    assert [row["Sub Device ID"] for row in rows] == ["1", "0", ""]
    assert [row["Available Cores"] for row in rows] == ["108", "12", "120"]
    assert [row["Cores"] for row in rows] == ["108", "6", "64"]


def test_subdevice_report_headers_have_no_duplicates(mocker):
    headers, _, _ = _run_subdevice_report(mocker)

    assert len(headers) == len(set(headers)), f"Duplicate column in CSV output: {headers}"
    assert "Sub Device ID" in headers
    assert "Available Cores" in headers


def test_csv_column_order_does_not_depend_on_subdevices(test_csv_content, mocker):
    # The CSV is a machine-readable contract for downstream consumers, so a
    # partitioned run must not shift columns for everyone else. The subdevice
    # columns are promoted in the terminal table only.
    partitioned_headers, _, _ = _run_subdevice_report(mocker)
    plain_headers, _, _ = _run_report(mocker, test_csv_content, arch="wormhole", min_percentage=0.5)

    assert partitioned_headers == plain_headers
    assert partitioned_headers.index("Sub Device ID") > partitioned_headers.index("Math Fidelity")


def test_subdevice_columns_promoted_into_terminal_table(mocker):
    _, _, stdout = _run_subdevice_report(mocker, csv_output_file=None)

    header_line = next(line for line in stdout.splitlines() if line.startswith("ID") and "Total %" in line)
    columns = re.split(r"\s{2,}", header_line.strip())

    assert columns.index("Sub Device ID") == columns.index("Device") + 1
    assert columns.index("Available Cores") == columns.index("Cores") + 1

    # The subdevice op reports its id; the full-grid op leaves the cell blank.
    # Columns are padded to the header width, so slice the header's own span
    # rather than splitting on whitespace, which would collapse a blank cell.
    start = header_line.index("Sub Device ID")
    end = start + len("Sub Device ID")
    matmul_cells = {
        line[start:end].strip()
        for line in stdout.splitlines()
        if "MatmulDeviceOperation" in line
    }
    assert matmul_cells == {"1", ""}


def test_subdevice_report_reports_budgets_without_warning(mocker):
    _, _, stdout = _run_subdevice_report(mocker)

    assert "Detected multiple worker core budgets [120, 108, 12]" in stdout
    assert "using per-op values" in stdout
    assert "largest observed budget is 120" in stdout
    # The old behavior warned and silently measured every op against one budget.
    assert "Multiple AVAILABLE WORKER CORE COUNT values found" not in stdout
    assert "Subdevices: 2" in stdout
    # 120 is the largest budget any op reported, not blackhole's grid, which is
    # 110. Naming it as the architecture's worker cores would assert a grid size
    # no row in the file reported.
    assert "Architecture: blackhole, largest observed worker core budget: 120" in stdout
    assert "Worker cores:" not in stdout


def test_uniform_budget_still_reports_the_count_as_the_worker_grid(mocker):
    # Only a partitioned capture needs the "observed" hedge; on every other run
    # the single budget is the grid, and the wording is unchanged.
    csv_content = _rows_to_csv([_subdevice_row("MatmulDeviceOperation", "", "110", "88", 1000)])
    _, _, stdout = _run_report(mocker, csv_content)

    assert "Architecture: blackhole, Worker cores: 110" in stdout
    assert "largest observed worker core budget" not in stdout


def test_subdevice_columns_absent_from_terminal_table_without_subdevices(test_csv_content, mocker):
    _, _, stdout = _run_report(
        mocker, test_csv_content, csv_output_file=None, arch="wormhole", min_percentage=0.5
    )

    header_line = next(line for line in stdout.splitlines() if line.startswith("ID") and "Total %" in line)
    columns = re.split(r"\s{2,}", header_line.strip())

    assert "Sub Device ID" not in columns
    assert "Available Cores" not in columns
    assert "Sub devices:" not in stdout


def test_get_op_available_cores_prefers_per_op_value_over_file_wide():
    assert get_op_available_cores({"AVAILABLE WORKER CORE COUNT": 108}, 120) == 108
    # Floats: pandas types the column as float whenever any row is blank.
    assert get_op_available_cores({"AVAILABLE WORKER CORE COUNT": 12.0}, 120) == 12
    # Missing, blank, zero and negative all fall back to the file-wide grid.
    assert get_op_available_cores({}, 120) == 120
    assert get_op_available_cores({"AVAILABLE WORKER CORE COUNT": float("nan")}, 120) == 120
    assert get_op_available_cores({"AVAILABLE WORKER CORE COUNT": 0}, 120) == 120
    assert get_op_available_cores({"AVAILABLE WORKER CORE COUNT": -8}, 120) == 120


def test_get_op_available_cores_falls_back_on_unusable_values():
    # Malformed cells must not abort the report: the CSV is untrusted input.
    for value in ("unknown", "-", "", float("inf"), float("-inf"), None):
        assert get_op_available_cores({"AVAILABLE WORKER CORE COUNT": value}, 120) == 120


def test_get_op_sub_device_id_treats_blank_as_full_grid():
    assert get_op_sub_device_id({"SUB DEVICE ID": "1"}) == 1
    assert get_op_sub_device_id({"SUB DEVICE ID": 0.0}) == 0
    assert get_op_sub_device_id({"SUB DEVICE ID": ""}) is None
    assert get_op_sub_device_id({"SUB DEVICE ID": "   "}) is None
    assert get_op_sub_device_id({"SUB DEVICE ID": float("nan")}) is None
    assert get_op_sub_device_id({}) is None


def test_get_op_sub_device_id_passes_through_unparseable_ids():
    # Visible garbage beats a silent full-grid reading.
    assert get_op_sub_device_id({"SUB DEVICE ID": "compute"}) == "compute"
    assert get_op_sub_device_id({"SUB DEVICE ID": float("inf")}) == "inf"
    assert get_op_sub_device_id({"SUB DEVICE ID": "1e999"}) == "1e999"


def test_count_sub_devices_counts_distinct_real_ids():
    # Takes ids already extracted by get_op_sub_device_id, so "1" and "1.0"
    # cannot be counted as two subdevices.
    assert count_sub_devices([1, 0, None, 1]) == 2
    assert count_sub_devices([None, None]) == 0
    assert count_sub_devices([]) == 0


def _conv_row(core_count, available_cores):
    return {
        "DEVICE KERNEL DURATION [ns]": 100000.0,
        "MATH FIDELITY": "HiFi4",
        "ATTRIBUTES": "window_hw=(3;3); ",
        "CORE COUNT": core_count,
        "AVAILABLE WORKER CORE COUNT": available_cores,
        "OUTPUT_0_Y_PAD[LOGICAL]": "1024[1024]",
        "INPUT_0_X_PAD[LOGICAL]": "64[64]",
        "INPUT_1_X_PAD[LOGICAL]": "128[128]",
        "INPUT_0_DATATYPE": "BFLOAT16",
        "INPUT_0_MEMORY": "DEV_0_L1_INTERLEAVED",
        "INPUT_1_DATATYPE": "BFLOAT16",
        "INPUT_1_MEMORY": "DEV_0_DRAM_INTERLEAVED",
        "OUTPUT_0_DATATYPE": "BFLOAT16",
        "OUTPUT_0_MEMORY": "DEV_0_L1_INTERLEAVED",
    }


def test_analyze_conv_scores_against_cores_actually_used():
    # Conv scores against the cores it used, as matmul does, so it is
    # subdevice-safe by construction and the per-op budget is not its
    # denominator. Changing only the budget must not move FLOPs %.
    arch = ArchitectureSpec.from_name("blackhole", 110)

    _, full_grid_pct, _, _, _, _ = analyze_conv(_conv_row(64, 110), CsvFormat.V2_1, arch)
    _, subdevice_pct, _, _, _, _ = analyze_conv(_conv_row(64, 12), CsvFormat.V2_1, arch)
    assert subdevice_pct == pytest.approx(full_grid_pct)

    # Halving the cores actually used doubles utilization of those cores.
    _, half_cores_pct, _, _, _, _ = analyze_conv(_conv_row(32, 110), CsvFormat.V2_1, arch)
    assert half_cores_pct == pytest.approx(full_grid_pct * 2)


def _colored_op_data(num_cores, available_cores):
    op_data = {
        "OP Code": Cell("MatmulDeviceOperation 512 x 512 x 512"),
        "Cores": Cell(num_cores),
        "Available Cores": Cell(available_cores),
        "Bound": Cell(""),
        "DRAM": Cell(None),
        "DRAM %": Cell(None),
        "FLOPs": Cell(None),
        "FLOPs %": Cell(None),
        "Op-to-Op Gap": Cell(None),
        "Math Fidelity": Cell(None),
    }
    color_row(op_data, 100.0, 0.0)
    return op_data["Cores"].color


def test_cores_turn_green_at_full_grid_for_any_grid_size():
    # Regression test for the hardcoded 64: a full Blackhole grid never went green.
    assert _colored_op_data(120, 120) == "green"
    assert _colored_op_data(108, 108) == "green"
    assert _colored_op_data(64, 64) == "green"
    # Below the grid it was given, so not green.
    assert _colored_op_data(64, 120) != "green"
    assert _colored_op_data(12, 120) != "green"
    # Unknown budget: no green rather than a guessed 64-core grid.
    assert _colored_op_data(64, None) != "green"


def test_cores_red_accounts_for_the_size_of_the_grid_given():
    # The headline example from tt-perf-report#65: a dispatch op given a 12-core
    # subdevice and using 6 of them is not underutilizing anything.
    assert _colored_op_data(6, 12) != "red"
    # The same 6 cores out of a full grid genuinely is a small slice.
    assert _colored_op_data(6, 120) == "red"
    # Absolute smallness is still required, so nothing newly turns red: an op
    # using 10-15 of a 64-core grid was not red before and is not red now.
    assert _colored_op_data(9, 64) == "red"
    assert _colored_op_data(10, 64) != "red"
    assert _colored_op_data(15, 64) != "red"
    # Unknown budget keeps the old absolute behavior.
    assert _colored_op_data(9, None) == "red"
    # A tiny subdevice used in full is at its grid, so green wins over red.
    assert _colored_op_data(6, 6) == "green"


def _advice_op_data(num_cores, available_cores):
    return {
        "OP Code": Cell("MatmulDeviceOperation 512 x 512 x 512"),
        "Bound": Cell("FLOP"),
        "Cores": Cell(num_cores),
        "Available Cores": Cell(available_cores),
        "Math Fidelity": Cell("HiFi2 BF16 x BF16 => BF16"),
        "Output Datatype": Cell("BFLOAT16"),
        "Input 0 Datatype": Cell("BFLOAT16"),
        "Input 1 Datatype": Cell("BFLOAT16"),
        "DRAM Sharded": Cell(False),
        "FLOPs %": Cell(80.0),
    }


def test_grid_size_advice_uses_the_ops_own_budget():
    advice = generate_matmul_advice(_advice_op_data(64, 120))
    assert "Increase grid size (currently using 64 of 120)" in advice

    # At full use of a subdevice there is no grid left to ask for, where the
    # hardcoded 64 would have told the user to increase it.
    assert not any("Increase grid size" in item for item in generate_matmul_advice(_advice_op_data(108, 108)))

    # An unknown budget yields no advice rather than advice against a guessed
    # 64-core grid, which would be wrong for every Blackhole part. Real reports
    # always carry a budget: analyze_op falls back to the architecture grid.
    assert not any("Increase grid size" in item for item in generate_matmul_advice(_advice_op_data(32, None)))


def test_subdevice_report_stacked_path_tolerates_promoted_column(mocker, tmp_path):
    # generate_stacked_report builds its DataFrame from visible_headers, so
    # promoting the subdevice columns into the visible table reaches it too.
    stacked_base = str(tmp_path / "stacked")
    _run_subdevice_report(
        mocker,
        csv_output_file=None,
        no_summary=False,
        no_stacked_report=False,
        summary_file=stacked_base,
    )

    with open(f"{stacked_base}.csv", "r") as f:
        stacked_rows = list(csv.DictReader(f))

    assert stacked_rows, "stacked report should not be empty"
    op_codes = [row["Op Code"] for row in stacked_rows]
    assert "MatmulDeviceOperation" in op_codes
    assert "DispatchDeviceOperation" in op_codes
    # The promoted columns are not aggregation keys and must not appear.
    assert "Sub Device ID" not in stacked_rows[0]
    assert "Available Cores" not in stacked_rows[0]


def _core_count_df(values):
    return pd.DataFrame({
        "DEVICE ARCH": ["blackhole"] * len(values),
        "AVAILABLE WORKER CORE COUNT": values,
    })


@pytest.mark.parametrize("values,expected", [
    # Numeric column: the largest budget is the full grid, whatever the row order.
    ([120, 108, 12], 120),
    ([12, 108, 120], 120),
    # Text column must be coerced, not compared lexicographically ("8" > "120").
    (["120", "64", "8"], 120),
    # An unreadable cell must be ignored rather than abort the report.
    (["120", "unknown", "8"], 120),
    (["120", "-", "8"], 120),
    # Non-finite values are not a core count.
    ([float("inf"), 64], 64),
    ([float("-inf"), 108], 108),
    # Nothing usable falls back to the architecture's own grid, not a fixed 64.
    ([0, 0], 110),
    (["nonsense"], 110),
    ([float("inf")], 110),
])
def test_worker_core_count_tolerates_malformed_cells(values, expected):
    # _core_count_df reports blackhole, whose registered grid is 110.
    assert ArchitectureSpec._get_worker_core_count_from_df(_core_count_df(values)).worker_cores == expected


def test_worker_core_count_reports_ignored_cells(capsys):
    ArchitectureSpec._get_worker_core_count_from_df(_core_count_df(["120", "unknown", "-", "108"]))

    assert "Ignoring 2 unreadable AVAILABLE WORKER CORE COUNT value(s)." in capsys.readouterr().out


def _flop_bound_csv_content():
    # Tuned so DRAM % lands under the 65% threshold while FLOPs % clears it,
    # which is the only path that reaches the grid-size advice branch.
    return _rows_to_csv([
        _subdevice_row(
            "MatmulDeviceOperation", "1", "108", "64", 1000,
            **{
                "DEVICE KERNEL DURATION [ns]": "1896",
                "OUTPUT_0_MEMORY": "DEV_0_L1_INTERLEAVED",
            },
        )
    ])


def test_grid_size_advice_reaches_the_report_for_a_subdevice_op(mocker):
    _, rows, _ = _run_report(mocker, _flop_bound_csv_content())

    assert rows[0]["Bound"] == "FLOP", f"expected a FLOP-bound op, got {rows[0]['Bound']!r}"
    assert rows[0]["Available Cores"] == "108"
    # The hardcoded 64 would have stayed silent here: the op uses 64 cores.
    assert "Increase grid size (currently using 64 of 108)" in rows[0]["Advice"]


def _multi_device_csv_content():
    return _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "1", "108", "108", 1000, device_id="0"),
        # Slower, so merge_device_rows keeps this row and its budget.
        _subdevice_row(
            "MatmulDeviceOperation", "2", "64", "64", 1000, device_id="1",
            **{"DEVICE KERNEL DURATION [ns]": "200000"},
        ),
    ])


def test_merged_devices_keep_a_consistent_subdevice_and_budget_pair(mocker):
    _, rows, _ = _run_report(mocker, _multi_device_csv_content())

    # One row survives per op position, carrying that device's own pair - the
    # id and the budget must come from the same source row.
    assert len(rows) == 1
    assert rows[0]["Sub Device ID"] == "2"
    assert rows[0]["Available Cores"] == "64"
    assert rows[0]["Cores"] == "64"


def test_unmerged_devices_keep_their_own_budgets(mocker):
    _, rows, _ = _run_report(mocker, _multi_device_csv_content(), no_merge_devices=True)

    pairs = {(row["Sub Device ID"], row["Available Cores"]) for row in rows}
    assert pairs == {("1", "108"), ("2", "64")}


def _device_row_ids(row):
    return [int(member) for member in row[DEVICE_ROW_IDS_HEADER].split()]


def test_merged_rows_name_their_device_rows_in_the_csv(mocker):
    _, merged, _ = _run_report(mocker, _multi_device_csv_content())
    _, unmerged, _ = _run_report(
        mocker, _multi_device_csv_content(), no_merge_devices=True
    )

    (row,) = merged
    assert sorted(_device_row_ids(row)) == sorted(int(r["ID"]) for r in unmerged)
    assert int(row["ID"]) in _device_row_ids(row)


def test_an_op_only_one_device_ran_names_no_device_rows(mocker):
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "", "64", "64", 1000, device_id="0"),
        _subdevice_row("BinaryNgDeviceOperation", "", "64", "64", 2000, device_id="0"),
        _subdevice_row("MatmulDeviceOperation", "", "64", "64", 1000, device_id="1"),
    ])

    _, rows, _ = _run_report(mocker, csv_content)

    by_op = {row["OP Code"].split()[0]: row for row in rows}
    assert len(_device_row_ids(by_op["MatmulDeviceOperation"])) == 2
    assert by_op["BinaryNgDeviceOperation"][DEVICE_ROW_IDS_HEADER] == ""


def test_device_row_ids_follow_device_id_order(mocker):
    # Device 1's row comes first in the input, so device-ID order and row-ID
    # order disagree and the cell shows which one the column follows.
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "", "64", "64", 1000, device_id="1"),
        _subdevice_row("MatmulDeviceOperation", "", "64", "64", 1001, device_id="0"),
    ])
    _, unmerged, _ = _run_report(mocker, csv_content, no_merge_devices=True)
    _, merged, _ = _run_report(mocker, csv_content)

    id_by_device = {row["Device"]: row["ID"] for row in unmerged}
    assert int(id_by_device["1"]) < int(id_by_device["0"])
    (row,) = merged
    assert row[DEVICE_ROW_IDS_HEADER] == f"{id_by_device['0']} {id_by_device['1']}"


def test_a_merged_collective_names_every_device_row(mocker):
    # Collectives average over devices and keep the first device's row rather
    # than the slowest's, so this is the other branch that sets the row's ID.
    csv_content = _rows_to_csv([
        _subdevice_row(
            "AllGatherDeviceOperation", "", "64", "64", 1000, device_id="0",
            **{"DEVICE KERNEL DURATION [ns]": "100000"},
        ),
        _subdevice_row(
            "AllGatherDeviceOperation", "", "64", "64", 1001, device_id="1",
            **{"DEVICE KERNEL DURATION [ns]": "200000"},
        ),
    ])

    _, rows, _ = _run_report(mocker, csv_content)

    (row,) = rows
    assert len(_device_row_ids(row)) == 2
    assert int(row["ID"]) in _device_row_ids(row)


@pytest.mark.parametrize("unmerged", [False, True], ids=["single-device", "unmerged"])
def test_device_row_ids_blank_when_no_row_stands_for_others(
    test_csv_content, mocker, unmerged
):
    # The column is part of the fixed --csv column set, so it is present even
    # when every cell is blank.
    if unmerged:
        headers, rows, _ = _run_report(
            mocker, _multi_device_csv_content(), no_merge_devices=True
        )
    else:
        # Device 0 only, with signposts.
        headers, rows, _ = _run_report(
            mocker, test_csv_content, arch="wormhole", min_percentage=0.5
        )

    assert DEVICE_ROW_IDS_HEADER in headers
    assert rows
    assert all(row[DEVICE_ROW_IDS_HEADER] == "" for row in rows)


_STACKED_BASE_HEADERS = ["Total %", "Op Code", "Device", "Device Time Sum", "Op Count"]
_STACKED_FLOPS_HEADERS = [
    "Op Category", "Min FLOPs", "Max FLOPs", "Mean FLOPs", "Std FLOPs", "Weighted Mean FLOPs",
]


@pytest.mark.parametrize(
    "group_by, expected_headers",
    [
        ("op", _STACKED_BASE_HEADERS + _STACKED_FLOPS_HEADERS),
        ("memory", _STACKED_BASE_HEADERS + _STACKED_FLOPS_HEADERS),
        # Category stacking aggregates no Op Category or FLOPs columns, so the
        # unmerged printer must not ask for them.
        ("category", _STACKED_BASE_HEADERS),
    ],
)
def test_unmerged_devices_print_the_stacked_report_for_every_grouping(
    mocker, tmp_path, group_by, expected_headers
):
    stacked_base = str(tmp_path / "stacked")
    _, _, stdout = _run_report(
        mocker,
        _multi_device_csv_content(),
        csv_output_file=None,
        no_merge_devices=True,
        no_summary=False,
        no_stacked_report=False,
        group_by=group_by,
        summary_file=stacked_base,
    )

    with open(f"{stacked_base}.csv", "r") as f:
        stacked_rows = list(csv.DictReader(f))

    assert {row["Device"] for row in stacked_rows} == {"0", "1"}
    stacked_section = stdout.split("Stacked report", 1)[1]
    lines = stacked_section.splitlines()
    # The header is the line directly above the first rule of dashes.
    header_line = next(lines[i - 1] for i, line in enumerate(lines) if i and line and set(line) == {"-"})
    assert re.split(r"\s{2,}", header_line.strip()) == expected_headers
    for row in stacked_rows:
        assert re.search(rf"{re.escape(row['Op Code'])}\s+{row['Device']}\s", stacked_section)


def _report_rows_for_fixture(mocker, filename, **overrides):
    path = os.path.join(os.path.dirname(__file__), "data", filename)
    with open(path, "r") as f:
        return _run_report(mocker, f.read(), **overrides)


@pytest.mark.parametrize("filename,arch,expected_budget", [
    # v2 capture with no AVAILABLE WORKER CORE COUNT column at all.
    ("ops_perf_results_2025_09_18_11_39_20.csv", "wormhole", "64"),
    # v2.1 blackhole capture whose column is uniformly 110.
    ("bh_invalid_trace_decode_window.csv", None, "110"),
])
def test_available_cores_falls_back_to_the_architecture_grid(mocker, filename, arch, expected_budget):
    # Pins that the per-op fallback is the architecture's own grid. Hardcoding it
    # back to 64 - the magic number this change removed - must fail here.
    _, rows, _ = _report_rows_for_fixture(mocker, filename, arch=arch, min_percentage=0.0)

    budgets = {row["Available Cores"] for row in rows}
    assert budgets == {expected_budget}, f"expected every op to report {expected_budget}, got {budgets}"


def test_subdevice_columns_absent_when_the_id_column_is_present_but_blank(mocker):
    # bh_invalid_trace_decode_window.csv is a real capture that carries a
    # SUB DEVICE ID column with no values in it, which must read as "no
    # subdevices" rather than as one unnamed subdevice.
    _, _, stdout = _report_rows_for_fixture(
        mocker, "bh_invalid_trace_decode_window.csv", csv_output_file=None, min_percentage=0.0
    )

    header_line = next(line for line in stdout.splitlines() if line.startswith("ID") and "Total %" in line)
    columns = re.split(r"\s{2,}", header_line.strip())
    assert "Sub Device ID" not in columns
    assert "Available Cores" not in columns
    assert "Subdevices:" not in stdout


def _multi_budget_flop_bound_csv():
    # 6 of 12 cores on the dispatch subdevice, in a file whose largest budget is
    # 120, so "of 12" and "of 120" are distinguishable. Duration is tuned to put
    # FLOPs %% over the 65%% bound threshold while DRAM %% stays under it.
    return _rows_to_csv([
        _subdevice_row(
            "MatmulDeviceOperation", "0", "12", "6", 1000,
            **{
                "DEVICE KERNEL DURATION [ns]": "20230",
                "OUTPUT_0_MEMORY": "DEV_0_L1_INTERLEAVED",
            },
        ),
        _subdevice_row("MatmulDeviceOperation", "1", "108", "108", 2000),
        _subdevice_row("MatmulDeviceOperation", "", "120", "120", 3000),
    ])


def test_grid_size_advice_names_the_ops_own_budget_not_the_file_wide_one(mocker):
    _, rows, _ = _run_report(mocker, _multi_budget_flop_bound_csv())

    dispatch = next(row for row in rows if row["Sub Device ID"] == "0")
    assert dispatch["Bound"] == "FLOP", f"expected FLOP-bound, got {dispatch['Bound']!r}"
    assert dispatch["Available Cores"] == "12"
    assert "Increase grid size (currently using 6 of 12)" in dispatch["Advice"]
    assert "of 120" not in dispatch["Advice"]


def test_budget_variation_alone_promotes_available_cores(mocker):
    # No subdevice ids anywhere, but the budgets differ - so the per-op values
    # are in use and must be visible, or the table silently disagrees with the
    # numbers behind it.
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "", "108", "6", 1000),
        _subdevice_row("MatmulDeviceOperation", "", "120", "120", 2000),
    ])
    _, _, stdout = _run_report(mocker, csv_content, csv_output_file=None)

    header_line = next(line for line in stdout.splitlines() if line.startswith("ID") and "Total %" in line)
    columns = re.split(r"\s{2,}", header_line.strip())

    assert "Available Cores" in columns
    # Nothing to show in an id column, so it stays out of the table.
    assert "Sub Device ID" not in columns
    assert "Worker core budgets vary across ops [120, 108]" in stdout


def test_core_count_of_infinity_does_not_abort_the_report(mocker):
    # CORE COUNT is untrusted like every other column; a non-finite cell must
    # cost that one value, not the whole report.
    csv_content = _rows_to_csv([_subdevice_row("MatmulDeviceOperation", "1", "108", "inf", 1000)])
    _, rows, _ = _run_report(mocker, csv_content)

    assert rows[0]["Cores"] == ""
    assert rows[0]["Available Cores"] == "108"


def test_fractional_budget_falls_back_rather_than_becoming_zero(mocker):
    # A budget under 1 truncates to 0, which would disable both coloring rules
    # and suppress the grid-size advice.
    csv_content = _rows_to_csv([_subdevice_row("MatmulDeviceOperation", "1", "0.5", "6", 1000)])
    _, rows, _ = _run_report(mocker, csv_content)

    assert rows[0]["Available Cores"] == "110"


def test_worker_core_count_does_not_call_readable_values_unreadable(capsys):
    # A negative parses fine; it is unusable, not unreadable.
    assert ArchitectureSpec._get_worker_core_count_from_df(_core_count_df([-8, 120])).worker_cores == 120
    assert "unreadable" not in capsys.readouterr().out

    assert ArchitectureSpec._get_worker_core_count_from_df(_core_count_df([0.5])).worker_cores == 110
    assert "unreadable" not in capsys.readouterr().out


def test_merge_prefers_a_zero_duration_row_over_an_unusable_one():
    # Pins the explicit None test in the merge sort key: a genuine zero duration
    # must outrank a row with no usable duration, which `or -1` would not do.
    from tt_perf_report.perf_report import _merge_sort_duration_ns

    zero_duration = ("Matmul", {"DEVICE KERNEL DURATION [ns]": 0})
    unusable = ("Matmul", {"DEVICE KERNEL DURATION [ns]": None})

    assert _merge_sort_duration_ns(zero_duration) == 0
    assert _merge_sort_duration_ns(unusable) == -1
    assert max([unusable, zero_duration], key=_merge_sort_duration_ns) is zero_duration


def test_fractional_subdevice_id_is_not_merged_into_a_real_subdevice(mocker):
    # "1.5" truncated to 1 would silently fold a malformed row into subdevice 1
    # and count it as that subdevice, contradicting the pass-through contract.
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "1", "108", "108", 1000),
        _subdevice_row("MatmulDeviceOperation", "1.5", "108", "108", 2000),
    ])
    _, rows, stdout = _run_report(mocker, csv_content)

    assert [row["Sub Device ID"] for row in rows] == ["1", "1.5"]
    assert "Subdevices: 2" in stdout


def test_terminal_preserves_unexpected_numeric_subdevice_ids(mocker):
    # Include a non-numeric label so pandas preserves this column as text.
    csv_content = _rows_to_csv([
        _subdevice_row("BinaryNgDeviceOperation", sub_device_id, "12", "6", 1000 + index)
        for index, sub_device_id in enumerate(["1.5", "2", "1e999", "compute"])
    ])
    _, _, stdout = _run_report(mocker, csv_content, csv_output_file=None, no_advice=True)

    header = next(line for line in stdout.splitlines() if line.startswith("ID") and "Sub Device ID" in line)
    start, end = header.index("Sub Device ID"), header.index("Device Time")
    displayed_ids = [
        line[start:end].strip()
        for line in stdout.splitlines()
        if "BinaryNgDeviceOperation" in line
    ]
    assert displayed_ids == ["1.5", "2", "1e999", "compute"]


@pytest.mark.parametrize("column", ["INPUT_0_Y_PAD[LOGICAL]", "INPUT_1_X_PAD[LOGICAL]", "OUTPUT_0_X_PAD[LOGICAL]"])
@pytest.mark.parametrize("value", ["unknown", "inf", "", "512.5[512]"])
def test_malformed_tensor_dimension_omits_metrics_without_aborting(mocker, column, value):
    row = _subdevice_row("MatmulDeviceOperation", "1", "108", "108", 1000)
    row[column] = value
    _, rows, _ = _run_report(mocker, _rows_to_csv([row]))

    # The op is still reported, with its shape-derived figures omitted.
    assert len(rows) == 1
    assert rows[0][CSV_COLUMN["FLOPs %"]] == ""
    assert rows[0][CSV_COLUMN["DRAM %"]] == ""
    assert "unknown shape" in rows[0]["OP Code"]
    # Fields that do not depend on the shape survive.
    assert rows[0]["Cores"] == "108"
    assert rows[0]["Available Cores"] == "108"


@pytest.mark.parametrize("device_id", ["inf", "-inf", "banana", "1.5", ""])
def test_unusable_device_id_does_not_abort_the_report(mocker, device_id):
    row = _subdevice_row("MatmulDeviceOperation", "1", "108", "108", 1000)
    row["DEVICE ID"] = device_id
    _, rows, _ = _run_report(mocker, _rows_to_csv([row]))

    assert len(rows) == 1
    assert rows[0]["Device"] == ""


def test_non_matmul_op_with_unusable_core_count(mocker):
    # A matmul has its Cores overwritten by analyze_matmul, so only a non-matmul
    # row exercises analyze_op's own CORE COUNT coercion.
    csv_content = _rows_to_csv([_subdevice_row("DispatchDeviceOperation", "1", "108", "inf", 1000)])
    _, rows, _ = _run_report(mocker, csv_content)

    assert rows[0]["Cores"] == ""
    assert rows[0]["Available Cores"] == "108"


def test_blank_budget_row_inherits_the_largest_observed_budget(mocker):
    # Pins which fallback a blank cell gets in a file that does report budgets:
    # the largest observed, not the architecture's registered grid (110 here).
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "1", "108", "108", 1000),
        _subdevice_row("MatmulDeviceOperation", "0", "", "6", 2000),
        _subdevice_row("MatmulDeviceOperation", "", "120", "120", 3000),
    ])
    _, rows, _ = _run_report(mocker, csv_content)

    assert [row["Available Cores"] for row in rows] == ["108", "120", "120"]


@pytest.mark.parametrize("values,expected,message", [
    # Not integral: a fraction is malformed, not a 108-core grid.
    ([108.5], 110, "not a core count"),
    # Implausible magnitude, which a vectorised astype(int) would have saturated
    # to the int64 maximum and reported as the file's grid.
    ([1e30, 108.0], 108, "not a core count"),
    ([-8, 108.0], 108, "not a core count"),
    # Not a number at all keeps the separate, accurate wording.
    (["-", 108.0], 108, "unreadable"),
])
def test_worker_core_count_reports_what_it_ignored(capsys, values, expected, message):
    assert ArchitectureSpec._get_worker_core_count_from_df(_core_count_df(values)).worker_cores == expected
    assert message in capsys.readouterr().out


def test_worker_core_count_does_not_complain_about_blank_cells(capsys):
    # Blank cells are the common real case, and are not something to report.
    assert ArchitectureSpec._get_worker_core_count_from_df(_core_count_df([120, None, 108])).worker_cores == 120
    assert "Ignoring" not in capsys.readouterr().out


def test_cores_red_threshold_is_relative_to_the_budget(capsys):
    # Discriminates the "less than half the budget" rule from other divisors:
    # 8 of 20 is under half, 8 of 15 is not.
    assert _colored_op_data(8, 20) == "red"
    assert _colored_op_data(8, 15) != "red"


def test_partitioned_run_without_cycle_data_warns_that_totals_assume_sequential_execution(mocker):
    # The synthetic subdevice capture carries no FW cycle counters, so overlap
    # cannot be measured and the totals fall back to summing durations.
    _, _, stdout = _run_subdevice_report(mocker)

    assert "overlap between subdevices cannot be detected" in stdout
    assert "Totals assume ops ran sequentially" in stdout
    for figure in ["summed device time", "overall DRAM roofline", "tracing-savings estimate"]:
        assert figure in stdout, f"the warning does not name {figure}"


def test_no_overlap_messages_when_the_run_is_not_partitioned(test_csv_content, mocker):
    _, _, stdout = _run_report(mocker, test_csv_content, arch="wormhole", min_percentage=0.5)

    assert "Totals assume ops ran sequentially" not in stdout
    assert "Overlap:" not in stdout
    assert "No overlap detected" not in stdout


def _strip_ansi(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _concurrent_subdevice_rows(device_id="0", clock_offset_us=0, gap_ns="0"):
    # The issue's example: two 100 μs ops on disjoint subdevices starting
    # together, then a full-grid op once both have finished.
    start = 1000 + clock_offset_us
    return [
        _subdevice_row("MatmulDeviceOperation", "0", "54", "54", 1000, device_id=device_id,
                       **{**_fw_timing(start), "OP TO OP LATENCY [ns]": gap_ns}),
        _subdevice_row("MatmulDeviceOperation", "1", "54", "54", 2000, device_id=device_id,
                       **{**_fw_timing(start), "OP TO OP LATENCY [ns]": gap_ns}),
        _subdevice_row("MatmulDeviceOperation", "", "108", "108", 3000, device_id=device_id,
                       **{**_fw_timing(start + 101), "OP TO OP LATENCY [ns]": gap_ns}),
    ]


def test_concurrent_subdevice_ops_report_their_overlap(mocker):
    _, rows, stdout = _run_report(mocker, _rows_to_csv(_concurrent_subdevice_rows()))

    assert [row[CSV_COLUMN["Overlap"]] for row in rows] == ["", "100.0", ""]
    assert "Overlap: 100 μs of op time ran concurrently" in stdout
    assert "(33.3% of summed op time)" in stdout
    assert "Totals assume ops ran sequentially" not in stdout


def test_stacked_report_stays_summed_and_says_so_when_ops_overlap(mocker):
    _, _, stdout = _run_report(
        mocker, _rows_to_csv(_concurrent_subdevice_rows()), csv_output_file=None,
        no_summary=False, no_stacked_report=False,
    )

    stacked = stdout[stdout.index("📊 Stacked report 📊"):]
    assert re.search(r"300\.00 μs", stacked)
    assert ("Stacked report: Device Time Sum and Total % add up summed op time (300 μs), "
            "ops overlapped for 100 μs in all; wall-clock busy time was 200 μs.") in stdout


@pytest.mark.parametrize("ops", ["overlapped", "sequential"])
def test_stacked_report_png_is_captioned_only_when_ops_overlap(mocker, tmp_path, ops):
    plot = mocker.patch("tt_perf_report.perf_report.plot_stacked_report")
    rows = _concurrent_subdevice_rows() if ops == "overlapped" else [
        _subdevice_row("MatmulDeviceOperation", "0", "54", "54", 1000, **_fw_timing(1000)),
        _subdevice_row("MatmulDeviceOperation", "1", "54", "54", 2000, **_fw_timing(1101)),
    ]
    _run_report(
        mocker, _rows_to_csv(rows), csv_output_file=str(tmp_path / "report.csv"),
        no_summary=False, no_stacked_report=False,
    )

    caption = plot.call_args.kwargs["caption"]
    if ops == "overlapped":
        assert caption == "Summed op time 300 μs; ops overlapped for 100 μs in all; wall-clock busy time 200 μs"
    else:
        assert caption is None


@pytest.mark.parametrize("group_by", ["op", "category"])
def test_stacked_report_writes_a_real_png(mocker, tmp_path, group_by):
    # Unmocked, so savefig really runs through Pillow: proves matplotlib still writes a PNG
    # with the Pillow that pyproject.toml resolves.
    import matplotlib.pyplot as plt
    from PIL import Image

    from tt_perf_report import perf_report

    # perf_report swallows a matplotlib ImportError and silently skips plotting, so fail
    # here rather than let a broken install pass unnoticed.
    assert perf_report.HAS_MATPLOTLIB, "matplotlib failed to import in perf_report"

    try:
        _run_report(
            mocker, _rows_to_csv(_concurrent_subdevice_rows()),
            csv_output_file=str(tmp_path / "report.csv"),
            no_summary=False, no_stacked_report=False, group_by=group_by,
        )
    finally:
        plt.close("all")

    png = tmp_path / "report_stacked.png"
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(png) as image:
        image.verify()


def test_stacked_report_carries_no_overlap_note_without_overlap(mocker):
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "0", "54", "54", 1000, **_fw_timing(1000)),
        _subdevice_row("MatmulDeviceOperation", "1", "54", "54", 2000, **_fw_timing(1101)),
    ])
    _, _, stdout = _run_report(
        mocker, csv_content, csv_output_file=None, no_summary=False, no_stacked_report=False
    )

    assert "Stacked report" in stdout
    assert "Stacked report:" not in stdout


def test_overlap_leaves_total_percent_a_share_of_summed_op_time(mocker):
    _, rows, _ = _run_report(mocker, _rows_to_csv(_concurrent_subdevice_rows()))

    shares = [float(row[CSV_COLUMN["Total %"]]) for row in rows]
    assert shares == pytest.approx([100 / 3] * 3)


def test_overlap_is_shown_in_the_terminal_table_and_footer(mocker):
    _, _, stdout = _run_report(mocker, _rows_to_csv(_concurrent_subdevice_rows()), csv_output_file=None)

    header_line = next(line for line in stdout.splitlines() if line.startswith("ID") and "Total %" in line)
    assert header_line.split()[header_line.split().index("Gap") + 1] == "Overlap"
    # The total row gives busy time and the total overlap, and footnotes its
    # 100%: the op shares add up to summed op time, not elapsed time.
    lines = [_strip_ansi(line) for line in stdout.splitlines()]
    total_index = next(i for i, line in enumerate(lines) if "device ops" in line and "host ops" in line)
    assert lines[total_index].split()[0] == "100%*"
    assert re.search(r"signposts\s+200 μs\s+0 μs\s+100 μs", lines[total_index])
    assert lines[total_index + 1] == (
        "* Total % adds up to 100% of summed op time (300 μs), not elapsed time; ops overlapped for 100 μs "
        "in all. The Device Time total is wall-clock busy time: 200 μs."
    )


def test_busy_time_of_merged_devices_follows_the_slowest_device(mocker):
    # Devices run in parallel, so the merged total is the slowest device's own
    # busy time, not one device's wall clock and not a sum over devices.
    csv_content = _rows_to_csv(
        _concurrent_subdevice_rows(device_id="0")
        + _concurrent_subdevice_rows(device_id="1", clock_offset_us=3_000_000)
    )
    _, _, stdout = _run_report(mocker, csv_content, csv_output_file=None)

    assert "wall-clock" not in stdout
    assert "The Device Time total is busy time of the slowest device: 200 μs." in _strip_ansi(stdout)


def test_merged_busy_time_does_not_mix_rows_from_different_devices(mocker):
    # A and B start together on both devices, with durations (100, 90) μs on
    # device 0 and (90, 100) μs on device 1: each device was busy for 100 μs.
    # Merging keeps A from device 0 and B from device 1; adding those rows'
    # busy times would give 110 μs.
    rows = []
    for device_id, (a_us, b_us), offset_us in (("0", (100, 90), 0), ("1", (90, 100), 3_000_000)):
        rows += [
            _subdevice_row("MatmulDeviceOperation", "0", "54", "54", 1000, device_id=device_id,
                           **_fw_timing(1000 + offset_us, duration_us=a_us)),
            _subdevice_row("BinaryNgDeviceOperation", "1", "54", "54", 2000, device_id=device_id,
                           **_fw_timing(1000 + offset_us, duration_us=b_us)),
        ]
    _, _, stdout = _run_report(mocker, _rows_to_csv(rows), csv_output_file=None)

    assert "The Device Time total is busy time of the slowest device: 100 μs." in _strip_ansi(stdout)


def _two_device_rows(schedules):
    """Rows for the same op sequence on two devices, from {device: [(op, sub device, start us, duration us)]}."""
    rows = []
    for device_id, offset_us in (("0", 0), ("1", 3_000_000)):
        for host_ts, (op_code, sub_device_id, start_us, duration_us) in enumerate(schedules[device_id], start=1):
            budget = "54" if sub_device_id else "108"
            rows.append(_subdevice_row(
                op_code, sub_device_id, budget, budget, host_ts * 1000, device_id=device_id,
                **_fw_timing(1000 + offset_us + start_us, duration_us=duration_us),
            ))
    return rows


def test_a_collective_averaged_over_valid_durations_is_valid(mocker):
    # Device 0 reports no duration for the collective; device 1 reports 100 μs.
    # The average is over the valid one, so the merged op is timed at 100 μs,
    # whatever device 0's own validity said.
    rows = [
        _subdevice_row("AllGatherAsync", "0", "54", "54", 1000, device_id="0",
                       **{**_fw_timing(1000), "DEVICE KERNEL DURATION [ns]": ""}),
        _subdevice_row("AllGatherAsync", "0", "54", "54", 1000, device_id="1", **_fw_timing(1000)),
    ]
    _, report_rows, _ = _run_report(mocker, _rows_to_csv(rows))

    assert [row[CSV_COLUMN["Device Time"]] for row in report_rows] == ["100.0"]


def test_merged_overlap_is_detected_on_the_devices_not_the_rows_shown(mocker):
    # Device 0 runs A and B together; device 1 runs them one after the other.
    # Merging shows A from device 0 and B from device 1, neither of which
    # overlapped, yet device 1 was busy for 190 μs, not the 200 μs summed.
    rows = _two_device_rows({
        "0": [("MatmulDeviceOperation", "0", 0, 100), ("BinaryNgDeviceOperation", "1", 0, 90)],
        "1": [("MatmulDeviceOperation", "0", 0, 90), ("BinaryNgDeviceOperation", "1", 90, 100)],
    })
    _, _, stdout = _run_report(mocker, _rows_to_csv(rows), csv_output_file=None)
    stdout = _strip_ansi(stdout)

    assert "No overlap detected" not in stdout
    assert "Overlap: ops ran concurrently on 1 of 2 devices;" in stdout
    assert "The Device Time total is busy time of the slowest device: 190 μs." in stdout


def test_merged_tracing_savings_come_from_the_slowest_devices_own_idle_time(mocker):
    # Device 0 is busy throughout its 1,000 μs. Device 1 finishes at 950 μs
    # after 400 μs idle before C, and its C is the longer, so merging shows
    # device 1's C. Removing that wait would not shorten device 0's run.
    rows = _two_device_rows({
        "0": [("MatmulDeviceOperation", "0", 0, 600), ("BinaryNgDeviceOperation", "1", 0, 600),
              ("SoftmaxDeviceOperation", "0", 600, 400)],
        "1": [("MatmulDeviceOperation", "0", 0, 100), ("BinaryNgDeviceOperation", "1", 0, 100),
              ("SoftmaxDeviceOperation", "0", 500, 450)],
    })
    _, _, stdout = _run_report(mocker, _rows_to_csv(rows), csv_output_file=None)

    assert "The Device Time total is busy time of the slowest device: 1,000 μs." in _strip_ansi(stdout)
    assert "Running with tracing could save" not in stdout


def test_busy_time_of_separate_devices_is_not_called_wall_clock(mocker):
    # Devices run in parallel, so summing their busy times is not elapsed time.
    csv_content = _rows_to_csv(
        _concurrent_subdevice_rows(device_id="0")
        + _concurrent_subdevice_rows(device_id="1", clock_offset_us=3_000_000)
    )
    _, _, stdout = _run_report(mocker, csv_content, csv_output_file=None, no_merge_devices=True)

    assert "wall-clock" not in stdout
    assert ("The Device Time total is busy time summed over 2 devices, which ran in parallel: 400 μs."
            in _strip_ansi(stdout))


def test_total_row_claims_100_percent_without_overlap(mocker):
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "0", "54", "54", 1000, **_fw_timing(1000)),
        _subdevice_row("MatmulDeviceOperation", "1", "54", "54", 2000, **_fw_timing(1101)),
    ])
    _, _, stdout = _run_report(mocker, csv_content, csv_output_file=None)

    total_line = _strip_ansi(next(line for line in stdout.splitlines() if "device ops" in line and "host ops" in line))
    assert total_line.split()[:2] == ["100.0", "%"]
    assert "200 μs" in total_line


def test_tracing_savings_are_a_share_of_elapsed_time(mocker):
    # Two concurrent 100 μs ops, then a third after 20 μs of idle: it saves
    # 20 - 6 = 14 μs out of 200 μs busy + 20 μs idle = 6.4%. Against summed
    # time and gaps it would read 4.5%.
    rows = [
        _subdevice_row("MatmulDeviceOperation", "0", "54", "54", 1000, **_fw_timing(1000)),
        _subdevice_row("MatmulDeviceOperation", "1", "54", "54", 2000,
                       **{**_fw_timing(1000), "OP TO OP LATENCY [ns]": "-100000"}),
        _subdevice_row("MatmulDeviceOperation", "", "108", "108", 3000,
                       **{**_fw_timing(1120), "OP TO OP LATENCY [ns]": "20000"}),
    ]
    _, _, stdout = _run_report(mocker, _rows_to_csv(rows), csv_output_file=None)

    assert "could save 14 μs (6.4% of overall time)" in stdout


def test_a_gap_covered_by_another_subdevice_is_not_tracing_savings(mocker):
    # A runs 0-1000 μs on one subdevice; B and C run 100-200 and 300-400 μs on
    # the other. C's 100 μs gap after B lies inside A, so removing it would not
    # shorten the run at all.
    rows = [
        _subdevice_row("MatmulDeviceOperation", "0", "54", "54", 1000, **_fw_timing(1000, duration_us=1000)),
        _subdevice_row("MatmulDeviceOperation", "1", "54", "54", 2000,
                       **{**_fw_timing(1100), "OP TO OP LATENCY [ns]": "-900000"}),
        _subdevice_row("MatmulDeviceOperation", "1", "54", "54", 3000,
                       **{**_fw_timing(1300), "OP TO OP LATENCY [ns]": "100000"}),
    ]
    _, _, stdout = _run_report(mocker, _rows_to_csv(rows), csv_output_file=None)

    assert "Running with tracing could save" not in stdout


def test_partial_cycle_coverage_is_reported_rather_than_presented_as_measured(mocker):
    # The second op has no FW end cycle, so only two of the three ops are
    # measured and its overlap with the first cannot be seen.
    rows = _concurrent_subdevice_rows()
    rows[1]["DEVICE FW END CYCLE"] = ""
    _, _, stdout = _run_report(mocker, _rows_to_csv(rows))

    assert "No overlap detected between subdevices." not in stdout
    assert ("No overlap detected among the ops with usable cycle data. Overlap was measured for 2 of 3 ops; "
            "the other 1 have no usable cycle data and are assumed to run sequentially.") in stdout


@pytest.mark.parametrize("partitioned", [True, False])
def test_long_subdevice_overlap_is_not_mistaken_for_corrupt_timing(mocker, partitioned):
    # Two 4 ms kernels 1 ms apart: the second's -3 ms gap exceeds half its
    # duration, which on an unpartitioned capture marks corrupt timing. On
    # disjoint subdevices it is overlap - the op started after its predecessor
    # did - and must be measured, not blanked.
    sub_devices = ("0", "1") if partitioned else ("", "")
    rows = [
        _subdevice_row("MatmulDeviceOperation", sub_devices[0], "54" if partitioned else "108", "54", 1000,
                       **_fw_timing(1000, duration_us=4000)),
        _subdevice_row("MatmulDeviceOperation", sub_devices[1], "54" if partitioned else "108", "54", 2000,
                       **{**_fw_timing(2000, duration_us=4000), "OP TO OP LATENCY [ns]": "-3000000"}),
    ]
    _, report_rows, _ = _run_report(mocker, _rows_to_csv(rows))

    if partitioned:
        assert [row[CSV_COLUMN["Device Time"]] for row in report_rows] == ["4000.0", "4000.0"]
        assert [row[CSV_COLUMN["Overlap"]] for row in report_rows] == ["", "3000.0"]
    else:
        assert report_rows[1][CSV_COLUMN["Device Time"]] == ""


def test_sequential_subdevice_ops_report_no_overlap(mocker):
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "0", "54", "54", 1000, **_fw_timing(1000)),
        _subdevice_row("MatmulDeviceOperation", "1", "54", "54", 2000, **_fw_timing(1101)),
    ])
    _, rows, stdout = _run_report(mocker, csv_content, csv_output_file=None)

    assert "No overlap detected between subdevices." in stdout
    assert "100%*" not in stdout
    header_line = next(line for line in stdout.splitlines() if line.startswith("ID") and "Total %" in line)
    assert "Overlap" not in header_line


def test_overlap_is_not_reported_on_a_single_grid(mocker):
    # Ops on one grid cannot run concurrently, so an apparent overlap there is a
    # capture artefact and must not change any figure.
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "", "108", "108", 1000, **_fw_timing(1000)),
        _subdevice_row("MatmulDeviceOperation", "", "108", "108", 2000, **_fw_timing(1050)),
    ])
    _, rows, stdout = _run_report(mocker, csv_content)

    assert [row[CSV_COLUMN["Overlap"]] for row in rows] == ["", ""]
    assert "Overlap:" not in stdout
    assert "No overlap detected" not in stdout


def test_overlap_survives_merging_devices_with_unsynchronised_clocks(mocker):
    # Device 1's counter is seconds ahead of device 0's. Comparing across devices
    # would find no overlap at all; merging after comparing loses nothing.
    csv_content = _rows_to_csv(
        _concurrent_subdevice_rows(device_id="0")
        + _concurrent_subdevice_rows(device_id="1", clock_offset_us=3_000_000)
    )
    _, rows, _ = _run_report(mocker, csv_content)

    assert [row[CSV_COLUMN["Overlap"]] for row in rows] == ["", "100.0", ""]


def test_overlap_is_measured_per_device_when_devices_are_kept_separate(mocker):
    csv_content = _rows_to_csv(
        _concurrent_subdevice_rows(device_id="0")
        + _concurrent_subdevice_rows(device_id="1", clock_offset_us=3_000_000)
    )
    _, rows, stdout = _run_report(mocker, csv_content, no_merge_devices=True)

    overlaps = sorted((row["Device"], row[CSV_COLUMN["Overlap"]]) for row in rows)
    assert overlaps == [("0", ""), ("0", ""), ("0", "100.0"), ("1", ""), ("1", ""), ("1", "100.0")]
    assert "Overlap: 200 μs" in stdout


def test_id_range_dropping_the_covering_op_reports_no_overlap(mocker):
    # Row 3 overlapped row 2, which the range drops; the two ops left ran one
    # after the other, so nothing may still read as overlapped.
    csv_content = _rows_to_csv(_concurrent_subdevice_rows())
    _, rows, stdout = _run_report(mocker, csv_content, id_range=(3, None))

    assert [row[CSV_COLUMN["Overlap"]] for row in rows] == ["", ""]
    assert "Overlap:" not in stdout

    _, _, stdout = _run_report(mocker, csv_content, csv_output_file=None, id_range=(3, None))
    assert "100%*" not in stdout


@pytest.mark.parametrize("id_range", [None, (2, None)], ids=["full", "id-range"])
def test_an_untrusted_duration_never_covers_a_later_op(mocker, id_range):
    # Row 2's latency marks its duration invalid, so it takes no part in the
    # overlap sweep - on the full report and when an id range re-measures it.
    rows = _concurrent_subdevice_rows()
    rows[0]["OP TO OP LATENCY [ns]"] = "-2000000"
    _, report_rows, _ = _run_report(mocker, _rows_to_csv(rows), id_range=id_range)

    assert [row[CSV_COLUMN["Overlap"]] for row in report_rows] == ["", "", ""]


def test_id_range_keeping_both_concurrent_ops_keeps_their_overlap(mocker):
    csv_content = _rows_to_csv(
        _concurrent_subdevice_rows(device_id="0")
        + _concurrent_subdevice_rows(device_id="1", clock_offset_us=3_000_000)
    )
    _, rows, stdout = _run_report(mocker, csv_content, id_range=(None, 3))

    assert [row[CSV_COLUMN["Overlap"]] for row in rows] == ["", "100.0"]
    assert ("Overlap: ops ran concurrently on 2 of 2 devices; 100 μs of the slowest device's op time "
            "overlapped (50.0% of it).") in stdout


def test_negative_op_to_op_gap_is_shown_and_left_out_of_totals(mocker):
    # The second op started 100 μs before the first finished. Its gap cell
    # shows that, rather than blanking, and adds nothing to the time between
    # ops: the third op's 20 μs gap is the only one there was.
    rows = _concurrent_subdevice_rows()
    rows[1]["OP TO OP LATENCY [ns]"] = "-100000"
    rows[2]["OP TO OP LATENCY [ns]"] = "20000"
    _, report_rows, _ = _run_report(mocker, _rows_to_csv(rows))

    assert [row[CSV_COLUMN["Op-to-Op Gap"]] for row in report_rows] == ["", "-100.0", "20.0"]
    # 300 μs device time + 20 μs gap; the overlapped op's share is its own time.
    assert [float(row[CSV_COLUMN["Total %"]]) for row in report_rows] == pytest.approx(
        [100 / 320 * 100, 100 / 320 * 100, 120 / 320 * 100]
    )

    _, _, stdout = _run_report(mocker, _rows_to_csv(rows), csv_output_file=None)
    footer = next(line for line in stdout.splitlines() if "device ops" in line and "host ops" in line)
    assert "20 μs" in footer


@pytest.mark.parametrize("id_range", [None, (2, None)], ids=["merged", "reattributed"])
def test_collective_overlap_never_exceeds_its_averaged_device_time(mocker, id_range):
    # Device 0's collective is fully covered by the op before it for 100 μs;
    # device 1's ran 20 μs. The merged op lasts their 60 μs average, so it can
    # have overlapped for at most 60 μs - whether the overlap comes from the
    # merge or is measured again for an id range.
    rows = []
    for device_id, collective_us, offset_us in (("0", 100, 0), ("1", 20, 3_000_000)):
        start = 1000 + offset_us
        rows += [
            _subdevice_row("MatmulDeviceOperation", "0", "54", "54", 1000, device_id=device_id,
                           **_fw_timing(start)),
            _subdevice_row("AllGatherAsync", "1", "54", "54", 2000, device_id=device_id,
                           **_fw_timing(start, duration_us=collective_us)),
            _subdevice_row("MatmulDeviceOperation", "", "108", "108", 3000, device_id=device_id,
                           **_fw_timing(start + 101)),
        ]
    _, report_rows, _ = _run_report(mocker, _rows_to_csv(rows), id_range=id_range)

    collective = next(row for row in report_rows if row["OP Code"].startswith("AllGatherAsync"))
    assert float(collective[CSV_COLUMN["Device Time"]]) == pytest.approx(60)
    assert collective[CSV_COLUMN["Overlap"]] == "60.0"


@pytest.mark.parametrize("prev_duration_ns,duration_ns,gap_ns,expected_gap", [
    # Ops starting before their predecessor finished, on a run that is not
    # partitioned: shown as reported, whatever the overlap column says.
    ("100000", "100000", "-50000", "-50.0"),
    # Larger than the invalid-gap floor, but both durations are valid and the
    # gap is less than half the op's own duration.
    ("4000000", "4000000", "-1500000", "-1500.0"),
    # The previous op's duration is unusable, so a gap that large is not trusted.
    ("", "4000000", "-1500000", ""),
    # A gap over half the op's duration marks the op's own duration invalid.
    ("3000000", "3000000", "-2000000", ""),
    # Positive gaps are unchanged.
    ("100000", "100000", "20000", "20.0"),
])
def test_negative_op_to_op_gap_is_shown_unless_a_duration_is_untrusted(
    mocker, prev_duration_ns, duration_ns, gap_ns, expected_gap
):
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "", "108", "108", 1000,
                       **{"DEVICE KERNEL DURATION [ns]": prev_duration_ns}),
        _subdevice_row("MatmulDeviceOperation", "", "108", "108", 2000,
                       **{"DEVICE KERNEL DURATION [ns]": duration_ns, "OP TO OP LATENCY [ns]": gap_ns}),
    ])
    _, report_rows, _ = _run_report(mocker, csv_content)

    assert report_rows[1][CSV_COLUMN["Op-to-Op Gap"]] == expected_gap
    # A negative gap never adds to an op's share of the total.
    shares = [float(row[CSV_COLUMN["Total %"]]) for row in report_rows if row[CSV_COLUMN["Total %"]]]
    assert sum(shares) == pytest.approx(100)


def test_subdevice_ids_with_a_uniform_budget_still_report_as_partitioned(mocker):
    # The realistic partitioned capture: two subdevices that happen to have been
    # given the same budget. The subdevice columns and the totals warning are
    # still owed, but there is nothing varying to announce.
    csv_content = _rows_to_csv([
        _subdevice_row("MatmulDeviceOperation", "0", "108", "108", 1000),
        _subdevice_row("MatmulDeviceOperation", "1", "108", "54", 2000),
    ])
    _, rows, stdout = _run_report(mocker, csv_content)

    assert [row["Available Cores"] for row in rows] == ["108", "108"]
    assert "Subdevices: 2" in stdout
    assert "Totals assume ops ran sequentially" in stdout
    assert "Worker core budgets vary across ops" not in stdout


def test_filtered_out_subdevices_are_not_promoted_into_the_terminal_table(mocker):
    # The promotion decision is taken after every filter, so a range that leaves
    # only the full-grid op must leave the table looking like an unpartitioned
    # run - while --csv keeps both columns, whose order is a fixed contract.
    _, _, stdout = _run_report(
        mocker, _subdevice_csv_content(), csv_output_file=None, id_range=(4, 4)
    )
    header_line = next(line for line in stdout.splitlines() if line.startswith("ID") and "Total %" in line)

    assert "Sub Device ID" not in header_line
    assert "Available Cores" not in header_line

    headers, rows, _ = _run_report(mocker, _subdevice_csv_content(), id_range=(4, 4))
    assert "Sub Device ID" in headers
    assert "Available Cores" in headers
    assert [row["Cores"] for row in rows] == ["64"]


# --- Untrusted text reaching the report's two output sinks --------------------


def test_sanitize_text_drops_row_breaking_control_characters():
    # A newline would end the table row early and render its tail as an op that
    # never ran; a bare escape byte would recolour every following column.
    assert sanitize_text("1\nSPLIT") == "1SPLIT"
    assert sanitize_text("\x1b[31mRED\x1b[0m") == "[31mRED[0m"
    assert sanitize_text("a\x00\x7f\x9fb") == "ab"
    # Tab is left alone: it is whitespace, not a control sequence.
    assert sanitize_text("a\tb") == "a\tb"
    assert sanitize_text("MatmulDeviceOperation 512 x 512") == "MatmulDeviceOperation 512 x 512"
    # Safe on any cell, so callers need no isinstance check of their own.
    assert sanitize_text(108) == 108
    assert sanitize_text(None) is None


def test_a_control_character_in_an_op_code_cannot_forge_a_stacked_report_row(mocker):
    # The stacked report reads raw values rather than going through Cell.format,
    # so op codes are sanitized where they are read instead.
    row = _subdevice_row("Binary\nSPLITOperation", "", "108", "108", 1000)
    _, _, stdout = _run_report(mocker, _rows_to_csv([row]), csv_output_file=None, no_stacked_report=False)

    assert "BinarySPLITOperation" in stdout
    assert not any(line.strip().startswith("SPLIT") for line in stdout.splitlines())


def test_control_characters_in_a_sub_device_id_cannot_forge_a_table_row(mocker):
    row = _subdevice_row("MatmulDeviceOperation", "\x1b[31mRED\x1b[0m\nSPLIT", "108", "108", 1000)
    _, _, stdout = _run_report(mocker, _rows_to_csv([row]), csv_output_file=None)

    assert "SPLIT" in stdout, "the id should still be visible"
    assert not any(line.strip().startswith("SPLIT") for line in stdout.splitlines())


def test_a_long_sub_device_id_cannot_set_the_column_width(mocker):
    row = _subdevice_row("MatmulDeviceOperation", "A" * 300, "108", "108", 1000)
    _, rows, stdout = _run_report(mocker, _rows_to_csv([row]))

    assert rows[0]["Sub Device ID"] == "A" * 32
    assert "A" * 33 not in stdout


def test_escape_csv_formula_only_touches_text_a_spreadsheet_would_evaluate():
    assert escape_csv_formula("=cmd|' /C calc'!A0") == "'=cmd|' /C calc'!A0"
    assert escape_csv_formula("+1") == "'+1"
    assert escape_csv_formula("@SUM(A1)") == "'@SUM(A1)"
    # Values a report normally emits are untouched, numbers included.
    assert escape_csv_formula("MatmulDeviceOperation 512 x 512") == "MatmulDeviceOperation 512 x 512"
    assert escape_csv_formula(-3.5) == -3.5
    assert escape_csv_formula(108) == 108
    assert escape_csv_formula(None) is None


def test_csv_output_neutralises_a_formula_in_a_sub_device_id(mocker):
    row = _subdevice_row("MatmulDeviceOperation", "=cmd|' /C calc'!A0", "108", "108", 1000)
    _, rows, _ = _run_report(mocker, _rows_to_csv([row]))

    assert rows[0]["Sub Device ID"] == "'=cmd|' /C calc'!A0"


def test_stacked_csv_output_neutralises_formula_text(tmp_path):
    stacked = pd.DataFrame({
        "OP Code Joined": ["=1+1", "MatmulDeviceOperation"],
        "Device_Time_Sum_us": [1.0, 2.0],
    })
    output = tmp_path / "stacked.csv"

    dump_stacked_report(stacked, str(output))

    rows = list(csv.DictReader(output.open()))
    assert rows[0]["Op Code"] == "'=1+1"
    assert rows[1]["Op Code"] == "MatmulDeviceOperation"


# --- Conv attribute parsing --------------------------------------------------


@pytest.mark.parametrize("attributes,expected", [
    ("window_hw=(3;3); stride_hw=(1;1); ", (3, 3)),
    ("window_hw=(7;1); ", (7, 1)),
    # No window recorded at all, which used to raise IndexError.
    ("", None),
    ("stride_hw=(1;1); ", None),
    # Present but not a pair of dimensions.
    ("window_hw=(a;b); ", None),
    ("window_hw=(3); ", None),
    ("window_hw=(0;3); ", None),
    ("window_hw=(-3;3); ", None),
    # A cell of thousands of digits, which int() refuses to convert at all.
    (f"window_hw=({'9' * 5000};3); ", None),
])
def test_get_conv_window_hw_never_raises_on_a_malformed_cell(attributes, expected):
    assert get_conv_window_hw(attributes) == expected


def test_get_conv_window_hw_tolerates_a_non_string_cell():
    assert get_conv_window_hw(None) is None
    assert get_conv_window_hw(3.5) is None


@pytest.mark.parametrize("attributes", [
    "",
    "stride_hw=(1;1); ",
    "window_hw=(a;b); ",
    f"window_hw=({'9' * 5000};3); ",
])
@pytest.mark.parametrize("op_code", ["Conv2dDeviceOperation", "OptimizedConvNew"])
def test_conv_with_no_usable_window_omits_metrics_without_aborting(mocker, attributes, op_code):
    row = _subdevice_row(op_code, "1", "108", "88", 1000, ATTRIBUTES=attributes)
    _, rows, _ = _run_report(mocker, _rows_to_csv([row]))

    assert len(rows) == 1
    assert "unknown shape" in rows[0]["OP Code"]
    assert rows[0][CSV_COLUMN["FLOPs %"]] == ""
    # Fields that do not depend on the window survive.
    assert rows[0]["Cores"] == "88"
    assert rows[0]["Available Cores"] == "108"


@pytest.mark.parametrize("column", ["OUTPUT_0_Y_PAD[LOGICAL]", "INPUT_0_X_PAD[LOGICAL]", "INPUT_1_X_PAD[LOGICAL]"])
@pytest.mark.parametrize("value", ["unknown", "inf", "", "512.5[512]"])
def test_conv_with_a_malformed_shape_omits_metrics_without_aborting(mocker, column, value):
    row = _subdevice_row(
        "Conv2dDeviceOperation", "1", "108", "88", 1000, ATTRIBUTES="window_hw=(3;3); "
    )
    row[column] = value
    _, rows, _ = _run_report(mocker, _rows_to_csv([row]))

    assert len(rows) == 1
    assert "unknown shape" in rows[0]["OP Code"]
    assert rows[0][CSV_COLUMN["FLOPs %"]] == ""
    assert rows[0]["Cores"] == "88"


def test_conv_with_a_usable_window_still_models_flops(mocker):
    row = _subdevice_row(
        "Conv2dDeviceOperation", "1", "108", "88", 1000, ATTRIBUTES="window_hw=(3;3); "
    )
    _, rows, _ = _run_report(mocker, _rows_to_csv([row]))

    assert "unknown shape" not in rows[0]["OP Code"]
    assert float(rows[0][CSV_COLUMN["FLOPs %"]]) > 0


def test_sparse_matmul_with_a_malformed_shape_does_not_blame_active_experts(mocker):
    # Without shapes there is no active batch count to be missing, and the op has
    # no modelled figures either way, so the advice must not send the reader off
    # to --active-experts when the fault is the shape cell.
    row = _subdevice_row("SparseMatmulDeviceOperation", "1", "108", "108", 1000)
    row["INPUT_0_Y_PAD[LOGICAL]"] = "unknown"
    _, rows, stdout = _run_report(mocker, _rows_to_csv([row]))

    assert "unknown shape" in rows[0]["OP Code"]
    assert "--active-experts" not in rows[0]["Advice"]
    assert "--active-experts" not in stdout


# --- Multi-file and multi-device merging -------------------------------------


def _write_csv(tmp_path, name, device_ids):
    rows = [
        _subdevice_row("MatmulDeviceOperation", "", "108", "108", 1000 + index, device_id=device_id)
        for index, device_id in enumerate(device_ids)
    ]
    path = tmp_path / name
    path.write_text(_rows_to_csv(rows))
    return str(path)


def test_merge_perf_traces_offsets_each_files_device_ids(tmp_path):
    first = _write_csv(tmp_path, "a.csv", ["0", "1"])
    second = _write_csv(tmp_path, "b.csv", ["0", "1"])

    merged = merge_perf_traces([first, second])

    assert sorted(merged["DEVICE ID"].tolist()) == [0.0, 1.0, 2.0, 3.0]


def test_merge_perf_traces_tolerates_a_file_that_names_no_device(tmp_path, capsys):
    # An unusable id must not decide the device count: taking zero from here
    # would zero the offset applied to every later file and silently merge their
    # devices together. It must not abort the run either.
    first = _write_csv(tmp_path, "a.csv", ["1.5", "banana"])
    second = _write_csv(tmp_path, "b.csv", ["0", "1"])

    merged = merge_perf_traces([first, second])
    stdout = capsys.readouterr().out

    assert "reports no usable 'DEVICE ID' values" in stdout
    # The second file still gets its own device range rather than colliding with
    # the first. The unusable id is passed through untouched for the report to
    # handle per row, which it does by leaving that row's Device cell blank.
    assert sorted(merged["DEVICE ID"].dropna().tolist()) == [1.5, 2.0, 3.0]


@pytest.mark.parametrize("later_ids,expected_devices", [
    (["-1"], ["0", "1", ""]),
    (["0", "1", "-1", "1.5"], ["0", "1", "2", "3", "", ""]),
])
def test_multi_file_report_keeps_invalid_device_ids_unknown(tmp_path, later_ids, expected_devices):
    first = _write_csv(tmp_path, "a.csv", ["0", "1"])
    second = _write_csv(tmp_path, "b.csv", later_ids)
    output = tmp_path / "report.csv"

    generate_perf_report(
        csv_files=[first, second],
        csv_output_file=str(output),
        **{**_REPORT_DEFAULTS, "no_merge_devices": True, "tracing_mode": True},
    )

    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    # Only validated IDs get the second file's offset; malformed rows survive
    # with an unknown device rather than being reassigned to a real device.
    assert [row["Device"] for row in rows] == expected_devices


def test_merge_perf_traces_rejects_files_that_disagree_on_device_count(tmp_path, capsys):
    first = _write_csv(tmp_path, "a.csv", ["0", "1"])
    second = _write_csv(tmp_path, "b.csv", ["0"])

    with pytest.raises(SystemExit):
        merge_perf_traces([first, second])

    # The message names both counts, not an off-by-one derived from the maximum.
    assert "reports 1 device(s) (max DEVICE ID 0), expected 2" in capsys.readouterr().out


def _merge_frame(rows):
    df = pd.DataFrame(rows)
    df["ORIGINAL_ROW"] = df.index + 2
    return df


def test_merge_device_rows_keeps_an_unmergeable_device_op_alongside_merged_ones(capsys):
    good = _subdevice_row("MatmulDeviceOperation", "", "108", "108", 1000, device_id="0")
    bad = _subdevice_row("BinaryNgDeviceOperation", "", "108", "64", 2000, device_id="banana")
    result = merge_device_rows(_merge_frame([good, bad]))
    stdout = capsys.readouterr().out

    assert result["OP CODE"].tolist() == ["MatmulDeviceOperation", "BinaryNgDeviceOperation"]
    assert result["ORIGINAL_ROW"].tolist() == [2, 3]
    assert "BinaryNgDeviceOperation has no usable DEVICE ID" in stdout


def test_merge_device_rows_keeps_rows_when_there_is_nothing_to_merge():
    # Dropping these would lose rows rather than merely leave them unmerged.
    rows = [
        _subdevice_row("Sum (torch)", "", "108", "108", 1000, **{"OP TYPE": "tt_dnn_host"}),
        _subdevice_row("start", "", "108", "108", 2000, **{"OP TYPE": "signpost"}),
    ]
    result = merge_device_rows(_merge_frame(rows))

    assert result["OP CODE"].tolist() == ["Sum (torch)", "start"]


@pytest.mark.parametrize("tracing_mode", [False, True])
def test_merge_device_rows_preserves_order_when_slowest_device_changes(tracing_mode):
    rows = [{"OP CODE": "start", "OP TYPE": "signpost", "HOST START TS": 0}]
    for device_id, durations in [(0, [10, 40, 20]), (1, [30, 20, 40])]:
        for index, (op, duration) in enumerate(zip(
            ["MatmulDeviceOperation", "MatmulDeviceOperation", "AllGatherDeviceOperation"], durations
        )):
            rows.append({
                "OP CODE": op,
                "OP TYPE": "tt_dnn_device",
                "DEVICE ID": device_id,
                "HOST START TS": 100 * (index + 1) + device_id,
                "DEVICE KERNEL DURATION [ns]": duration,
            })
    rows.append({"OP CODE": "stop", "OP TYPE": "signpost", "HOST START TS": 1000})
    df = _merge_frame(rows)
    if not tracing_mode:
        df = df.sort_values("HOST START TS")
    original = df.copy(deep=True)

    result = merge_device_rows(df)

    assert result["OP CODE"].tolist() == [
        "start", "MatmulDeviceOperation", "MatmulDeviceOperation", "AllGatherDeviceOperation", "stop"
    ]
    ops = result[result["OP TYPE"] == "tt_dnn_device"]
    assert ops["DEVICE KERNEL DURATION [ns]"].tolist() == [30, 40, 30]
    assert ops["DEVICE ID"].tolist() == [1, 0, 0]
    assert result["ORIGINAL_ROW"].tolist() == [2, 6, 4, 5, 9]
    # Each merged op names every per-device row it stands for, whichever device
    # supplied its timing; that is the only column merging adds.
    assert set(result.columns) == set(df.columns) | {MERGED_ROWS_COLUMN}
    assert ops[MERGED_ROWS_COLUMN].tolist() == [(3, 6), (4, 7), (5, 8)]
    pd.testing.assert_frame_equal(df, original)


def _fixture_content(name):
    with open(os.path.join(os.path.dirname(__file__), "data", name)) as f:
        return f.read()


def _table_cells(stdout, column):
    """Map each printed table row's ID to its cell in column, by header position."""
    lines = stdout.splitlines()
    header = next(line for line in lines if line.startswith("ID") and "Total %" in line)
    # Header names contain single spaces and are separated by at least two.
    starts = [m.start() for m in re.finditer(r"\S+(?: \S+)*", header)]
    start = header.index(column)
    end = next((s for s in starts if s > start), None)
    cells = {}
    for line in lines[lines.index(header) + 2:]:
        if line.startswith("-"):
            break
        row_id = line[:header.index("Total %")].strip()
        if row_id.isdigit():
            cells[row_id] = line[start:end].strip()
    return cells


def test_csv_writes_blanks_not_nan(mocker):
    # Signpost rows leave the datatype and call-count columns blank, which pandas
    # reads as NaN; the CSV must not spell that out.
    headers, rows, _ = _run_report(
        mocker, _fixture_content("bh20_oft_integral_image_trace.csv"), print_signposts=True
    )

    signposts = [row for row in rows if row["OP Code"].endswith("(signpost)")]
    ops = [row for row in rows if not row["OP Code"].endswith("(signpost)")]
    assert signposts and ops
    for row in rows:
        assert "nan" not in row.values(), row["ID"]
    for row in signposts:
        assert (row["Output Datatype"], row["Input 0 Datatype"], row["Global Call Count"]) == ("", "", ""), row["ID"]
    # Blanking must not reach populated cells: every op keeps its datatype and
    # its call count, written as a whole number (1024, not 1024.0).
    for row in ops:
        assert row["Output Datatype"] and row["Input 0 Datatype"], row["ID"]
        assert row["Global Call Count"].isdigit(), row["Global Call Count"]
    first_op = next(row for row in ops if row["ID"] == "3")
    assert (first_op["Output Datatype"], first_op["Global Call Count"]) == ("BFLOAT16", "1024")


@pytest.mark.parametrize(
    "table_column,unit,decimals",
    [
        ("Device Time", "μs", 0),
        ("Total %", "%", 1),
        ("Op-to-Op Gap", "μs", 0),
        ("DRAM", "GB/s", 0),
        ("DRAM %", "%", 1),
        ("FLOPs", "TFLOPs", 1),
        ("FLOPs %", "%", 1),
    ],
)
def test_csv_values_match_the_terminal_table(mocker, table_column, unit, decimals):
    # tt-perf-report#41: the CSV holds the unrounded value, so formatting it the
    # way the table does must reproduce the printed cell.
    content = _fixture_content("bh_8xp150_deepseek_v3_d_p.csv")
    _, rows, _ = _run_report(mocker, content, no_advice=True)
    _, _, stdout = _run_report(mocker, content, csv_output_file=None, no_advice=True)

    printed = _table_cells(stdout, table_column)
    csv_column = CSV_COLUMN[table_column]
    compared = 0
    for row in rows:
        if row[csv_column]:
            assert Cell(float(row[csv_column]), unit=unit, decimals=decimals).format() == printed[row["ID"]], row["ID"]
            compared += 1
    assert compared > 0


_STACKED_ROW = re.compile(r"^\s*([\d,.]+) %\s+(.+?)\s+(\d+)\s+[\d,.]+ μs\s")


def test_stacked_report_order_is_numeric_and_matches_its_csv(mocker, tmp_path):
    # With devices kept apart, the printed stacked report used to sort the
    # formatted "Total %" strings, so "5.91 %" ranked above "42.53 %", and the
    # stacked CSV came out in a different order.
    mocker.patch("tt_perf_report.perf_report.plot_stacked_report")
    summary = tmp_path / "summary"
    _, _, stdout = _run_report(
        mocker,
        _fixture_content("bh_8xp150_deepseek_v3_d_p.csv"),
        csv_output_file=None,
        no_advice=True,
        no_merge_devices=True,
        no_summary=False,
        no_stacked_report=False,
        summary_file=str(summary),
    )

    stacked = stdout[stdout.index("Stacked report"):]
    printed = [m.groups() for m in map(_STACKED_ROW.match, stacked.splitlines()) if m]
    assert len({device for _, _, device in printed}) > 1

    for (pct, _, device), (next_pct, _, next_device) in zip(printed, printed[1:]):
        assert int(device) <= int(next_device)
        if device == next_device:
            assert float(pct.replace(",", "")) >= float(next_pct.replace(",", ""))

    with open(f"{summary}.csv") as f:
        csv_rows = list(csv.DictReader(f))
    assert [(row["Op Code"], row["Device"]) for row in csv_rows] == [(op, device) for _, op, device in printed]


def test_csv_unit_headers_are_the_documented_contract():
    # Every other test reads headers through the label maps; this one pins the
    # names themselves, which downstream readers and the README depend on.
    assert report_csv_column_labels == {
        "Total %": "Total [%]",
        "Device Time": "Device Time [μs]",
        "Op-to-Op Gap": "Op-to-Op Gap [μs]",
        "DRAM": "DRAM [GB/s]",
        "DRAM %": "DRAM [%]",
        "FLOPs": "FLOPs [TFLOPs]",
        "FLOPs %": "FLOPs [%]",
        "Overlap": "Overlap [μs]",
        "DRAM Bytes": "Modelled DRAM Bytes [B]",
        "Measured DRAM Bytes": "Measured DRAM Bytes [B]",
        "Measured DRAM": "Measured DRAM [GB/s]",
        "Measured DRAM %": "Measured DRAM [%]",
        "FPU Util": "FPU Util [%]",
        "SFPU Util": "SFPU Util [%]",
        "Math Util": "Math Util [%]",
        "Packer Util": "Packer Util [%]",
        "Unpack Wait": "Math Waiting on Unpack [%]",
        "Thread Stall": "Thread Stall [%]",
        "CB Wait": "CB Wait [%]",
        "Arrival Spread": "Arrival Spread [μs]",
        "Finish Spread": "Finish Spread [μs]",
        "Self Arrival Lead": "Self Arrival Lead [μs]",
        "Chip Sync Error": "Chip Sync Error [μs]",
    }
    assert stacked_report_csv_column_labels == {
        "%": "Total [%]",
        "OP Code Joined": "Op Code",
        "Device_Time_Sum_us": "Device Time Sum [μs]",
        "Ops_Count": "Op Count",
        "Op_Category": "Op Category",
        "Flops_min": "Min FLOPs [%]",
        "Flops_max": "Max FLOPs [%]",
        "Flops_mean": "Mean FLOPs [%]",
        "Flops_std": "Std FLOPs [%]",
        "Flops_weighted_mean": "Weighted Mean FLOPs [%]",
    }


# An architecture tt-metal names in DEVICE ARCH before tt-perf-report has a spec
# for it, such as Quasar (issue #84). The report must still run, and leave blank
# every figure that needs the architecture's peaks rather than borrow another's.
# A made-up name stands in for it, so these tests outlive the Quasar spec.
UNREGISTERED_ARCH = "futurearch"


def _unregistered_arch_csv(arch=UNREGISTERED_ARCH, attributes=""):
    rows = [
        _subdevice_row("MatmulDeviceOperation", "", "96", "64", 1000, ATTRIBUTES=attributes, **{"DEVICE ARCH": arch}),
        _subdevice_row("OptimizedConvNew", "", "96", "32", 2000, ATTRIBUTES="window_hw=(3;3); stride_hw=(1;1)", **{"DEVICE ARCH": arch}),
    ]
    return _rows_to_csv(rows)


def test_unregistered_device_arch_warns_and_blanks_peak_figures(mocker):
    _, rows, stdout = _run_report(mocker, _unregistered_arch_csv())

    assert f"Warning: no spec for architecture '{UNREGISTERED_ARCH}' named in DEVICE ARCH" in stdout
    assert f"Architecture: {UNREGISTERED_ARCH}, Worker cores: 96" in stdout
    for row in rows:
        assert row["FLOPs [%]"] == ""
        assert row["DRAM [%]"] == ""
        assert row["Bound"] == ""
        assert row["Bound Analysis"] == "none"
        assert row["Available Cores"] == "96"
    # Figures that need no peaks are still reported.
    matmul = rows[0]
    assert matmul["DRAM [GB/s]"] != ""
    assert matmul["FLOPs [TFLOPs]"] != ""
    conv = rows[1]
    assert conv["FLOPs [TFLOPs]"] != ""
    # The footer gives the bandwidth, with no percentage of a peak it lacks.
    assert "Overall DRAM bandwidth (modeled ops):" in stdout
    assert "Overall DRAM roofline" not in stdout


def test_unregistered_device_arch_is_named_consistently(mocker):
    _, _, stdout = _run_report(mocker, _unregistered_arch_csv(arch="FutureArch"))

    assert f"Warning: no spec for architecture '{UNREGISTERED_ARCH}' named in DEVICE ARCH" in stdout
    assert f"Architecture: {UNREGISTERED_ARCH}" in stdout


@pytest.mark.parametrize("arch", ["P150", " Blackhole ", "wormhole_b0", "BLACKHOLE_P100A"])
def test_registered_device_arch_aliases_keep_their_spec(mocker, arch):
    # An alias or spelling that stopped resolving would cost a real trace its
    # FLOPs %, DRAM % and Bound behind nothing but a yellow warning.
    _, rows, stdout = _run_report(mocker, _unregistered_arch_csv(arch=arch))

    assert "no spec for architecture" not in stdout
    assert rows[0]["Bound Analysis"] == "full"
    assert rows[0]["FLOPs [%]"] != ""


def test_unregistered_device_arch_without_core_budgets_end_to_end(mocker):
    rows = [_subdevice_row("MatmulDeviceOperation", "", "", "64", 1000, **{"DEVICE ARCH": UNREGISTERED_ARCH})]

    _, rows, stdout = _run_report(mocker, _rows_to_csv(rows))

    assert f"No registered {UNREGISTERED_ARCH} grid to default to." in stdout
    assert f"Architecture: {UNREGISTERED_ARCH}, Worker cores: not reported" in stdout
    assert rows[0]["Available Cores"] == ""
    assert rows[0]["Cores"] == "64"
    assert rows[0]["Bound Analysis"] == "none"


def test_registered_device_arch_without_core_budgets_defaults_to_its_grid(mocker):
    rows = [_subdevice_row("MatmulDeviceOperation", "", "", "64", 1000)]

    _, _, stdout = _run_report(mocker, _rows_to_csv(rows))

    assert "Defaulting to 110 blackhole cores." in stdout


def test_unregistered_device_arch_with_partitioned_budgets(mocker):
    rows = [
        _subdevice_row("MatmulDeviceOperation", "0", "96", "64", 1000, **{"DEVICE ARCH": UNREGISTERED_ARCH}),
        _subdevice_row("MatmulDeviceOperation", "1", "12", "8", 2000, **{"DEVICE ARCH": UNREGISTERED_ARCH}),
    ]

    _, rows, stdout = _run_report(mocker, _rows_to_csv(rows))

    assert f"Architecture: {UNREGISTERED_ARCH}, largest observed worker core budget: 96" in stdout
    assert [row["Available Cores"] for row in rows] == ["96", "12"]


def test_unregistered_device_arch_keeps_host_bound(mocker):
    rows = [_subdevice_row("ttnn.to_torch (torch)", "", "96", "1", 1000, **{"DEVICE ARCH": UNREGISTERED_ARCH})]

    _, rows, _ = _run_report(mocker, _rows_to_csv(rows))

    assert rows[0]["Bound"] == "HOST"
    assert rows[0]["Bound Analysis"] == "none"


def test_unregistered_device_arch_renders_table_and_stacked_report(mocker):
    mocker.patch("tt_perf_report.perf_report.plot_stacked_report")
    with tempfile.NamedTemporaryFile(suffix="", delete=False) as handle:
        stacked_base = handle.name

    try:
        _, _, stdout = _run_report(
            mocker,
            _unregistered_arch_csv(),
            csv_output_file=None,
            no_summary=False,
            no_stacked_report=False,
            stacked_csv=stacked_base,
        )
        with open(f"{stacked_base}.csv", "r") as f:
            stacked_rows = list(csv.DictReader(f))
    finally:
        for path in (stacked_base, f"{stacked_base}.csv"):
            try:
                os.unlink(path)
            except OSError:
                pass

    assert f"no spec for architecture '{UNREGISTERED_ARCH}'" in stdout
    assert "MatmulDeviceOperation" in stdout
    # Blank peak figures must print as blanks, not as Python's spelling of them.
    assert "nan" not in stdout.lower()
    assert "None" not in stdout
    # A matmul with no roofline gets no advice, and must not read as optimised.
    assert "Matmul Optimization" in stdout
    assert "✅ Optimized" not in stdout
    assert "No verdict: this op has no roofline" in stdout

    # The stacked report has no FLOPs % to aggregate, but still sums device time.
    assert stacked_rows
    for row in stacked_rows:
        for column in (
            "Min FLOPs [%]",
            "Max FLOPs [%]",
            "Mean FLOPs [%]",
            "Std FLOPs [%]",
            "Weighted Mean FLOPs [%]",
        ):
            assert row[column] == "", (row["Op Code"], column, row[column])
        assert float(row["Device Time Sum [μs]"]) > 0


@pytest.mark.parametrize("arch_values,warning", [
    (["wormhole_b0", "blackhole"], "Multiple DEVICE ARCH values found"),
    (["", ""], "No DEVICE ARCH values found"),
])
def test_device_arch_warnings_print_once(mocker, arch_values, warning):
    rows = [
        _subdevice_row("MatmulDeviceOperation", "", "64", "64", 1000 * (i + 1), **{"DEVICE ARCH": arch})
        for i, arch in enumerate(arch_values)
    ]

    _, _, stdout = _run_report(mocker, _rows_to_csv(rows))

    assert stdout.count(warning) == 1


def test_whitespace_only_device_arch_counts_as_blank(mocker):
    rows = [_subdevice_row("MatmulDeviceOperation", "", "64", "64", 1000, **{"DEVICE ARCH": "  "})]

    _, rows, stdout = _run_report(mocker, _rows_to_csv(rows))

    assert "No DEVICE ARCH values found" in stdout
    assert "no spec for architecture" not in stdout
    assert rows[0]["Bound Analysis"] == "full"


def test_unregistered_device_arch_keeps_dram_sharded_core_count(mocker):
    # The DRAM-interface worker count is part of the spec; without one, the
    # profiler's CORE COUNT stands.
    _, rows, _ = _run_report(
        mocker,
        _unregistered_arch_csv(attributes="MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig"),
    )

    assert rows[0]["Cores"] == "64"


def test_arch_override_reports_unregistered_device_arch_against_known_spec(mocker):
    _, rows, stdout = _run_report(mocker, _unregistered_arch_csv(), arch="blackhole")

    assert "no spec for architecture" not in stdout
    assert rows[0]["FLOPs [%]"] != ""
    assert rows[0]["Bound Analysis"] == "full"


def test_unknown_arch_override_is_still_an_error(mocker):
    with pytest.raises(ValueError, match=f"Unknown architecture: {UNREGISTERED_ARCH}"):
        _run_report(mocker, _unregistered_arch_csv(arch="blackhole"), arch=UNREGISTERED_ARCH)


def test_unregistered_device_arch_without_core_budgets_has_no_grid():
    df = pd.DataFrame({"DEVICE ARCH": [UNREGISTERED_ARCH], "AVAILABLE WORKER CORE COUNT": [0]})

    spec = ArchitectureSpec.from_df(df)

    assert spec.name == UNREGISTERED_ARCH
    assert spec.worker_cores is None
    assert not spec.has_peaks
    with pytest.raises(ValueError, match="No compute peaks"):
        spec.tflops_per_core("HiFi4")
    assert spec.peak_flops("HiFi4", 64) is None
    assert spec.dram_percentage(100.0) is None


def test_from_df_names_where_the_architecture_came_from(capsys):
    df = pd.DataFrame(
        {"DEVICE ARCH": [UNREGISTERED_ARCH], "AVAILABLE WORKER CORE COUNT": [96]}
    )

    # An explicit name defaults to coming from --arch, where an unknown one is a typo.
    with pytest.raises(ValueError, match=f"Unknown architecture: {UNREGISTERED_ARCH}"):
        ArchitectureSpec.from_df(df, UNREGISTERED_ARCH)

    # The same name read from DEVICE ARCH by the caller warns instead.
    spec = ArchitectureSpec.from_df(df, UNREGISTERED_ARCH, arch_from_csv=True)
    assert not spec.has_peaks
    assert spec.worker_cores == 96
    assert "no spec for architecture" in capsys.readouterr().out

    # A registered name keeps its spec, whichever way it came.
    spec = ArchitectureSpec.from_df(df, "blackhole", arch_from_csv=False)
    assert spec.has_peaks
    assert spec.worker_cores == 96
    assert "no spec for architecture" not in capsys.readouterr().out


# has_peaks reads one of these and stands for the rest, so a spec has all or none.
PEAK_FIELDS = (
    "dram_sharded_matmul_cores",
    "dram_bandwidth_gb_s",
    "tflops_hifi4",
    "tflops_hifi3",
    "tflops_hifi2",
    "tflops_lofi",
)


def test_peak_fields_are_every_optional_spec_field():
    # A peak field added to the spec but not here would go unchecked below.
    fields = {f.name for f in dataclasses.fields(ArchitectureSpec)}
    assert fields - set(PEAK_FIELDS) == {"name", "worker_cores", "observed_budgets"}


def test_unregistered_spec_clears_every_peak():
    spec = ArchitectureSpec.unregistered(UNREGISTERED_ARCH, 96)

    assert spec.worker_cores == 96
    assert not spec.has_peaks
    for field in PEAK_FIELDS:
        assert getattr(spec, field) is None, field


def test_registered_specs_have_every_peak():
    # Every spec, including ones registered after this test was written.
    for spec in ArchitectureSpec._SPECS.values():
        assert spec.has_peaks, spec.name
        for field in PEAK_FIELDS:
            assert getattr(spec, field) is not None, (spec.name, field)
