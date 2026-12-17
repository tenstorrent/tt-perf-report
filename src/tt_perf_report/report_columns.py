# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""
Header names of the per-op --csv report.

Kept apart from perf_report, which imports matplotlib, so that readers of the CSV
(tt-perf-report-compare, the tests) can take the headers from the module that
writes them instead of re-typing them.
"""

# The terminal table puts each value's unit in the cell; the per-op --csv writes
# bare, unrounded numbers, so the unit goes in the header instead, as it does in
# the stacked CSV. Columns not listed here are written under their table name.
report_csv_column_labels = {
    "Total %": "Total [%]",
    "Device Time": "Device Time [μs]",
    "Op-to-Op Gap": "Op-to-Op Gap [μs]",
    "DRAM": "DRAM [GB/s]",
    "DRAM %": "DRAM [%]",
    "FLOPs": "FLOPs [TFLOPs]",
    "FLOPs %": "FLOPs [%]",
    "Overlap": "Overlap [μs]",
}

# --csv column: the IDs of the per-device rows a merged row stands for, when that
# is more than its own, so a consumer can link the op to every device's row
# without reproducing the merge's pairing.
DEVICE_ROW_IDS_HEADER = "Device Row IDs"
