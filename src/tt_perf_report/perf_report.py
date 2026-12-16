#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
import argparse
import csv
import json
import math
import os
import re
import sys
import textwrap
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from typing import (
    Any,
    ClassVar,
    Dict,
    FrozenSet,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available, plotting disabled")
from enum import Enum

import numpy as np
import pandas as pd

from tt_perf_report import measured
from tt_perf_report.csv_values import (
    AVAILABLE_WORKER_CORE_COUNT_COLUMN,
    core_count_from_value,
    finite_float,
    finite_float_column,
    get_core_count,
    get_int,
    get_numeric_value,
    get_value_physical_logical,
    sanitize_text,
    tensor_dim_from_value,
)
from tt_perf_report.overlap import (
    FW_END_CYCLE_COLUMN,
    FW_START_CYCLE_COLUMN,
    OVERLAP_BUSY_COLUMN,
    OVERLAP_COLUMN,
    OVERLAP_IDLE_COLUMN,
    OVERLAP_INPUT_COLUMNS,
    OverlapMeasurement,
    annotate_overlap,
    device_timelines,
    measure_overlap,
    split_duration,
)
from tt_perf_report.sub_device import (
    SUB_DEVICE_ID_COLUMN,
    count_sub_devices,
    get_op_available_cores,
    get_op_sub_device_id,
)


# CSV format versions
class CsvFormat(Enum):
    V1 = 1  # Original format
    V2 = 2  # Format with _PAD[LOGICAL] columns
    V2_1 = 3  # V2 + DEVICE ARCH and AVAILABLE WORKER CORE COUNT columns


# Global variable to store color preference
color_output = None  # None means auto-detect, True forces color, False forces no color

op_colors = {
    "(torch)": "red",
    "Matmul": "magenta",
    "OptimizedConvNew": "orange",
    "Conv2d": "orange",
    "LayerNorm": "cyan",
    "AllGather": "cyan",
    "AllReduce": "cyan",
    "ScaledDotProductAttentionDecode": "blue",
    "ScaledDotProductAttentionGQADecode": "blue",
    "NlpCreateHeadsDeviceOperation": "blue",
    "NLPConcatHeadsDecodeDeviceOperation": "blue",
    "UpdateCache": "blue",
}
default_cell_color = "white"
muted_cell_color = "grey"

stacked_report_column_labels = {
    "%": "Total %",
    "OP Code Joined": "Op Code",
    "Device_Time_Sum_us": "Device Time Sum",
    "Ops_Count": "Op Count",
    "Op_Category": "Op Category",
    "Flops_min": "Min FLOPs",
    "Flops_max": "Max FLOPs",
    "Flops_mean": "Mean FLOPs",
    "Flops_std": "Std FLOPs",
    "Flops_weighted_mean": "Weighted Mean FLOPs",
}

stacked_report_csv_column_labels = {
    **stacked_report_column_labels,
    "%": "Total [%]",
    "Device_Time_Sum_us": "Device Time Sum [μs]",
    "Flops_min": "Min FLOPs [%]",
    "Flops_max": "Max FLOPs [%]",
    "Flops_mean": "Mean FLOPs [%]",
    "Flops_std": "Std FLOPs [%]",
    "Flops_weighted_mean": "Weighted Mean FLOPs [%]",
}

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

# Columns of the measured-visibility block, in CSV/JSON order (see README "Measured columns").
MEASURED_HEADERS = [
    "DRAM Bytes",
    "Measured DRAM Bytes",
    "Measured DRAM",
    "Measured DRAM %",
    "Measured/Modelled DRAM",
    "DRAM Model Mismatch",
    *(header for _, header in measured.COUNTER_HEADERS),
    "Last Chip In",
    "Arrival Spread",
    "Last Chip Out",
    "Finish Spread",
    "Self Arrival Lead",
    "Chip Sync Error",
    "Bound By",
]
REPORT_JSON_SCHEMA = "tt-perf-report/ops/v1"


def detect_csv_format(df):
    """Detect CSV format version by checking for specific columns"""
    # Check for v2.1 columns (DEVICE ARCH and AVAILABLE WORKER CORE COUNT)
    has_device_arch = "DEVICE ARCH" in df.columns
    has_worker_core_count = AVAILABLE_WORKER_CORE_COUNT_COLUMN in df.columns

    if has_device_arch or has_worker_core_count:
        return CsvFormat.V2_1

    # Check for v2 columns (_PAD[LOGICAL])
    v2_columns = [col for col in df.columns if "_PAD[LOGICAL]" in col]
    if v2_columns:
        return CsvFormat.V2

    # Default to v1
    return CsvFormat.V1


def get_column_name(base_name, csv_format):
    """Get the appropriate column name based on CSV format version"""
    # V2 and V2_1 both use the _PAD[LOGICAL] suffix
    if csv_format in (CsvFormat.V2, CsvFormat.V2_1):
        return f"{base_name}_PAD[LOGICAL]"
    else:
        return base_name


def set_color_output(force_color, force_no_color):
    global color_output
    if force_no_color:
        color_output = False
    elif force_color:
        color_output = True
    else:
        color_output = None  # Auto-detect


def colored(text, color):
    if color_output is None:
        should_color = sys.stdout.isatty()
    else:
        should_color = color_output

    if should_color and color:
        colors = {
            "grey": "\033[38;5;8m",
            "red": "\033[38;5;9m",
            "green": "\033[38;5;10m",
            "yellow": "\033[38;5;11m",
            "blue": "\033[38;5;12m",
            "magenta": "\033[38;5;13m",
            "orange": "\033[38;5;208m",
            "cyan": "\033[38;5;14m",
            "white": "\033[38;5;15m",
            "end": "\033[0m",
        }
        return f"{colors[color]}{text}{colors['end']}"
    else:
        return text


class WorkerCoreBudgets(NamedTuple):
    """
    What a CSV's AVAILABLE WORKER CORE COUNT column says about the worker grid.

    worker_cores is the number to measure an op against when its own row carries
    no usable budget. observed_budgets is every distinct budget the file reported,
    largest first, and is empty when the column was absent or held nothing usable
    - so a caller can tell "the chip has this many cores" from "this is the most
    any operation in this file said it was given".
    """

    worker_cores: Optional[int]
    observed_budgets: Tuple[int, ...] = ()


# Names a CSV or --arch may use for a registered architecture.
ARCHITECTURE_ALIASES = {
    "wormhole_b0": "wormhole",
    "p100": "blackhole_p100",
    "p100a": "blackhole_p100",
    "blackhole_p100a": "blackhole_p100",
    "p150": "blackhole",
    "p150a": "blackhole",
    "p150b": "blackhole",
    "p150c": "blackhole",
    "blackhole_p150": "blackhole",
}


@dataclass(frozen=True)
class ArchitectureSpec:
    """Immutable specification for a hardware architecture."""

    # Every figure below is None on a spec for an architecture with no registered
    # peaks (see unregistered): the report then leaves blank what needs them
    # rather than borrowing another architecture's. worker_cores is None there
    # too when the CSV reported no budget.
    name: str
    worker_cores: Optional[int]
    dram_sharded_matmul_cores: Optional[int]
    dram_bandwidth_gb_s: Optional[float]
    tflops_hifi4: Optional[float]
    tflops_hifi3: Optional[float]
    tflops_hifi2: Optional[float]
    tflops_lofi: Optional[float]

    # The distinct worker core budgets the CSV reported, largest first, or empty
    # when worker_cores came from this registry rather than from a file. More
    # than one means the run partitioned the grid, and that worker_cores is the
    # largest budget observed rather than a grid any row actually reported - a
    # distinction the report has to make when it names the number.
    observed_budgets: Tuple[int, ...] = ()

    # NoC0 x coordinates of the DRAM endpoints, for attributing NoC-trace
    # transfers to DRAM. Empty when not known for the architecture.
    dram_noc0_x: FrozenSet[int] = frozenset()

    # Registry of known architectures
    _SPECS: ClassVar[Dict[str, "ArchitectureSpec"]] = {}

    @classmethod
    def register(cls, spec: "ArchitectureSpec"):
        """Register an architecture specification."""
        cls._SPECS[spec.name] = spec
        return spec

    @staticmethod
    def normalize_name(arch_name: Optional[str]) -> str:
        """The registry key arch_name refers to, whether or not it is registered."""
        normalized = arch_name.strip().lower() if arch_name else "wormhole"
        return ARCHITECTURE_ALIASES.get(normalized, normalized)

    @classmethod
    def is_registered(cls, arch_name: Optional[str]) -> bool:
        """Whether arch_name, or an alias of it, has a registered spec."""
        return cls.normalize_name(arch_name) in cls._SPECS

    @classmethod
    def unregistered(
        cls,
        arch_name: str,
        worker_cores: Optional[int] = None,
        observed_budgets: Tuple[int, ...] = (),
    ) -> "ArchitectureSpec":
        """
        A spec for an architecture the registry has no peaks for, such as one a
        newer profiler names in DEVICE ARCH. It carries only what the CSV said.
        """
        return cls(
            name=cls.normalize_name(arch_name),
            worker_cores=worker_cores,
            dram_sharded_matmul_cores=None,
            dram_bandwidth_gb_s=None,
            tflops_hifi4=None,
            tflops_hifi3=None,
            tflops_hifi2=None,
            tflops_lofi=None,
            observed_budgets=observed_budgets,
        )

    @property
    def has_peaks(self) -> bool:
        """
        Whether this spec has the peaks FLOPs %, DRAM % and Bound need. Every
        registered spec has all of them and unregistered() clears all of them,
        so one field stands for the rest.
        """
        return self.dram_bandwidth_gb_s is not None

    def peak_flops(self, math_fidelity: str, core_count: Optional[int]) -> Optional[float]:
        """Peak FLOP/s for core_count cores at math_fidelity, or None without peaks."""
        if core_count is None or not self.has_peaks:
            return None
        return self.tflops_per_core(math_fidelity) * 1e12 * core_count

    def dram_percentage(self, dram_speed_gb_s: Optional[float]) -> Optional[float]:
        """dram_speed_gb_s as a percentage of peak DRAM bandwidth, or None without peaks."""
        if dram_speed_gb_s is None or not self.has_peaks:
            return None
        return dram_speed_gb_s / self.dram_bandwidth_gb_s * 100

    @classmethod
    def from_name(
        cls,
        arch_name: Optional[str],
        worker_cores: Optional[int] = None,
        observed_budgets: Tuple[int, ...] = (),
    ) -> "ArchitectureSpec":
        """
        Get architecture spec by name with normalization.
        If worker_cores is provided, it overrides the default for that architecture.
        observed_budgets records the budgets a CSV reported, for callers that need
        to say whether worker_cores came from a file or from this registry.
        """
        normalized = cls.normalize_name(arch_name)

        if normalized not in cls._SPECS:
            raise ValueError(f"Unknown architecture: {arch_name}")

        spec = cls._SPECS[normalized]

        # A custom worker count, or budgets read from a file, both need a spec of
        # their own: the registered one is shared and frozen. Budgets are carried
        # even when the count they imply matches the registry, since a file whose
        # largest budget happens to equal the registered grid is still a file
        # where no row reported that grid.
        if (
            worker_cores is not None and worker_cores != spec.worker_cores
        ) or observed_budgets:
            return replace(
                spec,
                worker_cores=(
                    spec.worker_cores if worker_cores is None else worker_cores
                ),
                observed_budgets=observed_budgets,
            )

        return spec

    @staticmethod
    def _get_arch_name_from_df(df) -> str:
        """
        Get architecture name from CSV if available (v2.1+).
        Returns the first non-empty value from DEVICE ARCH column.
        Defaults to 'wormhole' if not available or all values are empty.
        """
        csv_format = detect_csv_format(df)

        if csv_format != CsvFormat.V2_1 or "DEVICE ARCH" not in df.columns:
            print(
                colored(
                    "DEVICE ARCH column not found. Defaulting to 'wormhole'.", "yellow"
                )
            )
            return "wormhole"

        # Get all non-empty, non-null values
        # A whitespace-only value is as empty as a blank one; names are stripped
        # when looked up, so it would otherwise read as an architecture named ''.
        arch_values = df["DEVICE ARCH"].dropna()
        arch_values = arch_values[arch_values.astype(str).str.strip() != ""]

        if arch_values.empty:
            print(
                colored(
                    "No DEVICE ARCH values found. Defaulting to 'wormhole'.", "yellow"
                )
            )
            return "wormhole"

        first_arch = arch_values.iloc[0]

        # Check if all values are consistent
        unique_archs = arch_values.unique()
        if len(unique_archs) > 1:
            print(
                colored(
                    f"Warning: Multiple DEVICE ARCH values found: {list(unique_archs)}. Using first value: '{first_arch}'.",
                    "yellow",
                )
            )

        # Normalize architecture names
        if first_arch == "wormhole_b0":
            first_arch = "wormhole"

        return first_arch

    @classmethod
    def _get_worker_core_count_from_df(
        cls, df, arch_name: Optional[str] = None
    ) -> WorkerCoreBudgets:
        """
        Get the file-wide available worker core count from CSV if available (v2.1+).
        Returns the largest non-zero value from AVAILABLE WORKER CORE COUNT column,
        which is the best available fallback budget; it is not necessarily the
        full worker grid when every operation in a capture is confined to a
        subdevice. Ops confined to a subdevice report a smaller budget and are
        measured against their own value, not this one.
        Defaults to the selected architecture's worker-core count if unavailable,
        or to None when the architecture has no registered spec.

        Returns a WorkerCoreBudgets, so that a caller naming the number can say
        whether it came from the file or from the architecture registry.
        """
        csv_format = detect_csv_format(df)
        if arch_name is None:
            arch_name = cls._get_arch_name_from_df(df)
        # An architecture with no registered spec has no grid to fall back on.
        if cls.is_registered(arch_name):
            arch_spec = cls.from_name(arch_name)
            default_worker_cores = arch_spec.worker_cores
            fallback_message = (
                f"Defaulting to {default_worker_cores} {arch_spec.name} cores."
            )
        else:
            default_worker_cores = None
            fallback_message = (
                f"No registered {cls.normalize_name(arch_name)} grid to default to."
            )

        if (
            csv_format != CsvFormat.V2_1
            or AVAILABLE_WORKER_CORE_COUNT_COLUMN not in df.columns
        ):
            print(
                colored(
                    f"AVAILABLE WORKER CORE COUNT column not found. {fallback_message}",
                    "yellow",
                )
            )
            return WorkerCoreBudgets(default_worker_cores)

        # Reduce through the same per-cell policy the per-op path uses, rather
        # than restating it vectorised. A vectorised astype(int) would also
        # truncate a fraction into a plausible grid and saturate an out-of-range
        # magnitude to the int64 maximum, both silently. This runs once per file.
        present_counts = [
            value
            for value in df[AVAILABLE_WORKER_CORE_COUNT_COLUMN]
            if not pd.isna(value)
        ]
        core_counts = [
            count
            for count in (core_count_from_value(value) for value in present_counts)
            if count is not None
        ]

        # Two distinct complaints, kept apart so the message is accurate.
        # Unreadable: present but not a number at all, a cell like "-" or "inf".
        # Unusable: a real number that cannot be a core count - zero, negative,
        # fractional, or a magnitude no hardware would report. Neither is
        # silently dropped, since either can change the grid every op without
        # its own budget is measured against.
        unreadable = sum(1 for value in present_counts if finite_float(value) is None)
        unusable = len(present_counts) - unreadable - len(core_counts)
        if unreadable > 0:
            print(
                colored(
                    f"Ignoring {unreadable} unreadable AVAILABLE WORKER CORE COUNT value(s).",
                    "yellow",
                )
            )
        if unusable > 0:
            print(
                colored(
                    f"Ignoring {unusable} AVAILABLE WORKER CORE COUNT value(s) that are not a core count.",
                    "yellow",
                )
            )

        if not core_counts:
            print(
                colored(
                    f"No usable AVAILABLE WORKER CORE COUNT values found. {fallback_message}",
                    "yellow",
                )
            )
            return WorkerCoreBudgets(default_worker_cores)

        # The largest budget in the file is the best available evidence of the full
        # grid. Taking a positional value instead would depend on which op happened
        # to be logged first. It is only evidence, not a fact about the chip: on a
        # capture where every op is confined to a subdevice, no row reports the
        # real grid, so this is deliberately not called "the full grid" in output.
        largest_budget = max(core_counts)

        # Multiple budgets mean the run partitioned the grid into subdevices. That
        # is expected, not a problem: each op is measured against its own budget.
        unique_counts = sorted(set(core_counts), reverse=True)
        if len(unique_counts) > 1:
            print(
                colored(
                    f"Detected multiple worker core budgets {unique_counts} - using per-op values; "
                    f"largest observed budget is {largest_budget}.",
                    "cyan",
                )
            )

        return WorkerCoreBudgets(largest_budget, tuple(unique_counts))

    @classmethod
    def from_df(
        cls,
        df,
        arch_name: Optional[str] = None,
        arch_from_csv: Optional[bool] = None,
    ) -> "ArchitectureSpec":
        """
        Create ArchitectureSpec from CSV DataFrame.

        Args:
            df: DataFrame containing the CSV data
            arch_name: Optional architecture/SKU override. An unknown override is
                an error; an unknown DEVICE ARCH is a warning, and gives a spec
                without peaks (see unregistered).
            arch_from_csv: Whether arch_name was read from DEVICE ARCH by the
                caller, which saves reading the column, and its warnings, twice.
                Defaults to whether arch_name was omitted.

        Returns:
            ArchitectureSpec instance with appropriate configuration
        """
        if arch_from_csv is None:
            arch_from_csv = arch_name is None
        arch_name = arch_name or cls._get_arch_name_from_df(df)

        budgets = cls._get_worker_core_count_from_df(df, arch_name)

        if arch_from_csv and not cls.is_registered(arch_name):
            print(
                colored(
                    f"Warning: no spec for architecture '{cls.normalize_name(arch_name)}' named in DEVICE ARCH. "
                    "FLOPs %, DRAM % and Bound are left blank; pass --arch to report "
                    "against a known architecture.",
                    "yellow",
                )
            )
            return cls.unregistered(
                arch_name, budgets.worker_cores, budgets.observed_budgets
            )

        return cls.from_name(arch_name, budgets.worker_cores, budgets.observed_budgets)

    def tflops_per_core(self, math_fidelity: str) -> float:
        """Get TFLOPs per core for given math fidelity."""
        fidelity_map = {
            "HiFi4": self.tflops_hifi4,
            "HiFi3": self.tflops_hifi3,
            "HiFi2": self.tflops_hifi2,
            "LoFi": self.tflops_lofi,
        }
        if math_fidelity not in fidelity_map:
            raise ValueError(f"Unknown math fidelity: {math_fidelity}")
        if not self.has_peaks:
            raise ValueError(f"No compute peaks for architecture: {self.name}")
        return fidelity_map[math_fidelity]

    def peak_flops(
        self, math_fidelity: str, core_count: Optional[int]
    ) -> Optional[float]:
        """Peak FLOP/s of core_count cores at math_fidelity, or None without a core count."""
        if core_count is None:
            return None
        return self.tflops_per_core(math_fidelity) * 1e12 * core_count

    def dram_percentage(self, dram_speed_gb_s: Optional[float]) -> Optional[float]:
        """DRAM bandwidth as a percentage of this architecture's peak."""
        if dram_speed_gb_s is None:
            return None
        return dram_speed_gb_s / self.dram_bandwidth_gb_s * 100


def duration_seconds(duration_ns: Optional[float]) -> Optional[float]:
    """A positive duration in seconds, or None: rates over it are meaningless otherwise."""
    return duration_ns * 1e-9 if duration_ns is not None and duration_ns > 0 else None


_BLACKHOLE_DRAM_NOC0_X = frozenset({0, 9})


# Register known architectures.
# Blackhole-family peaks use phase divisors (HiFi4=/4, HiFi3=/3, HiFi2=/2, LoFi=/1).
# Wormhole uses published chip peaks; HiFi3 is derived as HiFi4 × 4/3 (LoFi is empirical).
_wormhole_tflops_hifi4 = 74 / 72
ArchitectureSpec.register(
    ArchitectureSpec(
        name="wormhole",
        worker_cores=64,  # N150 and N300 with ETH dispatch
        dram_sharded_matmul_cores=12,
        dram_bandwidth_gb_s=288,
        tflops_hifi4=_wormhole_tflops_hifi4,
        tflops_hifi3=_wormhole_tflops_hifi4 * 4 / 3,
        tflops_hifi2=148 / 72,
        tflops_lofi=262 / 72,
        dram_noc0_x=frozenset({0, 5}),
    )
)

ArchitectureSpec.register(
    ArchitectureSpec(
        name="blackhole",
        worker_cores=110,  # P150 with dispatch cores reserved
        dram_sharded_matmul_cores=8,
        dram_bandwidth_gb_s=512,
        tflops_hifi4=4096 * 1.35 / 1000 / 4,
        tflops_hifi3=4096 * 1.35 / 1000 / 3,
        tflops_hifi2=4096 * 1.35 / 1000 / 2,
        tflops_lofi=4096 * 1.35 / 1000,
        dram_noc0_x=_BLACKHOLE_DRAM_NOC0_X,
    )
)

ArchitectureSpec.register(
    ArchitectureSpec(
        name="blackhole_p100",
        worker_cores=110,
        dram_sharded_matmul_cores=7,
        dram_bandwidth_gb_s=448,
        tflops_hifi4=4096 * 1.35 / 1000 / 4,
        tflops_hifi3=4096 * 1.35 / 1000 / 3,
        tflops_hifi2=4096 * 1.35 / 1000 / 2,
        tflops_lofi=4096 * 1.35 / 1000,
        dram_noc0_x=_BLACKHOLE_DRAM_NOC0_X,
    )
)

ArchitectureSpec.register(
    ArchitectureSpec(
        name="bh20",
        worker_cores=20,  # N1-emu
        dram_sharded_matmul_cores=8,
        dram_bandwidth_gb_s=512,
        tflops_hifi4=4096 * 1.35 / 1000 / 4,
        tflops_hifi3=4096 * 1.35 / 1000 / 3,
        tflops_hifi2=4096 * 1.35 / 1000 / 2,
        tflops_lofi=4096 * 1.35 / 1000,
        dram_noc0_x=_BLACKHOLE_DRAM_NOC0_X,
    )
)

ArchitectureSpec.register(
    ArchitectureSpec(
        name="n1",
        worker_cores=20,
        dram_sharded_matmul_cores=8,
        dram_bandwidth_gb_s=120,
        tflops_hifi4=4096 * 0.65 / 1000 / 4,
        tflops_hifi3=4096 * 0.65 / 1000 / 3,
        tflops_hifi2=4096 * 0.65 / 1000 / 2,
        tflops_lofi=4096 * 0.65 / 1000,
    )
)

# Host fallback ops carry this marker anywhere in the op code, not as its first token.
HOST_OP_MARKER = "(torch)"

# Which roofline model analyze_op ran for an op, written to the "Bound Analysis" CSV column.
BOUND_ANALYSIS_FULL = "full"
BOUND_ANALYSIS_FLOPS_ONLY = "flops_only"
BOUND_ANALYSIS_NONE = "none"

# Operation category classification - single source of truth
OPERATION_CATEGORIES = {
    "Compute": {
        "AllGatherMatmul",
        "RMSAllGather",
        "ScaledDotProductAttentionDecode",
        "SdpaDecode",
        "RotaryEmbeddingLlama",
        "RotaryEmbedding",
        "SDPAOperation",
        "OptimizedConvNew",
        "Conv2d",
        "Matmul",
        "BinaryNg",
        "Binary",
        "Unary",
        "Pool2D",
        "UpSample",
        "UpsampleOperation",
        "GroupNorm",
        "GridSample",
        "Accumulation",
        "LayerNorm",
        "ScaledDotProductAttention",
        "Reduce",
        "FastReduceNC",
        "ArgMax",
        "Softmax",
        "Embeddings",
        "MinimalMatmulOp",
        "SparseMatmul",
        "IntImg",
        "GridSampleOperation",
        # DeepSeek prefill MoE routing and expert maths (tt-metal experimental/deepseek_prefill/).
        # None moves data between devices; MaskedBincount and OffsetCumsum run on the
        # data-movement RISCs but compute counts and offsets rather than moving tensors.
        "MoeGroupedTopk",
        "MaskedBincount",
        "OffsetCumsum",
        "UnifiedRoutedExpertFfn",
        "PostCombineReduce",
    },
    # Data Movement
    "DM": {
        "PagedUpdateCacheDeviceOperation",
        "Move",
        "Copy",
        "InterleavedToSharded",
        "ShardedToInterleaved",
        "InterleavedToShardedPartial",
        "ShardedToInterleavedPartial",
        "Halo",
        "Where",
        "CloneOperation",
        "Reshard",
    },
    # Collective communication: inter-device traffic over the fabric. Ops that fuse a collective
    # with real compute (AllGatherMatmul, RMSAllGather) stay in Compute; their async and
    # attention-fused variants (e.g. RingAttentionAllGatherAsync) are not classified yet.
    "CCL": {
        "AllGather",
        "AllGatherAsync",
        "AllGatherConcat",
        "ReduceScatter",
        "ReduceScatterMinimalAsync",
        "ReduceScatterMinimalDirect",
        "StridedReduceScatterAsync",
        "LlamaReduceScatter",
        "DeepseekMoEReduceScatter",
        "StridedAllGatherAsync",
        "SliceReshardAsync",
        "SelectiveReduceCombine",
        # Its tt-metal type is ReduceToRootOp, which the DeviceOperation alias does not cover.
        "ReduceToRootOp",
        "AllReduceAsync",
        "AllToAllAsync",
        "AllToAllAsyncGeneric",
        "AllToAllDispatch",
        "AllToAllDispatchMetadata",
        "AllToAllCombine",
        "AllBroadcast",
        "Broadcast",
        "SendAsync",
        "RecvAsync",
        "SendDirectAsync",
        "RecvDirectAsync",
        # DeepSeek prefill MoE dispatch/combine (tt-metal experimental/deepseek_prefill/): both
        # take a fabric topology, so they are all-to-all collectives despite the generic names.
        "Dispatch",
        "Combine",
    },
    # Tensor Manipulation
    "TM": {
        "NLPCreateHeadsDecodeDeviceOperation",
        "NLPCreateQKVHeadsDecodeDeviceOperation",
        "NLPConcatHeadsDecodeDeviceOperation",
        "Fold",
        "CreateQKVHeadsDeviceOperation",
        "ConcatenateHeads",
        "Reshape",
        "ReshapeView",
        "Transpose",
        "Permute",
        "Slice",
        "PaddedSlice",
        "SliceWrite",
        "Concat",
        "Split",
        "Repeat",
        "TilizeWithValPadding",
        "Tilize",
        "UntilizeWithUnpadding",
        "Untilize",
        "Typecast",
        "NLPConcatHeads",
        "NlpCreateHeads",
        "Ternary",
        "FillPad",
        "PadDeviceOperation",
    },
    # Matched by classify_operation's HOST_OP_MARKER check, since the marker is never the first
    # token; listed so Host is a category like any other (chart order, colours, tests).
    "Host": {HOST_OP_MARKER},
}

# Chart and stacked-report order. pd.Categorical turns any category missing here into NaN, so
# every category a row can carry must be listed.
CATEGORY_ORDER = ["Compute", "CCL", "TM", "DM", "Host", "Other"]

# Flat {base op name: category} lookup, built on first use; includes each op's DeviceOperation
# alias.
OPERATION_CATEGORIES_EXTENDED = None

# Unclassified-op warnings echo a name taken from an untrusted trace, so bound what one prints.
MAX_WARNED_OP_NAME_CHARS = 80


# Global set to track unclassified operations to avoid duplicate warnings
_UNCLASSIFIED_OPS_WARNED = set()


def classify_operation(op_code):
    """Classify operations into categories based on their type"""

    global OPERATION_CATEGORIES_EXTENDED

    if OPERATION_CATEGORIES_EXTENDED is None:
        OPERATION_CATEGORIES_EXTENDED = {}
        for category, operations in OPERATION_CATEGORIES.items():
            for operation in operations:
                OPERATION_CATEGORIES_EXTENDED[operation] = category
                OPERATION_CATEGORIES_EXTENDED[f"{operation}DeviceOperation"] = category

    text = op_code if isinstance(op_code, str) else str(op_code)
    if HOST_OP_MARKER in text:
        return "Host"

    # Extract the base operation name (before any spaces or configuration info)
    tokens = text.split(maxsplit=1)
    if not tokens:
        return "Other"
    base_op = tokens[0]

    category = OPERATION_CATEGORIES_EXTENDED.get(base_op)
    if category is not None:
        return category

    # If not found in any category, warn about unclassified operation (only once per operation type)
    warned_name = base_op[:MAX_WARNED_OP_NAME_CHARS]
    if warned_name not in _UNCLASSIFIED_OPS_WARNED:
        shown = (
            warned_name
            if len(base_op) <= MAX_WARNED_OP_NAME_CHARS
            else f"{warned_name}…"
        )
        print(
            colored(
                f"Warning: Unclassified operation '{shown}' found. Please add to OPERATION_CATEGORIES for proper classification.",
                "yellow",
            )
        )
        _UNCLASSIFIED_OPS_WARNED.add(warned_name)

    return "Other"


# A spreadsheet evaluates a cell beginning with one of these as a formula when
# the file is opened, rather than showing it.
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def escape_csv_formula(value):
    """
    Make a text cell that a spreadsheet would evaluate literal instead.

    --csv output carries text the profiler wrote - op codes, and a subdevice id
    that was not a whole number - and a cell such as "=cmd|'/C calc'!A0" is a
    formula to Excel, so opening a report would run it. A leading apostrophe is
    the standard way to mark the cell as text.

    Only str values are touched, and only when they open with a formula
    character, so nothing a report normally emits changes: durations, core
    counts and percentages reach here as numbers, not text. A programmatic
    consumer reading a value that did change is reading an anomalous cell.
    """
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


class Cell:
    def __init__(
        self,
        value: Any,
        unit: Optional[str] = None,
        decimals=0,
        color=None,
        *,
        as_text=False,
    ):
        self.raw_value = value
        self.unit = unit
        self.decimals = decimals
        self.color = color
        self.as_text = as_text

    def format(self):
        if self.raw_value is None or pd.isna(self.raw_value):
            return ""

        # Cells read straight from the CSV are sanitized where they are read, so
        # that every sink agrees. Repeating it here covers text assembled after
        # that - an op code with its shape and config appended, for instance.
        raw_value = sanitize_text(self.raw_value)

        if self.as_text:
            formatted = str(raw_value)
            if self.color:
                formatted = colored(formatted, self.color)
        elif isinstance(raw_value, str) and (
            "Matmul" in raw_value
            or "OptimizedConvNew" in raw_value
            or "Conv2dDeviceOperation" in raw_value
            or "HaloDeviceOperation" in raw_value
        ):
            parts = raw_value.split(maxsplit=1)
            op_name = parts[0]
            size = parts[1] if len(parts) > 1 else ""
            if self.color:
                formatted = (
                    f"{colored(op_name, self.color)} {colored(size, self.color)}"
                )
            else:
                formatted = f"{op_name} {size}"
        else:
            try:
                formatted = f"{float(raw_value):,.{self.decimals}f}"
            except (ValueError, TypeError):
                formatted = str(raw_value)

            if self.color:
                formatted = colored(formatted, self.color)

        if self.unit:
            if self.color:
                formatted += f" {colored(self.unit, self.color)}"
            else:
                formatted += f" {self.unit}"

        return formatted

    def __str__(self):
        return self.format()


INVALID_OP_TO_OP_GAP_MIN_NS = 1_000_000
# A negative gap longer than this fraction of the op's own duration is not
# overlap the op could have had, so its duration is not trusted.
INVALID_OP_TO_OP_GAP_DURATION_FRACTION = 0.5
# Per-op key for the wall-clock share of Device Time. Not a report column:
# it must never reach the CSV headers.
BUSY_TIME_KEY = "Busy Time"
# Per-op key for the device's uncovered idle time before the op. Not a report
# column either.
IDLE_TIME_KEY = "Idle Time"
# Set on the pre-merge frame from valid_device_duration_mask, whose rule can
# depend on the previous op on the device. is_invalid_device_duration defers to
# it, so that every reader of a row - analysis, merging - agrees.
DURATION_VALID_COLUMN = "DEVICE DURATION VALID"


def is_invalid_device_duration(row):
    recorded = row.get(DURATION_VALID_COLUMN)
    if isinstance(recorded, (bool, np.bool_)):
        return not recorded

    duration_ns = get_numeric_value(row, "DEVICE KERNEL DURATION [ns]")
    if duration_ns is None or duration_ns < 0:
        return True

    gap_ns = get_numeric_value(row, "OP TO OP LATENCY [ns]")
    if (
        gap_ns is not None
        and gap_ns < -INVALID_OP_TO_OP_GAP_MIN_NS
        and abs(gap_ns)
        > max(
            duration_ns * INVALID_OP_TO_OP_GAP_DURATION_FRACTION,
            INVALID_OP_TO_OP_GAP_MIN_NS,
        )
    ):
        return True

    return False


def _started_after_predecessor(df, duration_ns, gap_ns):
    """
    True where an op's negative gap is no longer than the previous op on its
    device lasted: the op started after its predecessor did, while it was still
    running, which is what concurrent subdevices look like. The op's own FW
    span must also run forwards, as evidence its counters are sound.
    """
    device_ids = finite_float_column(df, "DEVICE ID")
    fw_start = finite_float_column(df, FW_START_CYCLE_COLUMN)
    fw_end = finite_float_column(df, FW_END_CYCLE_COLUMN)
    is_device_op = (df["OP TYPE"].to_numpy() == "tt_dnn_device") & ~np.isnan(device_ids)
    previous_duration_ns = np.full(len(df), np.nan)
    previous_duration_ns[is_device_op] = (
        pd.Series(duration_ns[is_device_op])
        .groupby(device_ids[is_device_op])
        .shift(1)
        .to_numpy()
    )
    with np.errstate(invalid="ignore"):
        return is_device_op & (fw_end > fw_start) & (-gap_ns <= previous_duration_ns)


def valid_device_duration_mask(df, partitioned=False):
    """
    `not is_invalid_device_duration(row)` for every row of df, as a boolean array.

    The same rule, vectorised: it runs over the whole pre-merge frame, which on
    a multi-device capture is several times larger than the one the report
    walks row by row.

    On a partitioned capture a long negative gap is not by itself corrupt
    timing: ops on disjoint subdevices overlap legitimately. There it only marks
    the duration invalid when the op would have started before its predecessor
    did - which the corrupt trace captures this rule exists for all show. That
    needs the previous op on the device, so the caller records the result in
    DURATION_VALID_COLUMN for is_invalid_device_duration to read.
    """
    duration_ns = finite_float_column(df, "DEVICE KERNEL DURATION [ns]")
    gap_ns = finite_float_column(df, "OP TO OP LATENCY [ns]")
    with np.errstate(invalid="ignore"):
        invalid_duration = np.isnan(duration_ns) | (duration_ns < 0)
        suspect_gap = (
            ~np.isnan(gap_ns)
            & (gap_ns < -INVALID_OP_TO_OP_GAP_MIN_NS)
            & (
                np.abs(gap_ns)
                > np.maximum(
                    duration_ns * INVALID_OP_TO_OP_GAP_DURATION_FRACTION,
                    INVALID_OP_TO_OP_GAP_MIN_NS,
                )
            )
        )
    if partitioned and all(column in df.columns for column in OVERLAP_INPUT_COLUMNS):
        suspect_gap &= ~_started_after_predecessor(df, duration_ns, gap_ns)
    return ~(invalid_duration | suspect_gap)


def is_partitioned_capture(df, arch_spec):
    """
    Whether the capture reports more than one worker budget or any subdevice id.

    The same evidence the report uses to show its subdevice columns, read from
    the whole capture, since duration validity is decided before any filter.
    """
    if len(arch_spec.observed_budgets) > 1:
        return True
    if SUB_DEVICE_ID_COLUMN not in df.columns:
        return False
    return (
        count_sub_devices(
            df[SUB_DEVICE_ID_COLUMN].map(
                lambda value: get_op_sub_device_id({SUB_DEVICE_ID_COLUMN: value})
            )
        )
        > 0
    )


def get_analysis_duration_ns(row):
    duration_ns = get_numeric_value(row, "DEVICE KERNEL DURATION [ns]")
    invalid = is_invalid_device_duration(row)
    if invalid:
        return None, True
    return duration_ns, False


def filter_by_signpost(
    df,
    start_signpost=None,
    end_signpost=None,
    ignore_signposts=False,
    print_signposts=False,
):
    signpost_rows = df[df["OP TYPE"] == "signpost"]
    filtered_data = df
    has_filtered_by_signposts = False

    if ignore_signposts:
        print(
            colored(
                "Ignoring all signposts. Using the entire file for analysis.", "cyan"
            )
        )
        return df

    if signpost_rows.empty:
        print(
            colored(
                "No signposts found in the file. Using the entire file for analysis.",
                "yellow",
            )
        )
        return df

    def _strip_signposts(window):
        return window if print_signposts else window[window["OP TYPE"] != "signpost"]

    def _rows_before_idx(idx):
        window = filtered_data.loc[filtered_data.index < idx]
        return _strip_signposts(window)

    def _rows_after_idx(idx):
        window = filtered_data.loc[filtered_data.index > idx]
        return _strip_signposts(window)

    if start_signpost:
        matching = signpost_rows[signpost_rows["OP CODE"] == start_signpost]

        if len(matching) > 0:
            print(colored(f"Using operations after '{start_signpost}'.", "cyan"))
            has_filtered_by_signposts = True
            filtered_data = _rows_after_idx(matching.index[0])
        else:
            print(
                colored(
                    f"Specified starting signpost '{start_signpost}' not found.",
                    "yellow",
                )
            )

    if end_signpost:
        matching = signpost_rows[signpost_rows["OP CODE"] == end_signpost]

        if len(matching) > 0:
            index = 0
            print(colored(f"Using operations until '{end_signpost}'.", "cyan"))

            # If you supply the same signpost for start and end, we need to find the next occurrence if it exists
            if start_signpost == end_signpost:
                index = index + 1
                if len(matching) > 2:
                    print(
                        colored(
                            f"Multiple occurrences of signpost '{end_signpost}' found. Using the second occurrence for the end filter.",
                            "yellow",
                        )
                    )

            if index < len(matching.index):
                has_filtered_by_signposts = True

                filtered_data = _rows_before_idx(matching.index[index])
            else:
                print(
                    colored(
                        f"Not enough occurrences of signpost '{end_signpost}' to apply to both start and end filters.",
                        "yellow",
                    )
                )
        else:
            print(
                colored(
                    f"Specified ending signpost '{end_signpost}' not found.", "yellow"
                )
            )

    if has_filtered_by_signposts:
        return filtered_data

    last_signpost = signpost_rows.iloc[-1]["OP CODE"]
    print(colored(f"Detected signposts: {', '.join(signpost_rows['OP CODE'])}", "cyan"))
    print(colored(f"Using last signpost: {last_signpost} for analysis.", "cyan"))
    window = df[df["OP CODE"].eq(last_signpost).cummax()].iloc[1:]
    return _strip_signposts(window)


def get_datatype_size(datatype):
    match = re.search(r"\d+", datatype)
    return int(match.group()) / 8 if match else 4


def get_attribute_value(attributes, name):
    if not attributes:
        return None

    quoted_match = re.search(
        rf"['\"]{re.escape(name)}['\"]\s*:\s*['\"]([^'\"]+)['\"]", attributes
    )
    if quoted_match:
        return quoted_match.group(1)

    unquoted_match = re.search(
        rf"['\"]{re.escape(name)}['\"]\s*:\s*([^;,\}}\s]+)", attributes
    )
    if unquoted_match:
        return unquoted_match.group(1)

    return None


def get_optional_int_attribute(attributes, name):
    value = get_attribute_value(attributes, name)
    if value is None or value == "std::nullopt":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def get_bool_attribute(attributes, name, default=False):
    value = get_attribute_value(attributes, name)
    if value is None:
        return default
    return value.lower() == "true"


def get_tensor_dim(row, tensor_prefix, dim_name, csv_format):
    return get_value_physical_logical(
        row[get_column_name(f"{tensor_prefix}_{dim_name}", csv_format)]
    )


def get_tensor_batch_size(row, tensor_prefix, csv_format):
    return get_tensor_dim(row, tensor_prefix, "W", csv_format) * get_tensor_dim(
        row, tensor_prefix, "Z", csv_format
    )


def get_sparse_matmul_batch_info(row, csv_format, attributes, active_experts):
    """
    Return (active_batches, dense_sparse_batches, source).

    sparse_matmul's runtime work is the number of non-zero sparsity entries, not the dense expert batch.
    Numeric `nnz` in the CSV is already that exact count. When it is absent, `active_experts` is interpreted
    as the number of active experts per input-A batch group.
    """
    input_0_batch = get_tensor_batch_size(row, "INPUT_0", csv_format)
    input_1_batch = get_tensor_batch_size(row, "INPUT_1", csv_format)
    is_input_a_sparse = get_bool_attribute(
        attributes, "is_input_a_sparse", default=False
    )
    is_input_b_sparse = get_bool_attribute(
        attributes, "is_input_b_sparse", default=True
    )

    if is_input_a_sparse and is_input_b_sparse:
        input_a_batch_groups = 1
        dense_sparse_batches = input_1_batch
    elif is_input_a_sparse:
        input_a_batch_groups = (
            max(1, input_0_batch // input_1_batch) if input_1_batch else input_0_batch
        )
        dense_sparse_batches = input_a_batch_groups * input_1_batch
    else:
        input_a_batch_groups = input_0_batch
        dense_sparse_batches = (
            input_a_batch_groups * input_1_batch
            if is_input_b_sparse
            else max(input_0_batch, input_1_batch)
        )

    nnz = get_optional_int_attribute(attributes, "nnz")
    if nnz is not None:
        return nnz, dense_sparse_batches, "csv_nnz"

    if active_experts is None:
        return None, dense_sparse_batches, "missing"

    return active_experts * input_a_batch_groups, dense_sparse_batches, "active_experts"


def visible_length(s):
    return len(re.sub(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])", "", s))


def pad_string(string, length, align="left"):
    visible_len = visible_length(string)
    padding = " " * (length - visible_len)
    return padding + string if align == "right" else string + padding


def evaluate_fidelity(
    input_0_datatype, input_1_datatype, output_datatype, math_fidelity
):
    integer_types = {"UINT8", "UINT16", "INT32", "UINT32"}

    if (
        input_0_datatype in integer_types
        or input_1_datatype in integer_types
        or output_datatype in integer_types
    ):
        return (
            "not_applicable",
            "Fidelity evaluation is not applicable for integer datatypes (UINT8, UINT16, INT32, UINT32).",
        )

    mantissa_bits = {"FLOAT32": 23, "BFLOAT16": 8, "BFLOAT8_B": 7, "BFLOAT4_B": 3}
    try:
        in0_bits = mantissa_bits[input_0_datatype]  # activations -> srcB (7 bits)
        in1_bits = mantissa_bits[input_1_datatype]  # weights -> srcA (5 bits)
        out_bits = mantissa_bits[output_datatype]
    except KeyError as e:
        return (
            "unknown",
            f"Datatype {e.args[0]} is not supported for fidelity evaluation.",
        )

    if in0_bits == 8 and out_bits >= 7:
        if math_fidelity == "HiFi4":
            return (
                "sufficient",
                "HiFi2 may also work, it discards the lowest bit of the activations and has 2x the throughput of HiFi4",
            )
        elif math_fidelity in ("HiFi3", "HiFi2"):
            return (
                "too_low",
                "If your matmuls are not FLOP-bound use HiFi4 with BF16 activations for full accuracy",
            )
        elif math_fidelity == "LoFi":
            return (
                "too_low",
                "Use HiFi2 or HiFi4 with BF16 activations for improved accuracy",
            )
        else:
            assert False, f"Unknown math fidelity: {math_fidelity}"
    elif in0_bits == 8 and out_bits == 3:
        if math_fidelity == "HiFi4":
            return (
                "too_high",
                "HiFi2 is very likely to work for BFP4 output; it discards the lowest bit of the activations and has 2x the throughput of HiFi4",
            )
        elif math_fidelity == "HiFi3":
            return (
                "too_high",
                "HiFi2 is very likely to work for BFP4 output and has higher throughput than HiFi3",
            )
        elif math_fidelity == "HiFi2":
            return (
                "sufficient",
                "LoFi might also be sufficient with BFP4 output and has almost 2x the throughput of HiFi2",
            )
        elif math_fidelity == "LoFi":
            return (
                "too_low",
                "HiFi2 may give better accuracy for large matmuls with many intermediate accumulations",
            )
        else:
            assert False, f"Unknown math fidelity: {math_fidelity}"
    elif in1_bits >= 7 and out_bits >= 7:
        if math_fidelity == "HiFi4":
            return (
                "too_high",
                "HiFi2 is sufficient for BFP8 multiplication and has 2x the throughput of HiFi4",
            )
        elif math_fidelity == "HiFi3":
            return (
                "too_high",
                "HiFi2 is sufficient for BFP8 multiplication and has higher throughput than HiFi3",
            )
        elif math_fidelity == "HiFi2":
            return "sufficient", None
        elif math_fidelity == "LoFi":
            return (
                "too_low",
                "HiFi2 is recommended for accuracy; LoFi discards the lowest 2 bits of the weights",
            )
        else:
            assert False, f"Unknown math fidelity: {math_fidelity}"
    elif in1_bits >= 7 and out_bits == 3:
        if math_fidelity == "HiFi4":
            return (
                "too_high",
                "HiFi2 is sufficient for BFP8 multiplication and has 2x the throughput of HiFi4",
            )
        elif math_fidelity == "HiFi3":
            return (
                "too_high",
                "HiFi2 is sufficient for BFP8 multiplication and has higher throughput than HiFi3",
            )
        elif math_fidelity == "HiFi2":
            return (
                "sufficient",
                "LoFi might also be sufficient with BFP4 output and has almost 2x the throughput of HiFi2",
            )
        elif math_fidelity == "LoFi":
            return (
                "too_low",
                "HiFi2 may give slightly better accuracy for large matmuls with many intermediate accumulations",
            )
        else:
            assert False, f"Unknown math fidelity: {math_fidelity}"
    elif in1_bits == 3:
        if math_fidelity == "LoFi":
            return "sufficient", None
        else:
            return (
                "too_high",
                "LoFi is sufficient with BFP4 weights, use it for much higher throughput",
            )
    else:
        print(
            f"Using {math_fidelity} for {input_0_datatype}/{input_1_datatype} inputs and {output_datatype} output"
        )
        print(f"Bits: {in0_bits}/{in1_bits}/{out_bits}")
        return (
            "unknown",
            f"Using {math_fidelity} for {input_0_datatype}/{input_1_datatype} inputs and {output_datatype} output",
        )


class MatmulAnalysis(NamedTuple):
    """
    What analyze_matmul modelled for one matmul row.

    Every field defaults to "nothing modelled" so that the early exit for a
    malformed shape names only the fields that survive it. Restating the whole
    result positionally instead invites the two returns to drift apart, and
    reading the defaults is how a caller sees which figures an unknown shape
    costs. Still a tuple, so positional unpacking keeps working.
    """

    dram_speed_gb_s: Optional[float] = None
    dram_percentage: Optional[float] = None
    flops: Optional[float] = None
    flops_percentage: Optional[float] = None
    size: Optional[str] = None
    memory_info: Optional[str] = None
    math_fidelity: Optional[str] = None
    is_dram_sharded: bool = False
    core_count: Optional[int] = None
    total_data_size_bytes: Optional[int] = None
    is_sparse_matmul: bool = False
    sparse_active_batches_missing: bool = False
    sparse_active_source: Optional[str] = None


@dataclass(frozen=True)
class DeclaredRoofline:
    """DRAM and FLOPs figures of an op from the work it declares, not from its shapes."""

    dram_speed_gb_s: Optional[float] = None
    dram_percentage: Optional[float] = None
    flops: Optional[float] = None
    flops_percentage: Optional[float] = None
    math_fidelity: Optional[str] = None
    dram_bytes: Optional[int] = None


# ATTRIBUTES keys through which an op declares its work on one device (generic_op
# writes them from ProgramDescriptor.performance); std::nullopt means not declared.
DECLARED_PREFIX = "declared_"
DECLARED_DRAM_BYTES_READ = "declared_dram_bytes_read"
DECLARED_DRAM_BYTES_WRITTEN = "declared_dram_bytes_written"
DECLARED_FLOPS = "declared_flops"
DECLARED_MATH_FIDELITY = "declared_math_fidelity"
MATH_FIDELITIES = ("HiFi4", "HiFi3", "HiFi2", "LoFi")

# No op does this much work on one device: about 100 s at the peak FLOP rate of
# any supported chip, or 72 PB of DRAM traffic. A larger or negative declaration
# is a bug in the op, so it is read as undeclared rather than reported.
MAX_PLAUSIBLE_DECLARED_COUNT = 1 << 56

# Per-op key, not a report column: whether DRAM % and FLOPs % came from the
# op's declared work rather than from its shapes.
DECLARED_KEY = "Declared Work"


def get_declared_count(attributes, name):
    """A declared byte or FLOP count, or None if absent or not plausible."""
    value = get_optional_int_attribute(attributes, name)
    if value is None or value < 0 or value > MAX_PLAUSIBLE_DECLARED_COUNT:
        return None
    return value


def known_math_fidelity(value) -> Optional[str]:
    """HiFi4, HiFi3, HiFi2 or LoFi from a fidelity cell or attribute, else None."""
    if value is None or not isinstance(value, str):
        return None
    value = value.strip().removeprefix("MathFidelity::")
    return value if value in MATH_FIDELITIES else None


def analyze_declared_roofline(
    row, arch_spec: ArchitectureSpec
) -> Optional[DeclaredRoofline]:
    """The op's DRAM and FLOPs utilization from its declared work, or None if it declares none."""
    attributes = (
        row["ATTRIBUTES"] if "ATTRIBUTES" in row and pd.notna(row["ATTRIBUTES"]) else ""
    )
    # Almost no op declares anything; skip the attribute scans for those.
    if not isinstance(attributes, str) or DECLARED_PREFIX not in attributes:
        return None
    bytes_read = get_declared_count(attributes, DECLARED_DRAM_BYTES_READ)
    bytes_written = get_declared_count(attributes, DECLARED_DRAM_BYTES_WRITTEN)
    flop_count = get_declared_count(attributes, DECLARED_FLOPS)
    if bytes_read is None and bytes_written is None and flop_count is None:
        return None

    declared_fidelity = get_attribute_value(attributes, DECLARED_MATH_FIDELITY)
    if declared_fidelity in (None, "std::nullopt"):
        math_fidelity = known_math_fidelity(row.get("MATH FIDELITY"))
    else:
        math_fidelity = known_math_fidelity(declared_fidelity)

    dram_bytes = None
    if bytes_read is not None or bytes_written is not None:
        dram_bytes = (bytes_read or 0) + (bytes_written or 0)

    duration_ns, _ = get_analysis_duration_ns(row)
    duration_s = duration_seconds(duration_ns)
    if duration_s is None:
        return DeclaredRoofline(math_fidelity=math_fidelity, dram_bytes=dram_bytes)

    dram_speed_gb_s = dram_bytes / duration_s / 1e9 if dram_bytes is not None else None
    flops = flop_count / duration_s if flop_count is not None else None
    flops_percentage = None
    if flops is not None and math_fidelity is not None:
        core_count = get_core_count(row, "CORE COUNT", default=arch_spec.worker_cores)
        peak_flops = arch_spec.peak_flops(math_fidelity, core_count)
        if peak_flops:
            flops_percentage = flops / peak_flops * 100

    return DeclaredRoofline(
        dram_speed_gb_s=dram_speed_gb_s,
        dram_percentage=arch_spec.dram_percentage(dram_speed_gb_s),
        flops=flops,
        flops_percentage=flops_percentage,
        math_fidelity=math_fidelity,
        dram_bytes=dram_bytes,
    )


def analyze_matmul(
    row,
    csv_format=CsvFormat.V2,
    arch_spec: ArchitectureSpec = None,
    active_experts: Optional[int] = None,
):
    if arch_spec is None:
        arch_spec = ArchitectureSpec.from_name("wormhole")

    input_0_from_dram = "DRAM" in row["INPUT_0_MEMORY"]
    input_1_from_dram = "DRAM" in row["INPUT_1_MEMORY"]

    duration_ns, _ = get_analysis_duration_ns(row)
    duration_s = duration_seconds(duration_ns)

    core_count = get_core_count(row, "CORE COUNT")
    math_fidelity = row["MATH FIDELITY"]

    # Check for DRAM-sharded program config
    attributes = row["ATTRIBUTES"] if pd.notna(row["ATTRIBUTES"]) else ""
    is_dram_sharded = (
        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig" in attributes
    )
    is_sparse_matmul = "SparseMatmul" in row["OP CODE"]

    # The profiler's CORE COUNT describes the enclosing worker grid for this
    # program config. The compute kernel runs on one DRAM-interface worker per
    # active port/channel instead: 12 on Wormhole, 8 on P150, and 7 on P100.
    # Without a spec there is no DRAM-interface worker count, so CORE COUNT stands.
    if is_dram_sharded and arch_spec.has_peaks:
        core_count = arch_spec.dram_sharded_matmul_cores

    peak_flops_value = arch_spec.peak_flops(math_fidelity, core_count)

    memory_info = f"({row['INPUT_0_DATATYPE']} {row['INPUT_0_MEMORY'].replace('DEV_0_', '')} @ {row['INPUT_1_DATATYPE']} {row['INPUT_1_MEMORY'].replace('DEV_0_', '')} => {row['OUTPUT_0_DATATYPE']} {row['OUTPUT_0_MEMORY'].replace('DEV_0_', '')})"

    input_0_w = get_tensor_dim(row, "INPUT_0", "W", csv_format)
    input_0_z = get_tensor_dim(row, "INPUT_0", "Z", csv_format)
    input_0_y = get_tensor_dim(row, "INPUT_0", "Y", csv_format)
    input_0_x = get_tensor_dim(row, "INPUT_0", "X", csv_format)
    input_1_w = get_tensor_dim(row, "INPUT_1", "W", csv_format)
    input_1_z = get_tensor_dim(row, "INPUT_1", "Z", csv_format)
    input_1_y = get_tensor_dim(row, "INPUT_1", "Y", csv_format)
    input_1_x = get_tensor_dim(row, "INPUT_1", "X", csv_format)
    output_0_w = get_tensor_dim(row, "OUTPUT_0", "W", csv_format)
    output_0_z = get_tensor_dim(row, "OUTPUT_0", "Z", csv_format)
    output_0_y = get_tensor_dim(row, "OUTPUT_0", "Y", csv_format)
    output_0_x = get_tensor_dim(row, "OUTPUT_0", "X", csv_format)

    dimensions = (
        input_0_w,
        input_0_z,
        input_0_y,
        input_0_x,
        input_1_w,
        input_1_z,
        input_1_y,
        input_1_x,
        output_0_w,
        output_0_z,
        output_0_y,
        output_0_x,
    )
    if any(dimension is None for dimension in dimensions):
        # A malformed shape cell costs this op its modelled figures rather than
        # aborting the whole report on the arithmetic below. is_sparse_matmul
        # still holds - an op is sparse by op code, not by shape - but
        # sparse_active_batches_missing deliberately stays False: the active
        # batch count is unknowable without the shapes, and this op has no
        # modelled figures for it to qualify, so warning about it would point
        # the reader at active_experts when the real fault is the shape cell.
        return MatmulAnalysis(
            size="unknown shape",
            memory_info=memory_info,
            math_fidelity=math_fidelity,
            is_dram_sharded=is_dram_sharded,
            core_count=core_count,
            is_sparse_matmul=is_sparse_matmul,
        )

    M, K, N = input_0_y, input_0_x, input_1_x
    W = max(input_0_w, input_1_w)
    Z = max(input_0_z, input_1_z)

    total_data_size_bytes = 0
    sparse_active_batches_missing = False
    sparse_active_source = None
    sparse_active_batches = None
    sparse_dense_batches = None

    if is_sparse_matmul:
        sparse_active_batches, sparse_dense_batches, sparse_active_source = (
            get_sparse_matmul_batch_info(row, csv_format, attributes, active_experts)
        )
        if sparse_active_batches is None:
            sparse_active_batches_missing = True
            total_data_size_bytes = None
            flops = None
        else:
            total_data_size_bytes = 0
            if input_0_from_dram:
                total_data_size_bytes += (
                    M
                    * K
                    * get_datatype_size(row["INPUT_0_DATATYPE"])
                    * sparse_active_batches
                )
            if input_1_from_dram:
                total_data_size_bytes += (
                    K
                    * N
                    * get_datatype_size(row["INPUT_1_DATATYPE"])
                    * sparse_active_batches
                )
            if "DRAM" in row["OUTPUT_0_MEMORY"]:
                total_data_size_bytes += (
                    M
                    * N
                    * get_datatype_size(row["OUTPUT_0_DATATYPE"])
                    * sparse_active_batches
                )
            flops = (
                (M * K * N * sparse_active_batches * 2) / duration_s
                if duration_s
                else None
            )
    else:
        if input_0_from_dram:
            total_data_size_bytes += (
                input_0_w
                * input_0_y
                * input_0_z
                * input_0_x
                * get_datatype_size(row["INPUT_0_DATATYPE"])
            )
        if input_1_from_dram:
            total_data_size_bytes += (
                input_1_w
                * input_1_y
                * input_1_z
                * input_1_x
                * get_datatype_size(row["INPUT_1_DATATYPE"])
            )

        # Always include output if it's written to DRAM
        if "DRAM" in row["OUTPUT_0_MEMORY"]:
            total_data_size_bytes += (
                output_0_w
                * output_0_y
                * output_0_z
                * output_0_x
                * get_datatype_size(row["OUTPUT_0_DATATYPE"])
            )

        flops = (M * K * N * W * Z * 2) / duration_s if duration_s else None

    if duration_s is None:
        total_data_size_bytes = None
        flops = None

    dram_speed_gb_s = (
        (total_data_size_bytes / duration_s) / 1e9
        if duration_s
        and total_data_size_bytes is not None
        and total_data_size_bytes > 0
        else None
    )

    batch = W * Z
    if is_sparse_matmul:
        if sparse_active_batches is None:
            size = f"active=?/{sparse_dense_batches} x {M} x {K} x {N}"
        else:
            size = f"active={sparse_active_batches}/{sparse_dense_batches} x {M} x {K} x {N}"
    else:
        size = f"b={{{batch}}} x {M} x {K} x {N}" if batch > 1 else f"{M} x {K} x {N}"

    dram_percentage = arch_spec.dram_percentage(dram_speed_gb_s)
    flops_percentage = (
        (flops / peak_flops_value) * 100
        if flops is not None and peak_flops_value
        else None
    )

    return MatmulAnalysis(
        dram_speed_gb_s=dram_speed_gb_s,
        dram_percentage=dram_percentage,
        flops=flops,
        flops_percentage=flops_percentage,
        size=size,
        memory_info=memory_info,
        math_fidelity=math_fidelity,
        is_dram_sharded=is_dram_sharded,
        core_count=core_count,  # The potentially adjusted core count
        total_data_size_bytes=total_data_size_bytes,
        is_sparse_matmul=is_sparse_matmul,
        sparse_active_batches_missing=sparse_active_batches_missing,
        sparse_active_source=sparse_active_source,
    )


def analyze_halo(row):
    attributes = row["ATTRIBUTES"] if pd.notna(row["ATTRIBUTES"]) else ""

    try:
        window_hw = attributes.split("window_hw=")[1].split(";")[0:2]
        window_hw = ",".join(window_hw[0:2])
    except (IndexError, AttributeError):
        window_hw = "x"

    try:
        stride_hw = attributes.split("stride_hw=")[1].split(";")[0:2]
        stride_hw = ",".join(stride_hw[0:2])
    except (IndexError, AttributeError):
        stride_hw = "x"

    try:
        pad_hw = attributes.split("padding=")[1].split(";")[0:4]
        pad_hw = ",".join(pad_hw[0:4])
    except (IndexError, AttributeError):
        pad_hw = "x"

    try:
        dilation_hw = attributes.split("dilation_hw=")[1].split(";")[0:2]
        dilation_hw = ",".join(dilation_hw[0:2])
    except (IndexError, AttributeError):
        dilation_hw = "x"

    try:
        memory_layout = (
            attributes.split("memory_layout=")[1].split(";")[0].split("::")[1]
        )
    except (IndexError, AttributeError):
        memory_layout = "x"

    config = f"w={window_hw} s={stride_hw} p={pad_hw} d={dilation_hw} | {memory_layout}"

    return config


def get_conv_window_hw(attributes) -> Optional[Tuple[int, int]]:
    """
    Window height and width from a conv op's ATTRIBUTES cell, or None.

    Guarded like every other attribute read in analyze_conv: ATTRIBUTES is
    untrusted, and a cell that does not record a window must cost this op its
    modelled figures rather than aborting the whole report. The two values are
    multiplied into the modelled FLOP figure, so they go through the same
    coercion policy as a tensor dimension rather than a bare int() - which also
    keeps a cell of thousands of digits from raising on the conversion.
    """
    try:
        window = attributes.split("window_hw")[1].split("; ")[0][2:-1].split(";")
    except (IndexError, AttributeError):
        return None

    if len(window) < 2:
        return None

    height = tensor_dim_from_value(window[0])
    width = tensor_dim_from_value(window[1])
    if height is None or width is None:
        return None

    return height, width


def analyze_conv(row, csv_format=CsvFormat.V2, arch_spec: ArchitectureSpec = None):
    if arch_spec is None:
        arch_spec = ArchitectureSpec.from_name("wormhole")

    duration_ns, _ = get_analysis_duration_ns(row)
    duration_s = duration_seconds(duration_ns)

    # Conv scores against the cores it actually used, as matmul does, rather than
    # against the grid it was given. That is subdevice-safe by construction, so
    # the per-op budget is not needed here.
    core_count = get_core_count(row, "CORE COUNT")
    math_fidelity = row["MATH FIDELITY"]

    # Check for DRAM-sharded program config
    attributes = row["ATTRIBUTES"] if pd.notna(row["ATTRIBUTES"]) else ""

    peak_flops_value = arch_spec.peak_flops(math_fidelity, core_count)

    NHW = get_value_physical_logical(row[get_column_name("OUTPUT_0_Y", csv_format)])
    CH_IN = get_value_physical_logical(row[get_column_name("INPUT_0_X", csv_format)])
    W = get_conv_window_hw(attributes)
    CH_OUT = get_value_physical_logical(row[get_column_name("INPUT_1_X", csv_format)])

    if NHW is None or CH_IN is None or CH_OUT is None or W is None:
        # A malformed shape cell, or an ATTRIBUTES cell that records no window,
        # costs this op its modelled figures rather than aborting the report.
        flops = None
        size = "unknown shape"
    else:
        M, K, N = NHW, CH_IN * W[0] * W[1], CH_OUT
        flops = (M * K * N * 2) / duration_s if duration_s else None
        size = f"{M} x {K} x {N}"
    memory_info = f"({row['INPUT_0_DATATYPE']} {row['INPUT_0_MEMORY'].replace('DEV_0_', '')} @ {row['INPUT_1_DATATYPE']} {row['INPUT_1_MEMORY'].replace('DEV_0_', '')} => {row['OUTPUT_0_DATATYPE']} {row['OUTPUT_0_MEMORY'].replace('DEV_0_', '')})"

    flops_percentage = (
        (flops / peak_flops_value) * 100
        if flops is not None and peak_flops_value
        else None
    )

    try:
        act_block_h_ntiles = int(
            attributes.split("act_block_h_ntiles")[1][1:].split(";")[0]
        )
    except (IndexError, ValueError):
        act_block_h_ntiles = "x"

    try:
        enable_act_double_buffer = (
            "true" == attributes.split("enable_act_double_buffer': '")[1].split("'")[0]
        )
    except (IndexError, ValueError):
        enable_act_double_buffer = "x"

    try:
        enable_split_reader = (
            "true" == attributes.split("enable_split_reader': '")[1].split("'")[0]
        )
    except (IndexError, ValueError):
        enable_split_reader = "x"

    try:
        per_core_out_matrix_height_ntile = int(
            attributes.split("per_core_out_matrix_height_ntile")[1][1:].split(";")[0]
        )
    except (IndexError, ValueError):
        per_core_out_matrix_height_ntile = "x"

    config = f"[ABH={per_core_out_matrix_height_ntile}|{act_block_h_ntiles}"
    if enable_act_double_buffer:
        config += " ADB"
    if enable_split_reader:
        config += " SR"
    config += "]"

    return (
        flops,
        flops_percentage,
        size,
        memory_info,
        math_fidelity,
        config,
    )


def overlap_cells(overlap_ns, busy_ns):
    """
    The Overlap and Busy Time cells for one op, from nanoseconds.

    Overlap is left blank at zero, so the column only draws the eye to ops that
    actually ran concurrently; busy time is kept at zero, since it is summed.
    """
    return (
        Cell(overlap_ns / 1000 if overlap_ns else None, unit="μs", decimals=0),
        Cell(busy_ns / 1000 if busy_ns is not None else None, unit="μs", decimals=0),
    )


def idle_cell(idle_ns):
    """The Idle Time cell for one op, from nanoseconds; blank when unmeasured."""
    return Cell(idle_ns / 1000 if idle_ns is not None else None, unit="μs", decimals=0)


def us_from_ns(ns: Optional[float]) -> Optional[float]:
    return ns / 1000 if ns is not None else None


def analyze_measured(row, output, arch_spec):
    """
    Cells of the measured block: NoC-trace DRAM bytes, perf counters, sum-zone
    CB waits and chip arrival. Rates come from annotate_measured, which divided
    each device's figures by that device's own duration before merging.
    """
    cells = {}
    read = get_numeric_value(row, measured.MEAS_DRAM_READ)
    write = get_numeric_value(row, measured.MEAS_DRAM_WRITE)
    total = None if read is None and write is None else (read or 0) + (write or 0)
    speed = get_numeric_value(row, measured.MEAS_DRAM_GB_S)
    cells["Measured DRAM Bytes"] = Cell(int(total) if total is not None else None)
    cells["Measured DRAM"] = Cell(speed, unit="GB/s", decimals=0)
    cells["Measured DRAM %"] = Cell(
        arch_spec.dram_percentage(speed), unit="%", decimals=1
    )
    modelled = output["DRAM Bytes"].raw_value
    ratio = total / modelled if total is not None and modelled else None
    if ratio is not None:
        mismatch = abs(ratio - 1) > measured.DRAM_MODEL_MISMATCH
    elif total is not None and modelled == 0:
        # A zero-byte model has no ratio, but any measured traffic contradicts it.
        mismatch = total > 0
    else:
        mismatch = None
    cells["Measured/Modelled DRAM"] = Cell(ratio, decimals=2)
    cells["DRAM Model Mismatch"] = Cell(mismatch)
    counters = measured.counter_values(row)
    for key, header in measured.COUNTER_HEADERS:
        cells[header] = Cell(counters[key], unit="%", decimals=1)
    last_in = get_int(row, measured.XCHIP_LAST_IN)
    last_out = get_int(row, measured.XCHIP_LAST_OUT)
    cells["Last Chip In"] = Cell(last_in)
    cells["Last Chip Out"] = Cell(last_out)
    for header, column in (
        ("Arrival Spread", measured.XCHIP_IN_SPREAD),
        ("Finish Spread", measured.XCHIP_OUT_SPREAD),
        ("Self Arrival Lead", measured.XCHIP_SELF_WAIT),
        ("Chip Sync Error", measured.XCHIP_SYNC_ERROR),
    ):
        cells[header] = Cell(
            us_from_ns(get_numeric_value(row, column)), unit="μs", decimals=1
        )
    cells["Bound By"] = Cell("")
    return cells


def analyze_op(
    row,
    prev_row,
    csv_format=CsvFormat.V2,
    arch_spec: ArchitectureSpec = None,
    active_experts: Optional[int] = None,
    prev_row_invalid_duration: Optional[bool] = None,
):
    if arch_spec is None:
        arch_spec = ArchitectureSpec.from_name("wormhole")

    # OP CODE is CSV text reported verbatim, and it reaches the terminal table,
    # the stacked report and --csv. Sanitize it once, here, rather than at each.
    op_code = Cell(sanitize_text(row["OP CODE"]))
    cores = Cell(get_core_count(row, "CORE COUNT"))
    # Unexpected numeric-looking IDs are preserved as text by the reader;
    # formatting must not round them into a different, valid-looking ID.
    sub_device_id = Cell(get_op_sub_device_id(row), as_text=True)
    available_cores = Cell(get_op_available_cores(row, arch_spec.worker_cores))
    duration_ns, invalid_device_duration = get_analysis_duration_ns(row)
    device_time = Cell(
        duration_ns / 1000 if duration_ns is not None else None,
        unit="μs",
        decimals=0,
    )

    # Calculate op-to-op gap only if there's a valid previous non-signpost operation
    raw_gap_ns = get_numeric_value(row, "OP TO OP LATENCY [ns]")
    # The caller already resolved this for the previous row on its last pass;
    # recomputing it here made validity a ~4x per-row cost. Fall back to
    # computing it when a caller does not thread it through.
    if prev_row_invalid_duration is None:
        prev_row_invalid_duration = prev_row is not None and is_invalid_device_duration(
            prev_row
        )
    prev_invalid_device_duration = prev_row is not None and prev_row_invalid_duration
    current_or_prev_duration_invalid = (
        invalid_device_duration or prev_invalid_device_duration
    )
    # A negative gap is kept: the op started before its predecessor finished,
    # which is what concurrent subdevices look like, and blanking it would hide
    # that. gap_time() leaves it out of every total, since overlapped time is
    # not time between ops.
    if (
        prev_row is not None
        and prev_row["OP TYPE"] != "signpost"
        and raw_gap_ns is not None
        and not (
            current_or_prev_duration_invalid
            and abs(raw_gap_ns) > INVALID_OP_TO_OP_GAP_MIN_NS
        )
    ):
        op_to_op_gap = Cell(
            raw_gap_ns / 1000,
            unit="μs",
            decimals=0,
        )
    else:
        op_to_op_gap = Cell(None, unit="μs", decimals=0)

    # Set by annotate_overlap before merging.
    if device_time.raw_value is not None:
        overlap, busy_time_cell = overlap_cells(
            get_numeric_value(row, OVERLAP_COLUMN),
            get_numeric_value(row, OVERLAP_BUSY_COLUMN),
        )
        idle_time_cell = idle_cell(get_numeric_value(row, OVERLAP_IDLE_COLUMN))
    else:
        overlap, busy_time_cell = overlap_cells(None, None)
        idle_time_cell = idle_cell(None)

    def get_entry(k: str) -> Union[str, None]:
        return row[k] if k in row else None

    output_datatype = get_entry("OUTPUT_0_DATATYPE")
    input_0_datatype = get_entry("INPUT_0_DATATYPE")
    input_1_datatype = get_entry("INPUT_1_DATATYPE")
    # pandas reads a blank datatype as NaN, which --csv would write as "nan".
    # Only the cells change: the op-code text below interpolates the raw values.
    output_datatype_cell = Cell(output_datatype if pd.notna(output_datatype) else None)
    input_0_datatype_cell = Cell(
        input_0_datatype if pd.notna(input_0_datatype) else None
    )
    input_1_datatype_cell = Cell(
        input_1_datatype if pd.notna(input_1_datatype) else None
    )
    short_name = lambda n: {
        "FLOAT32": "FP32",
        "BFLOAT16": "BF16",
        "BFLOAT8_B": "BFP8",
        "BFLOAT4_B": "BFP4",
    }.get(n, n)

    dram_speed = Cell(None, unit="GB/s", decimals=0)
    dram_percentage = Cell(None, unit="%", decimals=1)
    flops = Cell(None, unit="TFLOPs", decimals=1)
    flops_percentage = Cell(None, unit="%", decimals=1)
    dram_bytes = Cell(None)
    is_sparse_matmul = False
    sparse_active_batches_missing = False
    sparse_active_source = None

    math_fidelity = ""
    math_fidelity += (
        f"{short_name(input_0_datatype)}" if pd.notna(input_0_datatype) else ""
    )
    math_fidelity += (
        f", {short_name(input_1_datatype)}" if pd.notna(input_1_datatype) else ""
    )
    math_fidelity += (
        f" => {short_name(output_datatype)}" if pd.notna(output_datatype) else ""
    )
    math_fidelity_cell = Cell(math_fidelity.strip())

    is_dram_sharded = False
    # Which roofline model ran for this op. Downstream consumers need it to tell an op that was
    # never analysed apart from one whose DRAM/FLOPs figures were measured and found low: both
    # otherwise leave the same blank cells.
    bound_analysis = BOUND_ANALYSIS_NONE

    declared = analyze_declared_roofline(row, arch_spec)
    if declared is not None:
        # The op's own declaration takes precedence over a model inferred from its shapes
        bound_analysis = BOUND_ANALYSIS_FULL
        dram_speed = Cell(declared.dram_speed_gb_s, unit="GB/s", decimals=0)
        dram_percentage = Cell(declared.dram_percentage, unit="%", decimals=1)
        flops = Cell(
            declared.flops / 1e12 if declared.flops is not None else None,
            unit="TFLOPs",
            decimals=1,
        )
        flops_percentage = Cell(declared.flops_percentage, unit="%", decimals=1)
        dram_bytes = Cell(declared.dram_bytes)
        if declared.math_fidelity:
            math_fidelity_cell = Cell(
                f"{declared.math_fidelity} {math_fidelity}".strip()
            )
    elif "Matmul" in op_code.raw_value:
        bound_analysis = BOUND_ANALYSIS_FULL
        matmul = analyze_matmul(row, csv_format, arch_spec, active_experts)
        is_dram_sharded = matmul.is_dram_sharded
        is_sparse_matmul = matmul.is_sparse_matmul
        sparse_active_batches_missing = matmul.sparse_active_batches_missing
        sparse_active_source = matmul.sparse_active_source
        math_fidelity = matmul.math_fidelity

        op_code = Cell(f"{op_code.raw_value} {matmul.size}")
        dram_speed = Cell(matmul.dram_speed_gb_s, unit="GB/s", decimals=0)
        dram_percentage = Cell(matmul.dram_percentage, unit="%", decimals=1)
        flops = Cell(
            (
                matmul.flops / 1e12
                if matmul.flops is not None and pd.notna(matmul.flops)
                else None
            ),
            unit="TFLOPs",
            decimals=1,
        )
        flops_percentage = Cell(matmul.flops_percentage, unit="%", decimals=1)
        dram_bytes = Cell(matmul.total_data_size_bytes)
        # The potentially adjusted core count: a DRAM-sharded matmul runs on the
        # DRAM-interface workers rather than the grid CORE COUNT reports.
        cores.raw_value = matmul.core_count

        math_fidelity_cell = Cell(
            f"{math_fidelity} {short_name(input_0_datatype)} x {short_name(input_1_datatype)} => {short_name(output_datatype)}".strip()
            if math_fidelity
            else None
        )
    elif any(x in op_code.raw_value for x in ["OptimizedConvNew", "Conv2d"]):
        bound_analysis = BOUND_ANALYSIS_FLOPS_ONLY
        (
            flops,
            flops_percentage,
            size,
            memory_info,
            math_fidelity,
            config,
        ) = analyze_conv(row, csv_format, arch_spec)
        op_code = Cell(f"{op_code.raw_value} {size} {config}")
        dram_speed = Cell(None, unit="GB/s", decimals=0)
        dram_percentage = Cell(None, unit="%", decimals=1)
        flops = Cell(
            flops / 1e12 if pd.notna(flops) else None, unit="TFLOPs", decimals=1
        )
        flops_percentage = Cell(flops_percentage, unit="%", decimals=1)
        math_fidelity_cell = Cell(
            f"{math_fidelity} {short_name(input_0_datatype)} x {short_name(input_1_datatype)} => {short_name(output_datatype)}".strip()
            if math_fidelity
            else None
        )
    elif "HaloDeviceOperation" in op_code.raw_value:
        config = analyze_halo(row)
        op_code = Cell(f"{op_code.raw_value} {config}")
        dram_speed = Cell(None, unit="GB/s", decimals=0)
        dram_percentage = Cell(None, unit="%", decimals=1)
        flops = Cell(None, unit="TFLOPs", decimals=1)
        flops_percentage = Cell(None, unit="%", decimals=1)
    # No roofline model runs without the architecture's peaks.
    if not arch_spec.has_peaks:
        bound_analysis = BOUND_ANALYSIS_NONE
    device_id = Cell(get_int(row, "DEVICE ID"))

    output = {
        "ID": None,
        "Bound": Cell(""),
        "OP Code": op_code,
        "Device": device_id,
        "Device Time": device_time,
        "Op-to-Op Gap": op_to_op_gap,
        "Overlap": overlap,
        BUSY_TIME_KEY: busy_time_cell,
        IDLE_TIME_KEY: idle_time_cell,
        "Cores": cores,
        "Sub Device ID": sub_device_id,
        "Available Cores": available_cores,
        "DRAM": dram_speed,
        "DRAM %": dram_percentage,
        "FLOPs": flops,
        "FLOPs %": flops_percentage,
        "Math Fidelity": math_fidelity_cell,
        "Output Datatype": output_datatype_cell,
        "Input 0 Datatype": input_0_datatype_cell,
        "Input 1 Datatype": input_1_datatype_cell,
        "DRAM Sharded": Cell(is_dram_sharded),
        "DRAM Bytes": dram_bytes,
        "Sparse Matmul": Cell(is_sparse_matmul),
        "Sparse Active Batches Missing": Cell(sparse_active_batches_missing),
        "Sparse Active Source": Cell(sparse_active_source),
        "Invalid Device Duration": Cell(invalid_device_duration),
        # Set by the caller, which knows whether the row is a signpost: classifying a signpost
        # name would only print an unclassified-operation warning.
        "Op Category": Cell(None),
        "Bound Analysis": Cell(bound_analysis),
        DECLARED_KEY: Cell(declared is not None),
    }

    input_0_memory = Cell(
        row["INPUT_0_MEMORY"] if pd.notna(row["INPUT_0_MEMORY"]) else None
    )

    # Extract program config details
    attributes = row["ATTRIBUTES"] if pd.notna(row["ATTRIBUTES"]) else ""
    in0_block_w = Cell(None)
    out_subblock_h = Cell(None)
    out_subblock_w = Cell(None)

    if "program_config" in attributes:
        match = re.search(r"in0_block_w=(\d+)", attributes)
        if match:
            in0_block_w = Cell(int(match.group(1)))

        match = re.search(r"out_subblock_h=(\d+)", attributes)
        if match:
            out_subblock_h = Cell(int(match.group(1)))

        match = re.search(r"out_subblock_w=(\d+)", attributes)
        if match:
            out_subblock_w = Cell(int(match.group(1)))

    output.update(analyze_measured(row, output, arch_spec))
    output["Input 0 Memory"] = input_0_memory
    output["Inner Dim Block Size"] = in0_block_w
    output["Output Subblock H"] = out_subblock_h
    output["Output Subblock W"] = out_subblock_w

    return output, op_to_op_gap.raw_value


def sum_column(rows, header):
    return sum(
        op_data[header].raw_value
        for op_data in rows
        if op_data[header].raw_value is not None
    )


def summed_op_time(rows):
    """Device time summed over ops, in μs: what the ops cost if run one after another."""
    return sum_column(rows, "Device Time")


def busy_time(rows):
    """
    Time the devices were busy running these ops, in μs: wall-clock on one
    timeline, summed over devices kept separate (see describe_busy_time).

    Equal to summed_op_time unless ops overlapped. A row with a device time but
    no measured busy time - no cycle data, or overlap reporting switched off -
    counts in full, which is the sequential assumption the report makes anyway.
    """
    total = 0
    for op_data in rows:
        device_time = op_data["Device Time"].raw_value
        if device_time is None:
            continue
        busy = op_data.get(BUSY_TIME_KEY, Cell(None)).raw_value
        total += busy if busy is not None else device_time
    return total


def describe_busy_time(device_count, devices_kept_separate):
    """
    Name the report's busy time for the reader.

    On a single device it is wall-clock time. Merged devices ran in parallel,
    so the report takes the busy time of the slowest one - the device whose
    own timeline, busy and idle, was longest. Devices kept separate run on
    clocks that are not synchronised, so their busy times can only be summed,
    which is not elapsed time either.
    """
    if device_count <= 1:
        return "wall-clock busy time"
    if devices_kept_separate:
        return f"busy time summed over {device_count} devices, which ran in parallel"
    return "busy time of the slowest device"


@dataclass
class Timeline:
    """
    The report's time totals, in μs, once overlap has been accounted for.

    summed is what the ops cost run one after another. busy is device time
    with overlap counted once, overlap the op time that overlapped, and idle the
    device's uncovered time between ops - None when overlap is not reported,
    where the profiler's op-to-op gaps stand in for it. On merged devices busy,
    overlap and idle all describe the slowest device's own timeline, which the
    merged rows' Overlap cells - each from whichever device supplied the op's
    timing - need not add up to.
    """

    summed: float
    busy: float
    overlap: float
    idle: Optional[float]
    busy_label: str = "wall-clock busy time"
    has_overlap: bool = False
    slowest_device: bool = False

    @property
    def overlap_phrase(self):
        """The overlap, in words, for the footnote and the stacked-report notes."""
        if self.slowest_device:
            return f"{self.overlap:,.0f} μs of the slowest device's op time overlapped"
        return f"ops overlapped for {self.overlap:,.0f} μs in all"


def measure_timeline(rows, has_overlap, busy_label, slowest_device=None):
    """
    Totals for the reported rows.

    Rows on one device, or devices kept separate, each sit on a single timeline,
    so their busy and idle times add up. Merged rows each take one device's
    timing, so adding theirs mixes devices; slowest_device gives (busy ns,
    idle ns, overlap ns) of the device whose own timeline was longest, to use
    instead.
    """
    summed = summed_op_time(rows)
    if not has_overlap:
        return Timeline(summed, summed, 0.0, None, busy_label)
    if slowest_device is not None:
        busy_ns, idle_ns, overlap_ns = slowest_device
        return Timeline(
            summed,
            busy_ns / 1000,
            overlap_ns / 1000,
            idle_ns / 1000,
            busy_label,
            has_overlap=True,
            slowest_device=True,
        )
    return Timeline(
        summed,
        busy_time(rows),
        sum_column(rows, "Overlap"),
        sum_column(rows, IDLE_TIME_KEY),
        busy_label,
        has_overlap=True,
    )


def advice_gap(op_data, timeline):
    """
    An op's gap for tracing advice, in μs: the device's uncovered idle time
    before it when overlap is measured - a gap another subdevice's work covered
    is not time tracing could save - and the profiler's gap otherwise.
    """
    if timeline is not None and timeline.idle is not None:
        idle = op_data.get(IDLE_TIME_KEY, Cell(None)).raw_value
        if idle is not None:
            return idle
    return visible_gap(op_data)


def visible_gap(op_data):
    """An op's gap since its predecessor, in μs, or 0 when blank or negative (overlapped)."""
    gap = op_data["Op-to-Op Gap"].raw_value
    return gap if gap is not None and gap > 0 else 0


def gap_time(rows):
    """Op-to-op gap summed over ops, in μs; negative gaps are overlap, not time between ops."""
    return sum(visible_gap(op_data) for op_data in rows)


# The Bound cells a modelled roofline can explain an op with, as Bound By names them.
MODELLED_BOUND_BY = {"DRAM": "DRAM", "FLOP": "math", "BOTH": "DRAM and math"}


def verdict(op_data):
    """The per-op "Bound By" line: measured DRAM, then math, then waiting on a chip or a CB, then dispatch."""
    if op_data.get("Bound") is not None and op_data["Bound"].raw_value == "HOST":
        return "host"

    def raw(header):
        return op_data[header].raw_value if header in op_data else None

    def ns(header):
        return raw(header) * 1000 if raw(header) is not None else None

    gap_ns = ns("Op-to-Op Gap")
    return measured.bound_by(
        device=raw("Device"),
        duration_ns=ns("Device Time"),
        gap_ns=gap_ns if gap_ns is not None and gap_ns > 0 else None,
        dram_pct=raw("Measured DRAM %"),
        counters={key: raw(header) for key, header in measured.COUNTER_HEADERS},
        last_in=raw("Last Chip In"),
        self_lead_ns=ns("Self Arrival Lead"),
        sync_error_ns=ns("Chip Sync Error"),
        declared_bound=MODELLED_BOUND_BY.get(raw("Bound"), ""),
    )


def roofline_bound(dram_percentage, flops_percentage, declared=False):
    """
    The Bound cell from DRAM % and FLOPs %, or None when they cannot set it.

    A shape model needs both figures. An op that declares only its bytes or
    only its FLOPs is still bound by that one figure once it reaches the
    threshold, but below it nothing says the other resource is not the limit.
    """
    threshold = measured.BOUND_THRESHOLD_PCT
    # 0.0% is a measurement, not a missing value, so test for None rather than truthiness.
    if dram_percentage is not None and flops_percentage is not None:
        if dram_percentage >= threshold and flops_percentage >= threshold:
            return "BOTH"
        if dram_percentage >= threshold:
            return "DRAM"
        if flops_percentage >= threshold:
            return "FLOP"
        return "SLOW"
    if declared and dram_percentage is not None and dram_percentage >= threshold:
        return "DRAM"
    if declared and flops_percentage is not None and flops_percentage >= threshold:
        return "FLOP"
    return None


def add_derived_columns(rows):
    total_duration = summed_op_time(rows) + gap_time(rows)
    for op_data in rows:
        device_time = (
            op_data["Device Time"].raw_value
            if op_data["Device Time"].raw_value is not None
            else 0
        )
        op_to_op_gap = visible_gap(op_data)
        if total_duration != 0:
            op_data["Total %"] = Cell(
                ((device_time + op_to_op_gap) / total_duration) * 100,
                unit="%",
                decimals=1,
            )
        else:
            op_data["Total %"] = Cell(None, unit="%", decimals=1)
        if (
            op_data["Device Time"].raw_value is None
            and op_data["Op-to-Op Gap"].raw_value is None
        ):
            op_data["Total %"].raw_value = None

        # Only the full roofline model yields both figures; analyze_op records which model ran.
        if op_data["Bound Analysis"].raw_value == BOUND_ANALYSIS_FULL:
            bound = roofline_bound(
                op_data["DRAM %"].raw_value,
                op_data["FLOPs %"].raw_value,
                declared=bool(op_data.get(DECLARED_KEY, Cell(False)).raw_value),
            )
            if bound is not None:
                op_data["Bound"] = Cell(bound)
        elif is_host_op(op_data):
            op_data["Bound"] = Cell("HOST")
            op_data["Device Time"] = Cell(None)
        if "Bound By" in op_data and not is_signpost_op(op_data):
            op_data["Bound By"] = Cell(verdict(op_data))


def calculate_overall_dram_roofline(rows, busy_us=None):
    timed_rows = [
        op_data
        for op_data in rows
        if op_data["Device Time"].raw_value is not None
        and pd.notna(op_data["Device Time"].raw_value)
        and not is_signpost_op(op_data)
    ]
    total_busy_time_us = busy_time(timed_rows) if busy_us is None else busy_us
    if total_busy_time_us == 0:
        return None, None

    total_dram_bytes = sum(
        op_data.get("DRAM Bytes", Cell(None)).raw_value
        for op_data in rows
        if op_data.get("DRAM Bytes", Cell(None)).raw_value is not None
        and pd.notna(op_data.get("DRAM Bytes", Cell(None)).raw_value)
    )
    dram_percentage_rows = [
        op_data
        for op_data in timed_rows
        if op_data["DRAM %"].raw_value is not None
        and pd.notna(op_data["DRAM %"].raw_value)
    ]
    weighted_dram_percentage = sum(
        op_data["DRAM %"].raw_value * op_data["Device Time"].raw_value
        for op_data in dram_percentage_rows
    )

    if total_dram_bytes == 0:
        return None, None

    # Achieved bandwidth is bytes over wall-clock time, so overlapped ops count
    # once. Weighting each op's DRAM % by its duration sums its bytes over peak
    # bandwidth, so dividing by the same busy time keeps the percentage the
    # GB/s cell's share of peak. Overlapped ops share one memory system, so
    # this can exceed 100% where their concurrent demand does.
    overall_dram_speed = (total_dram_bytes / (total_busy_time_us * 1e-6)) / 1e9
    # Without a peak bandwidth (an architecture with no spec) no op has a
    # DRAM %, so the percentage is unknown rather than 0%; GB/s still stands.
    overall_dram_percentage = (
        weighted_dram_percentage / total_busy_time_us if dram_percentage_rows else None
    )
    return overall_dram_speed, overall_dram_percentage


def has_missing_sparse_active_batches(rows):
    return any(
        op_data.get("Sparse Active Batches Missing", Cell(False)).raw_value
        for op_data in rows
    )


def print_sparse_matmul_active_experts_warning(rows):
    if has_missing_sparse_active_batches(rows):
        print(
            colored(
                "Warning: SparseMatmulDeviceOperation rows without numeric nnz were found. "
                "Their DRAM/FLOP utilization is omitted; pass --active-experts K to model K active experts per input batch group.",
                "yellow",
            )
        )


def print_invalid_duration_warning(rows):
    invalid_rows = [
        op_data
        for op_data in rows
        if op_data.get("Invalid Device Duration", Cell(False)).raw_value
        and not is_signpost_op(op_data)
    ]
    if not invalid_rows:
        return

    print(
        colored(
            f"Warning: {len(invalid_rows)} rows had invalid device durations. "
            "Their device time, utilization, and timing-total contributions were omitted.",
            "yellow",
        )
    )


def get_op_color(op_code):
    for op, color in op_colors.items():
        if op in op_code:
            return color

    return default_cell_color


def print_row(row, col_widths, headers):
    def format_cell(header, cell):
        # Avoid thousand separators for ID column
        text = colored(str(cell.raw_value), cell.color) if header == "ID" else str(cell)

        # Add signpost emoji for OP Code if it contains "(signpost)"
        # --> 🪧 I'm a signpost
        if header == "OP Code" and "(signpost)" in text:
            text = text.replace("(signpost)", "").strip()
            text = "🪧 " + text

        return pad_string(
            text,
            col_widths[headers.index(header)],
            align="left" if header == "OP Code" else "right",
        )

    print("  ".join(format_cell(header, row[header]) for header in headers))


def color_row(op_data, percentage, min_percentage):
    if (
        percentage is not None
        and percentage < min_percentage
        and not is_host_op(op_data)
    ):
        for v in op_data.values():
            v.color = muted_cell_color
    else:
        op_data["OP Code"].color = get_op_color(op_data["OP Code"].raw_value)

        num_cores = op_data["Cores"].raw_value
        if num_cores is not None:
            # Green means "used the whole grid it was given". That grid is the
            # subdevice's budget on a partitioned run and the architecture grid
            # otherwise; Available Cores already carries whichever applies.
            #
            # Red means "used a small slice of the grid it was given", and needs
            # both halves of that: absolute smallness, because dispatch overhead
            # dominates below ~10 cores whatever the grid size, and a relative
            # check, so that an op given a 12-core dispatch subdevice and using 6
            # of them is not reported as underutilizing the device. Requiring both
            # only ever removes red from an op, never adds it.
            is_dram_sharded = op_data.get("DRAM Sharded", Cell(False)).raw_value
            available_cores = op_data.get("Available Cores", Cell(None)).raw_value
            uses_little_of_budget = (
                available_cores is None or num_cores < available_cores / 2
            )
            if is_dram_sharded:
                op_data["Cores"].color = "green"
            elif num_cores < 10 and uses_little_of_budget:
                op_data["Cores"].color = "red"
            elif available_cores is not None and num_cores == available_cores:
                op_data["Cores"].color = "green"
        else:
            op_data["Cores"].color = muted_cell_color

        if op_data["Bound"].raw_value == "DRAM":
            op_data["Bound"].color = "green"
            op_data["DRAM"].color = "green"
            op_data["DRAM %"].color = "green"
        elif op_data["Bound"].raw_value == "FLOP":
            op_data["Bound"].color = "green"
            op_data["FLOPs"].color = "green"
            op_data["FLOPs %"].color = "green"
        elif op_data["Bound"].raw_value == "SLOW":
            op_data["Bound"].color = "yellow"
            dram_percentage = op_data["DRAM %"].raw_value
            flops_percentage = op_data["FLOPs %"].raw_value
            if dram_percentage is not None and flops_percentage is not None:
                if dram_percentage > flops_percentage:
                    op_data["DRAM"].color = "yellow"
                    op_data["DRAM %"].color = "yellow"
                else:
                    op_data["FLOPs"].color = "yellow"
                    op_data["FLOPs %"].color = "yellow"
        elif op_data["Bound"].raw_value == "HOST":
            op_data["Bound"].color = "red"

        if (
            op_data["Op-to-Op Gap"].raw_value is not None
            and op_data["Op-to-Op Gap"].raw_value > 6.5
        ):
            op_data["Op-to-Op Gap"].color = "red"

        if (
            "Matmul" in op_data["OP Code"].raw_value
            or "OptimizedConvNew" in op_data["OP Code"].raw_value
        ) and op_data["Math Fidelity"].raw_value:
            math_fidelity = op_data["Math Fidelity"].raw_value.split()[0]
            input_0_datatype = op_data["Input 0 Datatype"].raw_value
            input_1_datatype = op_data["Input 1 Datatype"].raw_value
            output_datatype = op_data["Output Datatype"].raw_value

            fidelity_evaluation, _ = evaluate_fidelity(
                input_0_datatype, input_1_datatype, output_datatype, math_fidelity
            )

            if fidelity_evaluation == "sufficient":
                op_data["Math Fidelity"].color = "green"
            elif fidelity_evaluation == "too_high":
                op_data["Math Fidelity"].color = "red"
            elif fidelity_evaluation == "too_low":
                op_data["Math Fidelity"].color = "cyan"
            else:
                op_data["Math Fidelity"].color = default_cell_color

    return op_data


def print_performance_table(
    rows, headers, col_widths, device_ops, host_ops, signpost_count, timeline=None
):
    print("\n🚀 Performance Report 🚀\n========================\n")

    print(
        "  ".join(
            pad_string(header, col_widths[i], align="left")
            for i, header in enumerate(headers)
        )
    )
    print("-" * sum(col_widths) + "-" * (len(headers) - 1) * 2)

    for idx, op_data in enumerate(rows):
        print_row(op_data, col_widths, headers)

    print("-" * (sum(col_widths) + (len(headers) - 1) * 2))

    if timeline is None:
        timeline = measure_timeline(
            rows, has_overlap=False, busy_label="wall-clock busy time"
        )
    total_visible_gap = gap_time(rows)
    overall_dram_speed, overall_dram_percentage = calculate_overall_dram_roofline(
        rows, timeline.busy
    )
    total_row = {
        "ID": Cell(""),
        "Total %": Cell(100.0, unit="%", decimals=1),
        "Bound": Cell(""),
        "OP Code": Cell(
            f"{device_ops} device ops, {host_ops} host ops, {signpost_count} signposts"
        ),
        "Device Time": Cell(timeline.summed, unit="μs", decimals=0),
        "Op-to-Op Gap": Cell(total_visible_gap, unit="μs", decimals=0),
        "DRAM": Cell(overall_dram_speed, unit="GB/s", decimals=0),
        "DRAM %": Cell(overall_dram_percentage, unit="%", decimals=1),
    }
    if timeline.has_overlap:
        # Overlapped op time counts once in busy time, so the total row gives
        # that. The op shares still add up to 100% - of summed op time, which is
        # not elapsed time here - so the total is marked and footnoted.
        total_row["Total %"] = Cell("100%*")
        total_row["Device Time"] = Cell(timeline.busy, unit="μs", decimals=0)
        total_row["Overlap"] = Cell(timeline.overlap or None, unit="μs", decimals=0)
    for header in headers:
        if header not in total_row:
            total_row[header] = Cell("")
    print_row(
        {
            k: Cell(v.raw_value, v.unit, v.decimals, color=muted_cell_color)
            for k, v in total_row.items()
        },
        col_widths,
        headers,
    )

    if timeline.has_overlap:
        print(
            colored(
                f"* Total % adds up to 100% of summed op time ({timeline.summed:,.0f} μs), not elapsed time; "
                f"{timeline.overlap_phrase}. The Device Time total is "
                f"{timeline.busy_label}: {timeline.busy:,.0f} μs.",
                muted_cell_color,
            )
        )


def print_advice_section(rows, headers, col_widths, timeline=None):
    print("\n💡 Advice 💡\n============\n")

    print_fallback_advice(rows, headers, col_widths)
    print_op_to_op_gap_advice(rows, headers, col_widths, timeline)
    print_matmul_advice(rows, headers, col_widths)


def print_fallback_advice(rows, headers, col_widths):
    host_ops = [op_data for op_data in rows if is_host_op(op_data)]
    if host_ops:
        print("Fallback\n--------")
        for op_data in host_ops:
            print_row(op_data, col_widths, headers)
        print("\nThese ops should be moved to run on device.\n")


def print_op_to_op_gap_advice(rows, headers, col_widths, timeline=None):
    high_gap_ops = [
        (idx + 1, op_data)
        for idx, op_data in enumerate(rows)
        if advice_gap(op_data, timeline) > 6.5
    ]

    if high_gap_ops:
        print("High Op-to-Op Gap\n----------------")
        for idx, op_data in high_gap_ops:
            print_row(op_data, col_widths, headers)
        max_gap_overhead = sum(
            advice_gap(op_data, timeline) - 6 for _, op_data in high_gap_ops
        )

        # A share of elapsed time: overlapped op time counts once, and with
        # overlap measured only the gaps no op covered count at all.
        if timeline is not None and timeline.idle is not None:
            total_duration = timeline.busy + timeline.idle
        else:
            total_duration = busy_time(rows) + gap_time(rows)

        percentage_saved = (max_gap_overhead / total_duration) * 100
        print(
            f"\nThese ops have a >6 μs gap since the previous operation. Running with tracing could save {max_gap_overhead:.0f} μs ({percentage_saved:.1f}% of overall time)"
        )
        print(
            "Alternatively ensure device is not waiting for the host. Experts can try moving runtime args in the kernels to compile-time args.\n"
        )


def is_matmul_op(op_data):
    return "Matmul" in op_data["OP Code"].raw_value


def is_sparse_matmul_op(op_data):
    return (
        op_data.get("Sparse Matmul", Cell(False)).raw_value
        or "SparseMatmul" in op_data["OP Code"].raw_value
    )


def print_matmul_advice(rows, headers, col_widths):
    matmul_ops = [op_data for op_data in rows if is_matmul_op(op_data)]

    if matmul_ops:
        print("Matmul Optimization\n-------------------")
        for op_data in matmul_ops:
            print_row(op_data, col_widths, headers)
            advice = generate_matmul_advice(op_data)
            color = (
                muted_cell_color
                if op_data["OP Code"].color == muted_cell_color
                else default_cell_color
            )

            if advice:
                for item in advice:
                    print(colored(f"- {item}", color))
            elif op_data["Bound Analysis"].raw_value == BOUND_ANALYSIS_NONE:
                # No roofline (e.g. an architecture with no spec), so no advice
                # is a lack of analysis, not a clean bill of health.
                print(colored("- No verdict: this op has no roofline (Bound Analysis: none)", color))
            else:
                print(colored("✅ Optimized", color))
            print()  # Add a blank line between matmuls


def generate_matmul_advice(op_data):
    advice = []

    if op_data.get("Sparse Active Batches Missing", Cell(False)).raw_value:
        return [
            "Sparse matmul utilization is omitted because the CSV row has nnz=std::nullopt; pass --active-experts K to model K active experts per input batch group"
        ]

    math_fidelity = (
        op_data["Math Fidelity"].raw_value.split()[0]
        if op_data["Math Fidelity"].raw_value
        else None
    )
    output_datatype = op_data["Output Datatype"].raw_value
    input_0_datatype = op_data["Input 0 Datatype"].raw_value
    input_1_datatype = op_data["Input 1 Datatype"].raw_value
    cores = op_data["Cores"].raw_value
    fidelity_evaluation, fidelity_advice = evaluate_fidelity(
        input_0_datatype, input_1_datatype, output_datatype, math_fidelity
    )

    if op_data["Bound"].raw_value in ["DRAM", "BOTH"]:
        if not op_data["DRAM Sharded"].raw_value and not is_sparse_matmul_op(op_data):
            advice.append(
                "Try a DRAM-sharded program config (MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig) to improve throughput further"
            )
        if fidelity_evaluation == "too_low" and op_data["FLOPs %"].raw_value < 40:
            advice.append(fidelity_advice)
        if fidelity_evaluation == "too_high":
            advice.append(fidelity_advice)
    elif op_data["Bound"].raw_value in ["FLOP", "BOTH"]:
        # Measured against the grid this op was actually given, which is its
        # subdevice budget on a partitioned run. DRAM-sharded matmuls run on a
        # fixed set of DRAM-interface workers, so there is no grid to grow.
        available_cores = op_data.get("Available Cores", Cell(None)).raw_value
        if (
            not op_data["DRAM Sharded"].raw_value
            and cores is not None
            and available_cores is not None
            and cores < available_cores
        ):
            advice.append(
                f"Increase grid size (currently using {cores} of {available_cores})"
            )
        if fidelity_evaluation == "too_high":
            advice.append(fidelity_advice)
    elif op_data["Bound"].raw_value == "SLOW":
        input_0_memory = op_data["Input 0 Memory"].raw_value
        if input_0_memory and "L1" not in input_0_memory:
            advice.append(
                f"If possible place input 0 in L1 (currently in {input_0_memory})"
            )

        inner_dim_block = op_data["Inner Dim Block Size"].raw_value
        out_h = op_data["Output Subblock H"].raw_value
        out_w = op_data["Output Subblock W"].raw_value
        is_dram_sharded = op_data["DRAM Sharded"].raw_value

        if (
            not is_dram_sharded
            and inner_dim_block is None
            and out_h is None
            and out_w is None
        ):
            advice.append(
                "No program_config specified, try using one to override in0_block_w and out_subblock_h/w"
            )
        else:
            all_good = True
            if inner_dim_block is not None:
                if inner_dim_block < 2:
                    advice.append(
                        f"in0_block_w={inner_dim_block} is small, try in0_block_w=2 or above"
                    )
                    all_good = False
            else:
                advice.append("No inner dim block size found")
                all_good = False

            # DRAM-sharded program configs expose per_core_M/per_core_N rather
            # than tunable out_subblock_h/out_subblock_w fields.
            if not is_dram_sharded:
                if out_h is not None and out_w is not None:
                    out_area = out_h * out_w
                    if out_area < 2:
                        advice.append(
                            f"Output subblock {out_h}x{out_w} is small, try out_subblock_h * out_subblock_w >= 2 if possible"
                        )
                        all_good = False
                else:
                    advice.append("No output subblock size found")
                    all_good = False

            if all_good:
                if is_dram_sharded:
                    advice.append(f"in0_block_w={inner_dim_block} looks good 🤷")
                else:
                    advice.append(
                        f"in0_block_w={inner_dim_block} and output subblock {out_h}x{out_w} look good 🤷"
                    )
            if fidelity_advice:
                advice.append(fidelity_advice)

    return advice


def has_utilization_data(flops_percentage):
    """Check if an operation has utilization (FLOPS) data."""
    return pd.notna(flops_percentage) and flops_percentage is not None


def _get_category_color_palettes():
    """Define color palettes for each operation category."""
    return {
        "Compute": [plt.cm.Purples(i) for i in np.arange(1.0, 0.4, -0.05)],
        "TM": [plt.cm.Greens(i) for i in np.arange(1.0, 0.4, -0.05)],
        "DM": [plt.cm.Oranges(i) for i in np.arange(0.8, 0.2, -0.05)],
        "CCL": [plt.cm.Blues(i) for i in np.arange(1.0, 0.4, -0.05)],
        "Host": [plt.cm.Reds(i) for i in np.arange(1.0, 0.4, -0.05)],
        "Other": [plt.cm.Greys(i) for i in np.arange(1.0, 0.4, -0.05)],
    }


def _get_category_border_colors():
    """Define border colors for each operation category."""
    return dict.fromkeys(CATEGORY_ORDER, "black")


def _sort_dataframe_by_category(
    stacked_df: pd.DataFrame, category_column: str = "Op_Category"
) -> pd.DataFrame:
    """Sort DataFrame by category order when using category-based visualization."""
    # Create a categorical column with the desired order
    stacked_df["category_sort"] = pd.Categorical(
        stacked_df[category_column], categories=CATEGORY_ORDER, ordered=True
    )

    # Sort by category first, then by Device_Time_Sum_us descending within each category
    stacked_df = stacked_df.sort_values(
        ["category_sort", "Device_Time_Sum_us"], ascending=[True, False]
    )

    # Drop the helper column
    return stacked_df.drop("category_sort", axis=1)


def _get_color_for_bar(
    i: int,
    row: pd.Series,
    stack_by_category: bool,
    use_category_colors: bool,
    current_category: str,
    category_color_index: int,
    category_color_palettes: dict,
    fallback_colors: list,
) -> tuple:
    """
    Determine the color for a bar based on the coloring scheme.

    Returns:
        tuple: (color, updated_category_color_index)
    """
    if (
        use_category_colors
        and not stack_by_category
        and "Op_Category" in row.index
        and current_category in category_color_palettes
    ):
        # Use category-specific colors
        palette = category_color_palettes[current_category]
        if category_color_index < len(palette):
            color = palette[category_color_index]
        else:
            color = fallback_colors[
                (category_color_index - len(palette)) % len(fallback_colors)
            ]
        return color, category_color_index + 1
    else:
        # Use original tab20 color scheme
        color = fallback_colors[i % len(fallback_colors)]
        return color, category_color_index


def generate_stacked_report(
    rows,
    visible_headers,
    stack_by_input0_layout: bool = False,
    stack_by_category: bool = False,
    no_merge_devices: bool = False,
    no_host_ops: bool = False,
) -> pd.DataFrame:
    # Ensure we filter out signpost rows before processing because they aren't useful in the stacked report
    filtered_rows = filter_signposts(rows)

    # Filter out host ops if requested
    if no_host_ops:
        filtered_rows = filter_host_ops(filtered_rows)
    else:
        # Ensure host ops have Device Time = 0 so they appear in the stacked report
        for row in filtered_rows:
            if is_host_op(row):
                # TODO: Refactor to avoid mutating the original row data
                row["Device Time"] = Cell(0, unit="μs", decimals=0)

    # Return an empty DataFrame if there are no rows to process
    if len(filtered_rows) == 0:
        return pd.DataFrame()

    if stack_by_input0_layout:
        visible_headers.append("Input 0 Memory")

    data = {
        header: [row[header].raw_value for row in filtered_rows]
        for header in visible_headers
    }

    # Reuse the per-op category so the stacked report and the --csv column cannot disagree.
    data["Op Category"] = [row["Op Category"].raw_value for row in filtered_rows]

    df = pd.DataFrame(data)

    if stack_by_category:
        # Use the already computed Op Category column
        df["OP Code Joined"] = df["Op Category"]
    elif stack_by_input0_layout:
        # Extract operation name
        op_name = df["OP Code"].str.split().str[0]
        df["OP Code Joined"] = op_name.copy()

        # Add layout info only for rows with valid Input 0 Memory
        has_in0_memory = df["Input 0 Memory"].notna()
        if has_in0_memory.any():
            layout_info = (
                " (in0:"
                + df.loc[has_in0_memory, "Input 0 Memory"]
                .str.split("_")
                .str[-2]
                .str.lower()
                + "_"
                + df.loc[has_in0_memory, "Input 0 Memory"]
                .str.split("_")
                .str[-1]
                .str.lower()
                + ")"
            )
            df.loc[has_in0_memory, "OP Code Joined"] = (
                op_name[has_in0_memory] + layout_info
            )
    else:
        df["OP Code Joined"] = df["OP Code"].str.split().str[0]

    grouping = ["OP Code Joined", "Device"] if no_merge_devices else ["OP Code Joined"]

    # Group by the joined OP Code and aggregate the data
    if stack_by_category:
        # For category stacking, don't include FLOPs stats as they're not meaningful across different op types
        stacked_df = (
            df.groupby(grouping)
            .agg(
                Device_Time_Sum_us=("Device Time", "sum"),
                Ops_Count=("Device Time", "size"),
            )
            .reset_index()
        )
    else:
        # For regular stacking, include FLOPs statistics and Op Category
        stacked_df = (
            df.groupby(grouping)
            .agg(
                Device_Time_Sum_us=("Device Time", "sum"),
                Ops_Count=("Device Time", "size"),
                Op_Category=(
                    "Op Category",
                    "first",
                ),  # Take the first category (they should all be the same for the same op)
                Flops_min=("FLOPs %", "min"),
                Flops_max=("FLOPs %", "max"),
                Flops_mean=("FLOPs %", "mean"),
                Flops_std=("FLOPs %", "std"),
            )
            .reset_index()
        )

        # Calculate weighted mean FLOPS for operations that have utilization data
        def calculate_weighted_mean_flops(group):
            # Filter out rows with NaN FLOPS values
            valid_rows = group.dropna(subset=["FLOPs %"])
            if valid_rows.empty:
                return None

            # Check if any rows in this group have utilization data
            if not any(
                has_utilization_data(flops_val) for flops_val in valid_rows["FLOPs %"]
            ):
                return None

            # Calculate weighted mean: sum(flops_percentage * device_time) / total_device_time
            numerator = (valid_rows["FLOPs %"] * valid_rows["Device Time"]).sum()
            denominator = valid_rows["Device Time"].sum()

            if denominator == 0:
                return None

            return numerator / denominator

        # Add the weighted mean column
        weighted_means = df.groupby("OP Code Joined").apply(
            calculate_weighted_mean_flops, include_groups=False
        )
        if isinstance(weighted_means, pd.DataFrame):
            weighted_means = pd.Series(dtype="float64")

        if not weighted_means.empty:
            stacked_df["Flops_weighted_mean"] = stacked_df["OP Code Joined"].map(
                weighted_means
            )
        else:
            stacked_df["Flops_weighted_mean"] = pd.NA

    # Ensure Device column stays as integer if it exists
    if "Device" in stacked_df.columns:
        stacked_df["Device"] = stacked_df["Device"].astype(int)

    if no_merge_devices:
        device_totals = stacked_df.groupby("Device")["Device_Time_Sum_us"].transform(
            "sum"
        )
        stacked_df["%"] = (
            stacked_df["Device_Time_Sum_us"] / device_totals * 100
        ).fillna(0)
    else:
        total_device_time = stacked_df["Device_Time_Sum_us"].sum()
        stacked_df["%"] = (
            (stacked_df["Device_Time_Sum_us"] / total_device_time * 100).fillna(0)
            if total_device_time != 0
            else 0
        )

    cols = stacked_df.columns.tolist()
    cols.insert(0, cols.pop(cols.index("%")))
    stacked_df = stacked_df[cols]
    # Sort by device time, descending, within each device when devices are kept
    # apart. Sorting here, on numbers, gives the printed report and the CSV the
    # same row order; within one device this is also descending Total %.
    if "Device" in stacked_df.columns:
        stacked_df = stacked_df.sort_values(
            by=["Device", "Device_Time_Sum_us"], ascending=[True, False]
        )
    else:
        stacked_df = stacked_df.sort_values(by="Device_Time_Sum_us", ascending=False)

    return stacked_df


def format_stacked_report_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    flops_columns = [
        "Flops_min",
        "Flops_max",
        "Flops_mean",
        "Flops_std",
        "Flops_weighted_mean",
    ]
    for col in flops_columns:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: "" if pd.isna(x) else f"{x:,.2f} %")
    if "%" in df.columns:
        df["%"] = df["%"].apply(lambda x: f"{x:,.2f} %")
    if "Device_Time_Sum_us" in df.columns:
        df["Device_Time_Sum_us"] = df["Device_Time_Sum_us"].apply(
            lambda x: f"{x:,.2f} μs"
        )
    return df.rename(columns=stacked_report_column_labels)


def print_stacked_report(stacked_df: pd.DataFrame):
    print("\n📊 Stacked report 📊\n====================\n")

    display_df = format_stacked_report_df(stacked_df)

    # Convert to list of dictionaries for consistent formatting
    headers = display_df.columns.tolist()
    rows = display_df.to_dict("records")

    # Calculate column widths
    col_widths = []
    for i, header in enumerate(headers):
        max_width = len(header)
        for row in rows:
            cell_value = str(row[header])
            max_width = max(max_width, visible_length(cell_value))
        col_widths.append(max_width)

    # Print header
    print(
        "  ".join(
            pad_string(
                header, col_widths[i], align="left" if header == "Op Code" else "right"
            )
            for i, header in enumerate(headers)
        )
    )
    print("-" * sum(col_widths) + "-" * (len(headers) - 1) * 2)

    # Print rows
    for row in rows:
        formatted_cells = []
        for i, header in enumerate(headers):
            cell_value = str(row[header])
            # Apply coloring to Op Code column
            if header == "Op Code":
                op_color = get_op_color(cell_value)
                cell_value = colored(cell_value, op_color)
            align = "left" if header == "Op Code" else "right"
            formatted_cells.append(pad_string(cell_value, col_widths[i], align=align))
        print("  ".join(formatted_cells))

    print("-" * sum(col_widths) + "-" * (len(headers) - 1) * 2)


def dump_stacked_report(stacked_df: pd.DataFrame, output_file: str):
    csv_df = stacked_df.rename(columns=stacked_report_csv_column_labels).copy()
    # OP Code Joined is derived from profiler text and is written directly by
    # pandas, so it bypasses the primary report's CSV writer. Neutralize formula
    # prefixes in every text column before a spreadsheet can evaluate them.
    for column in csv_df.select_dtypes(include=["object", "string"]).columns:
        csv_df[column] = csv_df[column].map(escape_csv_formula)
    csv_df.to_csv(output_file, index=False, float_format="%.2f")


def plot_stacked_report(
    stacked_df: pd.DataFrame,
    output_file: str,
    stack_by_category: bool = False,
    use_category_colors: bool = True,
    threshold: float = 0.02,
    no_merge_devices: bool = False,
    caption: Optional[str] = None,
):
    if not HAS_MATPLOTLIB:
        print(f"Skipping plot generation for {output_file} (matplotlib not available)")
        return

    # For stack_by_category, we need special handling since each bar represents a category
    # Sort data appropriately based on stacking mode
    if stack_by_category:
        # When stacking by category, sort by predefined category order
        if use_category_colors:
            # Each bar is a category, so the joined op code is the category name.
            stacked_df = _sort_dataframe_by_category(
                stacked_df, category_column="OP Code Joined"
            )
    else:
        # For non-category stacking, use category-based sorting if enabled
        if use_category_colors and "Op_Category" in stacked_df.columns:
            stacked_df = _sort_dataframe_by_category(stacked_df)

    # Get color schemes
    category_color_palettes = _get_category_color_palettes()
    category_border_colors = _get_category_border_colors()
    fallback_colors = plt.cm.tab20.colors + plt.cm.tab20b.colors + plt.cm.tab20c.colors
    bar_width = 0.5

    if no_merge_devices:
        devices = sorted(stacked_df["Device"].unique())
        fig, ax = plt.subplots(figsize=(max(6, len(devices) * 2), 8), dpi=300)
        data_groups = [
            (i, stacked_df[stacked_df["Device"] == dev])
            for i, dev in enumerate(devices)
        ]
        total_sum = None  # Per-device totals used for threshold
        title = "Stacked Device Time per Device (100% per device)"
    else:
        plt.figure(figsize=(6, 8), dpi=300)
        ax = plt.gca()
        data_groups = [(1, stacked_df)]
        total_sum = stacked_df["Device_Time_Sum_us"].sum()
        title = f"Stacked Device Time (Total: {total_sum:.1f} μs)"
        xlim = (1 - bar_width / 2 - 0.05, 1 + bar_width / 2 + 0.05)

    for x_pos, group_data in data_groups:
        threshold_total = (
            total_sum if total_sum else group_data["Device_Time_Sum_us"].sum()
        )
        bottom = 0

        # Track category boundaries for borders and color indexing
        category_borders = []
        current_category = None
        category_start = 0
        category_color_index = 0
        previous_category_label = None  # Track previous category for label display

        for i, (_, row) in enumerate(group_data.iterrows()):
            if stack_by_category and use_category_colors:
                # When stacking by category, use single color per category
                category_name = row["OP Code Joined"]  # This IS the category name
                if category_name in category_color_palettes:
                    color = category_color_palettes[category_name][
                        0
                    ]  # Use first color from palette
                else:
                    color = fallback_colors[i % len(fallback_colors)]
            else:
                # Check if we're starting a new category (only for non-category stacking with category colors)
                if (
                    use_category_colors
                    and not stack_by_category
                    and "Op_Category" in row
                ):
                    if row["Op_Category"] != current_category:
                        # Save the previous category boundary
                        if current_category is not None:
                            category_borders.append(
                                (current_category, category_start, bottom)
                            )
                        current_category = row["Op_Category"]
                        category_start = bottom
                        category_color_index = 0  # Reset color index for new category

                # Get color for this bar
                color, category_color_index = _get_color_for_bar(
                    i,
                    row,
                    stack_by_category,
                    use_category_colors,
                    current_category,
                    category_color_index,
                    category_color_palettes,
                    fallback_colors,
                )

            bar = ax.bar(
                x_pos, row["Device_Time_Sum_us"], bar_width, bottom=bottom, color=color
            )

            if row["Device_Time_Sum_us"] >= threshold_total * threshold:
                if no_merge_devices:
                    text = f"{row['%']:.1f} %\n{row['OP Code Joined']}\n{row['Device_Time_Sum_us']:.0f} μs"
                else:
                    text = f"({row['%']:.1f} %) {row['OP Code Joined']} total={row['Device_Time_Sum_us']:.1f} μs; {row['Ops_Count']} ops"
                    if "Flops_mean" in row.index and not pd.isna(row["Flops_mean"]):
                        # Use weighted mean if available, otherwise fall back to regular mean
                        if "Flops_weighted_mean" in row.index and not pd.isna(
                            row["Flops_weighted_mean"]
                        ):
                            text += f"\n Util [{row['Flops_min']:.1f} - {row['Flops_max']:.1f}] weighted_mean={row['Flops_weighted_mean']:.1f}% (mean={row['Flops_mean']:.1f} ± {row['Flops_std']:.1f}%)"
                        else:
                            text += f"\n Util [{row['Flops_min']:.1f} - {row['Flops_max']:.1f}] {row['Flops_mean']:.1f} ± {row['Flops_std']:.1f} %"

                ax.text(
                    bar[0].get_x() + bar[0].get_width() / 2,
                    bottom + row["Device_Time_Sum_us"] / 2,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6,
                    color=default_cell_color,
                )

            # Add category labels (vertical, outside the bar) unless using classic colors
            # Only show label for the first operation in each category
            if use_category_colors:
                # Always show category name, regardless of grouping mode
                if stack_by_category:
                    category_label = row[
                        "OP Code Joined"
                    ]  # When grouping by category, this IS the category
                    # For category grouping, we can get percentage directly from the row
                    category_percentage = row["%"]
                elif "Op_Category" in row:
                    category_label = row[
                        "Op_Category"
                    ]  # When grouping by op/memory, get the category
                    # For op/memory grouping, calculate category percentage by summing all ops in that category
                    category_total_time = group_data[
                        group_data["Op_Category"] == category_label
                    ]["Device_Time_Sum_us"].sum()
                    category_percentage = (category_total_time / threshold_total) * 100
                else:
                    category_label = "Other"  # Fallback
                    category_percentage = 0

                # Only add label if this is a new category (first occurrence)
                if category_label != previous_category_label:
                    label_text = f"{category_label}({category_percentage:.1f}%)"
                    ax.text(
                        bar[0].get_x() - 0.02,  # Position to the left of the bar
                        bottom
                        + threshold_total
                        * category_percentage
                        / 200,  # Centered vertically on the bar
                        label_text,  # Category name with percentage
                        ha="left",
                        va="center",
                        fontsize=6,
                        fontweight="bold",
                        color="black",
                        rotation=90,  # Vertical text
                    )
                    previous_category_label = category_label

            bottom += row["Device_Time_Sum_us"]

        # Add the final category boundary (only for non-category stacking)
        if (
            use_category_colors
            and not stack_by_category
            and "Op_Category" in group_data.columns
            and current_category is not None
        ):
            category_borders.append((current_category, category_start, bottom))

        # Draw transparent borders around each category (only for non-category stacking)
        if use_category_colors and not stack_by_category and category_borders:
            for category, start, end in category_borders:
                border_color = category_border_colors.get(category, "gray")
                ax.bar(
                    x_pos,
                    end - start,
                    bar_width,
                    bottom=start,
                    fill=False,
                    edgecolor=border_color,
                    linewidth=2,
                    alpha=0.8,
                )

    if no_merge_devices:
        ax.set_xticks(range(len(devices)))
        ax.set_xticklabels([f"Dev {d}" for d in devices])
    else:
        ax.set_xlim(*xlim)

    ax.set_ylabel("Device Time [μs]")
    # A caption, when given, qualifies the totals the bars add up to. It is
    # wrapped to stay inside the figure, which tight_layout makes room for.
    ax.set_title(f"{title}\n" + textwrap.fill(caption, width=55) if caption else title)
    plt.tight_layout()
    plt.savefig(output_file)


def json_value(cell):
    """A cell's value as JSON: numpy types as Python ones, NaN and infinity as null."""
    value = cell.raw_value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if value is None or isinstance(value, (int, str)):
        return value
    return None if pd.isna(value) else str(value)


def write_json_report(path, rows, headers, measured_inputs):
    """
    Per-op records under the CSV's column names, with a schema tag a consumer
    can check. Written one op per line rather than built whole, to keep the
    memory of a large report down.
    """
    labels = [
        (header, report_csv_column_labels.get(header, header)) for header in headers
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'{{"schema": {json.dumps(REPORT_JSON_SCHEMA)},\n')
        f.write(f' "inputs": {json.dumps(measured_inputs, allow_nan=False)},\n')
        f.write(' "ops": [')
        for index, op_data in enumerate(rows):
            record = {
                label: json_value(op_data[header]) if header in op_data else None
                for header, label in labels
            }
            f.write(",\n  " if index else "\n  ")
            f.write(json.dumps(record, allow_nan=False, ensure_ascii=False))
        f.write("\n ]}\n")
    print(colored(f"Writing JSON output to {path}", "cyan"))


def merge_perf_traces(csv_files: List[str]) -> pd.DataFrame:
    merged_frames = []
    num_devices_per_system = None

    for file_index, csv_path in enumerate(csv_files):
        df = pd.read_csv(csv_path, low_memory=False)

        if "DEVICE ID" not in df.columns:
            print(
                colored(f"CSV '{csv_path}' is missing the 'DEVICE ID' column.", "red")
            )
            sys.exit(1)

        df["DEVICE ID"] = pd.to_numeric(df["DEVICE ID"], errors="coerce")
        # Only whole, non-negative, finite ids can name a device. to_numeric has
        # already coerced the column, so the policy is a mask rather than a
        # per-row loop: this runs over every row of every input file. Both NaN
        # and infinity give NaN from the modulo, so neither passes the test.
        device_ids = df["DEVICE ID"]
        usable_id_mask = (device_ids % 1 == 0) & (device_ids >= 0)
        usable_ids = device_ids[usable_id_mask]
        max_device_id = int(usable_ids.max()) if not usable_ids.empty else None
        current_num_devices = max_device_id + 1 if max_device_id is not None else 0

        if max_device_id is None:
            # A file naming no device cannot disagree about how many there are,
            # and must not define the count either: taking 0 from here would
            # zero the offset applied to every later file, silently merging
            # their devices together.
            print(
                colored(
                    f"CSV '{csv_path}' reports no usable 'DEVICE ID' values.", "yellow"
                )
            )
        elif num_devices_per_system is None:
            num_devices_per_system = current_num_devices
        elif current_num_devices != num_devices_per_system:
            print(
                colored(
                    f"CSV '{csv_path}' reports {current_num_devices} device(s) "
                    f"(max DEVICE ID {max_device_id}), expected {num_devices_per_system}",
                    "red",
                )
            )
            sys.exit(1)

        device_offset = file_index * (num_devices_per_system or 0)
        if device_offset:
            # Leave invalid IDs untouched for the per-row reader to reject.
            # Offsetting a negative ID could otherwise turn it into a real one.
            df.loc[usable_id_mask, "DEVICE ID"] = (
                df.loc[usable_id_mask, "DEVICE ID"] + device_offset
            )

        # The measured inputs of each file name its own device ids.
        merged_frames.append(
            df.assign(
                **{
                    measured.SOURCE_FILE_COLUMN: file_index,
                    measured.DEVICE_OFFSET_COLUMN: device_offset,
                }
            )
        )

    return pd.concat(merged_frames, ignore_index=True)


def _merge_sort_duration_ns(block):
    """
    Sort key for picking the slowest row in a block of per-device rows.

    A row with no usable duration sorts below every real one. Note the explicit
    None test: `duration_ns or -1` would push a genuine zero-duration row to the
    bottom alongside the unusable ones.
    """
    duration_ns, _ = get_analysis_duration_ns(block[1])
    return duration_ns if duration_ns is not None else -1


def _restore_report_order(result_df):
    """Restore group order while retaining source row IDs."""
    if "_REPORT_ORDER" in result_df.columns:
        return (
            result_df.sort_values(by="_REPORT_ORDER", kind="stable")
            .drop(columns="_REPORT_ORDER")
            .reset_index(drop=True)
        )
    if "ORIGINAL_ROW" in result_df.columns:
        return result_df.sort_values(by="ORIGINAL_ROW").reset_index(drop=True)
    if "HOST START TS" in result_df.columns:
        return result_df.sort_values(by="HOST START TS").reset_index(drop=True)
    return result_df


MERGED_ROWS_COLUMN = "MERGED ORIGINAL ROWS"

# --csv column: the IDs of the per-device rows a merged row stands for, when that
# is more than its own, so a consumer can link the op to every device's row
# without reproducing the merge's pairing.
DEVICE_ROW_IDS_HEADER = "Device Row IDs"


def merge_device_rows(df):
    # A deque, not a list: the loop below drains each device's block from the
    # front, and list.pop(0) shifts every remaining element on each call, which
    # makes merging quadratic in the ops per device. Only len(), [0] and append
    # are used besides, all of which a deque supports unchanged.
    block_by_device = defaultdict(deque)
    # Preserve non-device ops (host ops, signposts, etc.)
    non_device_rows = []

    for report_order, (_, row) in enumerate(df.iterrows()):
        row_data = row.to_dict()
        row_data["_REPORT_ORDER"] = report_order
        op_name = row["OP CODE"]
        op_type = row["OP TYPE"]

        device_id = get_int(row, "DEVICE ID")
        if op_type == "tt_dnn_device" and device_id is not None:
            block_by_device[device_id].append((op_name, row_data))
        else:
            # A device op with no usable device id cannot take part in per-device
            # merging, so it is reported unmerged rather than aborting the run.
            if op_type == "tt_dnn_device":
                print(
                    colored(
                        f"Warning: {op_name} has no usable DEVICE ID and was not merged across devices.",
                        "yellow",
                    )
                )
            non_device_rows.append(row_data)

    device_ids = sorted(block_by_device.keys())
    merged_blocks = []

    # Nothing to merge across devices. Preserved rows - host ops, signposts, and
    # any device op whose DEVICE ID was unusable - are still returned, since
    # dropping them would lose rows rather than merely leave them unmerged.
    if not device_ids:
        return _restore_report_order(pd.DataFrame(non_device_rows))

    global_index = 0
    while max(len(block_by_device[device_id]) for device_id in device_ids) > 0:
        blocks = []
        op_name = None
        missing_devices = []
        for device_id in device_ids:
            if not len(block_by_device[device_id]):
                print(
                    colored(
                        f"Warning: Device {device_id} is missing operation {op_name} at index {global_index}",
                        "yellow",
                    )
                )
                continue
            if op_name is None:
                op_name = block_by_device[device_id][0][0]
            elif op_name != block_by_device[device_id][0][0]:
                missing_devices.append(device_id)
                continue

            blocks.append(block_by_device[device_id].popleft())

        if missing_devices:
            print(
                colored(
                    f"Warning: {op_name} at index {global_index} not present in CSV for {len(missing_devices)} devices {missing_devices} - do not trust data for this op or directly subsequent ops with the same name",
                    "yellow",
                )
            )

        if not blocks:
            break

        if (
            "AllGather" in op_name
            or "ReduceScatter" in op_name
            or "AllReduce" in op_name
        ):
            # For collective ops, take the average duration over all rows within a block
            device_kernel_durations = [
                duration
                for _, d in blocks
                for duration, _ in [get_analysis_duration_ns(d)]
                if duration is not None
            ]
            # Use the first block's data but update its duration with the average
            base_block = blocks[0][1].copy()
            averaged_duration_ns = (
                sum(device_kernel_durations) / len(device_kernel_durations)
                if device_kernel_durations
                else None
            )
            base_block["DEVICE KERNEL DURATION [ns]"] = averaged_duration_ns
            # The average is over valid durations only, so it is valid exactly when
            # there was one - whatever the first device's own flag said.
            if DURATION_VALID_COLUMN in base_block:
                base_block[DURATION_VALID_COLUMN] = averaged_duration_ns is not None
            # The first block's busy time was measured against its own duration,
            # which averaging has replaced. Keep its measured overlap, capped at the
            # new duration, and take busy as the rest, so that a device whose op ran
            # shorter than the average does not read as having overlapped.
            overlap_ns = finite_float(base_block.get(OVERLAP_COLUMN))
            if overlap_ns is not None and averaged_duration_ns is not None:
                base_block[OVERLAP_COLUMN], base_block[OVERLAP_BUSY_COLUMN] = (
                    split_duration(averaged_duration_ns, overlap_ns)
                )
        else:
            # For non-collective ops, take the row with maximum duration
            max_duration_block = max(blocks, key=_merge_sort_duration_ns)
            base_block = max_duration_block[1].copy()

        # Keep execution order independent of the device supplying the timing.
        base_block["_REPORT_ORDER"] = min(data["_REPORT_ORDER"] for _, data in blocks)
        # Every per-device row this op stands for, in device-ID order, so a filter
        # on the merged rows can find the per-device intervals it kept (see
        # reattribute_overlap), and --csv can name them (DEVICE_ROW_IDS_HEADER).
        base_block[MERGED_ROWS_COLUMN] = tuple(
            block.get("ORIGINAL_ROW") for _, block in blocks
        )
        merged_blocks.append(base_block)

        global_index += 1

    all_rows = merged_blocks + non_device_rows
    return _restore_report_order(pd.DataFrame(all_rows))


def parse_id_range(id_range_str):
    if id_range_str is None:
        return None

    parts = id_range_str.split("-")
    if len(parts) != 2 or not any(parts):
        raise ValueError("Invalid ID range format")

    start = int(parts[0].replace(",", "")) if parts[0] else None
    end = int(parts[1].replace(",", "")) if parts[1] else None

    return (start, end)


def filter_by_id_range(rows, id_range):
    if id_range:
        start, end = id_range
        if start is None:
            print(colored(f"Filtering rows with IDs up to {end}", "cyan"))
            filtered_rows = [row for row in rows if row["ID"].raw_value <= end]
        elif end is None:
            print(colored(f"Filtering rows with IDs from {start} onwards", "cyan"))
            filtered_rows = [row for row in rows if row["ID"].raw_value >= start]
        else:
            print(colored(f"Filtering rows with IDs from {start} to {end}", "cyan"))
            filtered_rows = [row for row in rows if start <= row["ID"].raw_value <= end]

        # Reset the op-to-op gap for the first item in the filtered range
        if filtered_rows:
            filtered_rows[0]["Op-to-Op Gap"] = Cell(None, unit="μs", decimals=0)

        return filtered_rows
    return rows


def kept_pre_merge_rows(rows, pre_merge_df, merged_rows_by_id):
    """Mask over pre_merge_df: the per-device rows behind the ops in rows."""
    kept_original_rows = {
        original_row
        for op_data in rows
        for original_row in merged_rows_by_id.get(
            op_data["ID"].raw_value, (op_data["ID"].raw_value,)
        )
    }
    return pre_merge_df["ORIGINAL_ROW"].isin(kept_original_rows).to_numpy()


def reattribute_overlap(rows, measurement, original_rows):
    """
    Set each op's Overlap, Busy Time and Idle Time from a re-measurement.

    annotate_overlap credits overlap to the later op of each concurrent pair, so
    a filter that drops the earlier op leaves the later one carrying overlap
    with an op no longer in the report. The caller reruns the sweep over the
    per-device rows behind the kept ops; original_rows names the row each
    result belongs to. Each op takes the result of the row it reports, capped
    at its device time as merge_device_rows caps an averaged collective.
    """
    by_row = {
        original_row: (overlap_ns, idle_ns)
        for original_row, overlap_ns, idle_ns in zip(
            original_rows, measurement.overlap, measurement.idle
        )
    }
    for op_data in rows:
        device_time = op_data["Device Time"].raw_value
        overlap_ns, idle_ns = (
            finite_float(value)
            for value in by_row.get(op_data["ID"].raw_value, (None, None))
        )
        op_data[IDLE_TIME_KEY] = idle_cell(idle_ns if device_time is not None else None)
        if device_time is None or overlap_ns is None:
            op_data["Overlap"], op_data[BUSY_TIME_KEY] = overlap_cells(None, None)
            continue
        op_data["Overlap"], op_data[BUSY_TIME_KEY] = overlap_cells(
            *split_duration(device_time * 1000, overlap_ns)
        )


def filter_host_ops(rows):
    return [row for row in rows if not is_host_op(row)]


def filter_signposts(rows):
    return [row for row in rows if not is_signpost_op(row)]


def main():
    args, id_range = parse_args()
    generate_perf_report(
        args.csv_files,
        args.start_signpost,
        args.end_signpost,
        args.ignore_signposts,
        args.print_signposts,
        args.min_percentage,
        id_range,
        args.arch,
        args.csv,
        args.no_advice,
        args.tracing_mode,
        args.raw_op_codes,
        args.no_host_ops,
        args.no_summary,
        args.group_by,
        args.classic_colors,
        args.summary_file,
        args.no_stacked_report,
        args.no_stack_by_in0,
        args.stacked_csv,
        args.no_merge_devices,
        args.active_experts,
        noc_traces=args.noc_traces,
        sync_file=args.sync_file,
        json_output_file=args.json,
        auto_logs=not args.no_auto_logs,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="User-friendly Performance Report Analysis Tool"
    )
    parser.add_argument(
        "csv_files",
        type=str,
        nargs="+",
        help="Paths to one or more performance report CSV files",
    )
    parser.add_argument(
        "--start-signpost",
        type=str,
        help="Specify a signpost to delimit the starting range of the data. The first instance of the matching signpost will be used as the start of the data range.",
        default=None,
    )
    parser.add_argument(
        "--end-signpost",
        type=str,
        help="Specify a signpost to delimit the ending range of the data. The first instance of the matching signpost will be used as the end of the data range. If the same value is provided for both start and end, the end range will be the second instance of the signpost.",
        default=None,
    )
    parser.add_argument(
        "--ignore-signposts",
        action="store_true",
        help="Ignore all signposts and use the entire file for analysis",
    )
    parser.add_argument(
        "--print-signposts",
        action="store_true",
        help="Print signposts between any defined start/end signposts",
    )
    parser.add_argument(
        "--min-percentage",
        type=float,
        default=0.5,
        help="Minimum percentage for coloring (default: 0.5)",
    )
    parser.add_argument(
        "--id-range",
        type=str,
        help="Show only rows with IDs in the specified range (e.g., '5-10', '31-', or '-12')",
    )
    parser.add_argument(
        "--arch",
        type=str,
        help=(
            "Specify or override architecture (wormhole, blackhole/p150, p100, bh20, N1). "
            "New op perf reports auto-detect the chip architecture, but not the Blackhole card SKU."
        ),
        default=None,
    )
    parser.add_argument(
        "--color",
        action="store_true",
        help="Force colored output even when output is redirected",
    )
    parser.add_argument(
        "--no-color", action="store_true", help="Force output without color"
    )
    parser.add_argument(
        "--csv", type=str, help="Output filename for CSV format", metavar="OUTPUT_FILE"
    )
    parser.add_argument(
        "--no-advice",
        action="store_true",
        help="Only show the table section of the report",
    )
    parser.add_argument(
        "--tracing-mode", action="store_true", help="Do not sort when in tracing mode"
    )
    parser.add_argument(
        "--raw-op-codes", action="store_true", help="Include raw op codes in output"
    )
    parser.add_argument(
        "--no-host-ops", action="store_true", help="Do not include host ops in output"
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip generating the operation summary report",
    )
    parser.add_argument(
        "--group-by",
        choices=["op", "memory", "category"],
        default="memory",
        help="Group summary by: 'op' (operation name), 'memory' (input0 layout), 'category' (compute/data/tensor)",
    )
    parser.add_argument(
        "--classic-colors",
        action="store_true",
        help="Use classic tab20 colors instead of category-themed colors",
    )
    parser.add_argument(
        "--summary-file",
        type=str,
        metavar="FILE",
        help="Output file for summary report (CSV and PNG)",
    )
    parser.add_argument(
        "--no-stacked-report",
        action="store_true",
        help="Do not generate a stacked report (deprecated, use --no-summary)",
    )
    parser.add_argument(
        "--no-stack-by-in0",
        action="store_true",
        help="Do not group the stacked report by the layout of Input 0 (deprecated, use --group-by=op)",
    )
    parser.add_argument(
        "--stacked-csv",
        type=str,
        help="Output filename for the stacked report CSV (deprecated, use --summary-file)",
        metavar="STACKED_FILE",
    )
    parser.add_argument(
        "--no-merge-devices",
        action="store_true",
        help="Don't merge rows from multiple devices",
    )
    parser.add_argument(
        "--active-experts",
        type=int,
        default=None,
        help="Active experts per input batch group for SparseMatmul rows whose CSV attributes do not include numeric nnz",
    )
    parser.add_argument(
        "--noc-traces",
        metavar="DIR",
        help="Folder of NoC traces (python -m tracy --collect-noc-traces) for the Measured DRAM columns; default: "
        "the .logs folder of the tracy run that wrote the CSV",
    )
    parser.add_argument(
        "--sync-file",
        metavar="FILE",
        help="sync_device_info.csv (python -m tracy --sync-host-device) for the chip arrival columns; default: from "
        "the same .logs folder",
    )
    parser.add_argument(
        "--no-auto-logs",
        action="store_true",
        help="Do not look for NoC traces and the sync file next to the CSV",
    )
    parser.add_argument(
        "--json",
        metavar="FILE",
        help="Also write the per-op report as JSON (schema tt-perf-report/ops/v1, the CSV's columns)",
    )

    args = parser.parse_args()

    # Set the global color_output variable
    set_color_output(args.color, args.no_color)

    # Parse id_range
    try:
        id_range = parse_id_range(args.id_range)
    except ValueError:
        print(
            colored(
                "Invalid --id-range format. Please use 'START-END', 'START-', or '-END'.",
                "red",
            )
        )
        exit(1)

    if args.active_experts is not None and args.active_experts <= 0:
        print(
            colored(
                "Invalid --active-experts value. Please provide a positive integer.",
                "red",
            )
        )
        exit(1)

    return args, id_range


def describe_measured_input(entry):
    if "columns" in entry:
        return " and ".join(entry["columns"]) + " columns"
    counts = ", ".join(
        f"{entry[key]} {key}" for key in ("programs", "devices") if key in entry
    )
    return f"{entry['path']} next to {entry['csv']} ({counts})"


def annotate_measured_inputs(
    df,
    csv_files,
    arch_spec,
    valid_duration,
    id_range=None,
    noc_traces=None,
    sync_file=None,
    auto_logs=True,
):
    """
    Find each input CSV's measured inputs and add the measured columns to the
    per-device frame. --noc-traces and --sync-file name one run's files, so
    with several CSVs they apply to the first and the rest use their own .logs.
    Returns the inputs used, as --json lists them.
    """
    if len(csv_files) > 1 and (noc_traces or sync_file):
        print(
            colored(
                "--noc-traces and --sync-file apply to the first CSV; the others use their own .logs.",
                "yellow",
            )
        )
    sources = []
    for index, csv_path in enumerate(csv_files):
        given_noc, given_sync = (noc_traces, sync_file) if index == 0 else (None, None)
        if auto_logs:
            sources.append(measured.discover_source(csv_path, given_noc, given_sync))
        else:
            sources.append(measured.MeasuredSource(csv_path, given_noc, given_sync))

    duration_ns = np.where(
        valid_duration, finite_float_column(df, "DEVICE KERNEL DURATION [ns]"), np.nan
    )
    # Only rows an op in the id range can report need their NoC traces: a
    # merged op takes its measured figures from the row whose ID it keeps.
    wanted = None
    if id_range and "ORIGINAL_ROW" in df.columns:
        start, end = id_range
        original_rows = df["ORIGINAL_ROW"].to_numpy()
        wanted = np.ones(len(df), dtype=bool)
        if start is not None:
            wanted &= original_rows >= start
        if end is not None:
            wanted &= original_rows <= end

    inputs = measured.annotate_measured(
        df,
        sources,
        arch_spec.dram_noc0_x,
        duration_ns,
        wanted,
        warn=lambda message: print(colored(message, "yellow")),
    )
    for name in ("noc_traces", "chip_sync"):
        for entry in inputs[name]:
            print(
                colored(
                    f"Measured columns: {name} from {describe_measured_input(entry)}",
                    "cyan",
                )
            )
    return inputs


def generate_perf_report(
    csv_files,
    start_signpost,
    end_signpost,
    ignore_signposts,
    print_signposts,
    min_percentage,
    id_range,
    arch,
    csv_output_file,
    no_advice,
    tracing_mode,
    raw_op_codes,
    no_host_ops,
    no_summary,
    group_by,
    classic_colors,
    summary_file,
    no_stacked_report,
    no_stack_by_in0,
    stacked_csv,
    no_merge_devices,
    active_experts=None,
    noc_traces=None,
    sync_file=None,
    json_output_file=None,
    auto_logs=True,
):
    # Handle backward compatibility and convert new arguments to internal logic
    # Priority: new arguments > legacy arguments
    if no_summary:
        no_stacked_report = True

    stack_by_in0 = (group_by == "memory") if group_by else (not no_stack_by_in0)
    stack_by_category = group_by == "category"
    use_simple_colors = classic_colors

    # Prefer summary_file over stacked_csv
    if summary_file:
        stacked_report_file = summary_file
    else:
        stacked_report_file = stacked_csv

    df = merge_perf_traces(csv_files)

    # Detect CSV format version
    csv_format = detect_csv_format(df)

    if csv_format == CsvFormat.V1:
        print(colored(f"Detected CSV format: v1 (legacy format)", "cyan"))
    elif csv_format == CsvFormat.V2:
        print(colored(f"Detected CSV format: v2", "cyan"))
    elif csv_format == CsvFormat.V2_1:
        print(
            colored(
                f"Detected CSV format: v2.1 (with device arch and worker core count)",
                "cyan",
            )
        )
        csv_arch = ArchitectureSpec._get_arch_name_from_df(df)
        user_arch = arch

        if arch is None:
            arch = csv_arch
            print(colored(f"Using architecture from CSV: {arch}", "cyan"))
        else:
            print(
                colored(
                    f"Using user-specified architecture: {arch} (CSV detected {csv_arch})",
                    "cyan",
                )
            )

    # Create ArchitectureSpec early to pass through analysis functions
    if csv_format == CsvFormat.V2_1:
        # For v2.1, use the selected/detected architecture and CSV worker count.
        # from_df tolerates an unknown DEVICE ARCH but not an unknown --arch, so
        # it is told which this is rather than reading the column again.
        arch_spec = ArchitectureSpec.from_df(
            df, arch, arch_from_csv=user_arch is None
        )
    else:
        # For v1 and v2, use the arch parameter (either default or user-specified)
        arch_spec = ArchitectureSpec.from_name(arch)

    # On a partitioned capture no row reports the real grid, so this number is
    # the largest budget observed rather than a fact about the chip - it can even
    # exceed the architecture's registered grid. Naming it "Worker cores" under
    # the architecture's own name would assert a grid size the file never
    # reported, so say which of the two it is.
    # The budgets themselves are listed by _get_worker_core_count_from_df, so
    # naming the largest is enough here.
    if arch_spec.worker_cores is None:
        cores_description = "Worker cores: not reported"
    elif len(arch_spec.observed_budgets) > 1:
        cores_description = (
            f"largest observed worker core budget: {arch_spec.worker_cores}"
        )
    else:
        cores_description = f"Worker cores: {arch_spec.worker_cores}"
    print(colored(f"Architecture: {arch_spec.name}, {cores_description}", "cyan"))

    # Add a column for original row numbers
    df["ORIGINAL_ROW"] = (
        df.index + 2
    )  # +2 to match Excel row numbers (1-based + header)

    # Sort the DataFrame by "HOST START TS" column
    # Sorting by HOST START TS is incorrect when using tracing mode since the tracing ops timestamps are the ones when captured and not executed
    if "HOST START TS" in df.columns and not tracing_mode:
        print(colored("Sorting CSV by 'HOST START TS' column...", "cyan"))
        df = df.sort_values(by="HOST START TS")
    elif tracing_mode:
        print(
            colored(
                "Tracing mode enabled. CSV will not be sorted by 'HOST START TS'.",
                "cyan",
            )
        )
    else:
        print(
            colored(
                "Warning: 'HOST START TS' column not found. CSV will not be sorted.",
                "yellow",
            )
        )

    df = filter_by_signpost(
        df, start_signpost, end_signpost, ignore_signposts, print_signposts
    )
    # Before merging: cycle counters are per device, and a merged row keeps only
    # one device's counters, so consecutive merged rows cannot be compared.
    valid_duration = valid_device_duration_mask(
        df, is_partitioned_capture(df, arch_spec)
    )
    df.insert(len(df.columns), DURATION_VALID_COLUMN, valid_duration)
    annotate_overlap(df, valid_duration)
    measured_inputs = annotate_measured_inputs(
        df,
        csv_files,
        arch_spec,
        valid_duration,
        id_range,
        noc_traces,
        sync_file,
        auto_logs,
    )
    # The per-device rows, for re-measuring overlap after an id range and for
    # per-device totals once rows are merged - only the columns those read, so
    # the full pre-merge frame is not kept alive for the rest of the run.
    pre_merge_df = df[
        [
            column
            for column in (
                *OVERLAP_INPUT_COLUMNS,
                "ORIGINAL_ROW",
                OVERLAP_BUSY_COLUMN,
                OVERLAP_COLUMN,
                OVERLAP_IDLE_COLUMN,
            )
            if column in df.columns
        ]
    ]
    unique_devices = df["DEVICE ID"].nunique()

    devices_kept_separate = (
        no_merge_devices and "DEVICE ID" in df.columns and unique_devices > 1
    )
    busy_time_label = describe_busy_time(unique_devices, devices_kept_separate)
    if devices_kept_separate:
        print(
            colored(
                f"Detected data from {unique_devices} devices. Keeping separate device data...",
                "cyan",
            )
        )
    elif unique_devices == 0:
        print(colored("No device operations found in the CSV data.", "yellow"))
    else:
        print(
            colored(
                f"Detected data from {unique_devices} devices. Merging device data...",
                "cyan",
            )
        )
        df = merge_device_rows(df)

    rows = []
    prev_non_signpost_row = None
    device_ops = 0
    host_ops = 0
    signpost_count = 0
    prev_non_signpost_invalid_duration = None
    merged_rows_by_id = {}
    for _, row in df.iterrows():
        op_data, current_gap = analyze_op(
            row,
            prev_non_signpost_row,
            csv_format,
            arch_spec,
            active_experts,
            prev_row_invalid_duration=prev_non_signpost_invalid_duration,
        )
        op_data["ID"] = Cell(row["ORIGINAL_ROW"])  # Use the original row number
        merged_rows = row.get(MERGED_ROWS_COLUMN)
        device_row_ids = None
        if isinstance(merged_rows, tuple):
            merged_rows_by_id[row["ORIGINAL_ROW"]] = merged_rows
            # Space-separated: some spreadsheet locales split fields on ";", and
            # "," would quote every cell. A row standing only for itself is blank.
            if len(merged_rows) > 1:
                device_row_ids = " ".join(str(int(member)) for member in merged_rows)
        op_data[DEVICE_ROW_IDS_HEADER] = Cell(device_row_ids)
        # Signpost rows leave this column blank, so pandas reads it as float.
        op_data["Global Call Count"] = Cell(get_int(row, "GLOBAL CALL COUNT"))
        if raw_op_codes:
            op_data["Raw OP Code"] = Cell(row["OP CODE"])

        # OP TYPE column is only present in raw format/df and is not part of the op_data/rows dictionary used later
        # append " (signpost)" to the OP Code if this row is a signpost to distinguish it
        if "signpost" in row["OP TYPE"]:
            op_data["OP Code"].raw_value = f"{row['OP CODE']} (signpost)"
            op_data["Device Time"].raw_value = None  # Signposts have no device time
        else:
            # Update prev_non_signpost_row only for non-signpost operations
            prev_non_signpost_row = row
            prev_non_signpost_invalid_duration = op_data[
                "Invalid Device Duration"
            ].raw_value
            # Classify the sanitised op code: classify_operation echoes unknown names to the
            # terminal, and the raw cell is untrusted text.
            op_data["Op Category"] = Cell(
                classify_operation(op_data["OP Code"].raw_value)
            )

        rows.append(op_data)

        # Count device and host ops, ignore signposts
        if is_host_op(op_data):
            host_ops += 1
        elif is_signpost_op(op_data):
            signpost_count += 1
        else:
            device_ops += 1

    # Calculate total duration and add derived columns
    add_derived_columns(rows)

    # Filter rows based on id_range
    rows = filter_by_id_range(rows, id_range)
    kept = kept_pre_merge_rows(rows, pre_merge_df, merged_rows_by_id)
    kept_rows, kept_valid = pre_merge_df.loc[kept], valid_duration[kept]
    if id_range:
        measurement = measure_overlap(kept_rows, kept_valid)
        reattribute_overlap(rows, measurement, kept_rows["ORIGINAL_ROW"])
    else:
        measurement = OverlapMeasurement(
            *(
                (
                    kept_rows[column].to_numpy(dtype="float64")
                    if column in kept_rows.columns
                    else np.full(len(kept_rows), np.nan)
                )
                for column in (OVERLAP_BUSY_COLUMN, OVERLAP_COLUMN, OVERLAP_IDLE_COLUMN)
            )
        )

    if no_host_ops:
        rows = filter_host_ops(rows)

    # Recalculate derived columns after filtering
    add_derived_columns(rows)

    rows = [
        color_row(op_data, op_data["Total %"].raw_value, min_percentage)
        for op_data in rows
    ]
    print_sparse_matmul_active_experts_warning(rows)
    print_invalid_duration_warning(rows)

    # Counted from the rows actually being reported, after every filter, so the
    # count and the promotion decision describe what the reader will see. The ids
    # come only from get_op_sub_device_id, so there is one definition of "blank".
    sub_device_count = count_sub_devices(
        op_data["Sub Device ID"].raw_value
        for op_data in rows
        if "Sub Device ID" in op_data
    )

    # Budgets can vary without the capture carrying any subdevice id - an older
    # profiler, or a file whose id column is blank throughout. The varying budget
    # is what changes the maths, so it alone is enough to promote the column;
    # otherwise the per-op values would be applied with nothing in the table to
    # show it, which is the complaint this change exists to fix.
    reported_budgets = {
        op_data["Available Cores"].raw_value
        for op_data in rows
        if "Available Cores" in op_data
        and op_data["Available Cores"].raw_value is not None
    }

    show_sub_device_ids = sub_device_count > 0
    show_available_cores = show_sub_device_ids or len(reported_budgets) > 1

    if show_sub_device_ids:
        print(
            colored(
                f"Subdevices: {sub_device_count} - using per-op worker core budgets.",
                "cyan",
            )
        )
    elif show_available_cores:
        print(
            colored(
                f"Worker core budgets vary across ops {sorted(reported_budgets, reverse=True)} "
                "- using per-op values.",
                "cyan",
            )
        )

    # Overlap is only reported on a partitioned run. The interval anchoring in
    # annotate_overlap is empirical, and on a single grid ops cannot run
    # concurrently anyway, so there any overlap it found would be an artefact of
    # the capture rather than something to put in front of the reader.
    timed_ops = [
        op_data for op_data in rows if op_data["Device Time"].raw_value is not None
    ]
    measured_ops = [
        op_data for op_data in timed_ops if op_data[BUSY_TIME_KEY].raw_value is not None
    ]
    has_overlap_data = show_available_cores and bool(measured_ops)
    # Merged rows each take one device's timing, so whether ops overlapped is a
    # question for each device's own measurement, not for the rows on show.
    timelines = {}
    if has_overlap_data and unique_devices > 1 and not devices_kept_separate:
        timelines = device_timelines(kept_rows, kept_valid, measurement)
    devices_with_overlap = sum(
        1 for _, _, overlap_ns in timelines.values() if overlap_ns > 0
    )
    has_overlap = has_overlap_data and (
        devices_with_overlap > 0
        or any(op_data["Overlap"].raw_value for op_data in rows)
    )
    if not has_overlap:
        for op_data in rows:
            op_data["Overlap"], op_data[BUSY_TIME_KEY] = overlap_cells(None, None)
            op_data[IDLE_TIME_KEY] = idle_cell(None)

    slowest_device = None
    if has_overlap and timelines:
        slowest_id, slowest_device = max(
            timelines.items(), key=lambda item: item[1][0] + item[1][1]
        )
        # Tracing advice weighs each op's idle time against the slowest device's
        # busy + idle, so each op takes its idle time from that device too. An op
        # the device did not run, or whose idle it could not measure, adds none.
        device_ids = finite_float_column(kept_rows, "DEVICE ID")
        idle_on_slowest = {
            original_row: idle_ns
            for original_row, device_id, idle_ns in zip(
                kept_rows["ORIGINAL_ROW"], device_ids, measurement.idle
            )
            if device_id == slowest_id
        }
        for op_data in rows:
            if op_data["Device Time"].raw_value is None:
                continue
            members = merged_rows_by_id.get(
                op_data["ID"].raw_value, (op_data["ID"].raw_value,)
            )
            idle_ns = next(
                (
                    idle_on_slowest[member]
                    for member in members
                    if member in idle_on_slowest
                ),
                None,
            )
            op_data[IDLE_TIME_KEY] = idle_cell(finite_float(idle_ns) or 0.0)
    timeline = measure_timeline(rows, has_overlap, busy_time_label, slowest_device)

    # Ops without usable cycle data still count, in full, as though they ran
    # sequentially; say so rather than present the totals as fully measured.
    coverage = ""
    if has_overlap_data and len(measured_ops) < len(timed_ops):
        coverage = (
            f" Overlap was measured for {len(measured_ops)} of {len(timed_ops)} ops; the other "
            f"{len(timed_ops) - len(measured_ops)} have no usable cycle data and are assumed to run sequentially."
        )
    if has_overlap and timeline.slowest_device:
        slowest_op_time = timeline.busy + timeline.overlap
        print(
            colored(
                f"Overlap: ops ran concurrently on {devices_with_overlap} of {len(timelines)} devices; "
                f"{timeline.overlap_phrase} "
                f"({timeline.overlap / slowest_op_time * 100 if slowest_op_time else 0:.1f}% of it). The overall "
                f"DRAM roofline and the tracing-savings estimate use {timeline.busy_label}; "
                "Total % and the stacked report remain shares of summed op time."
                + coverage,
                "cyan" if not coverage else "yellow",
            )
        )
    elif has_overlap:
        print(
            colored(
                f"Overlap: {timeline.overlap:,.0f} μs of op time ran concurrently with other ops on the same "
                f"device ({timeline.overlap / timeline.summed * 100:.1f}% of summed op time). The overall "
                f"DRAM roofline and the tracing-savings estimate use {timeline.busy_label}; "
                "Total % and the stacked report remain shares of summed op time."
                + coverage,
                "cyan" if not coverage else "yellow",
            )
        )
    elif has_overlap_data and coverage:
        print(
            colored(
                "No overlap detected among the ops with usable cycle data." + coverage,
                "yellow",
            )
        )
    elif has_overlap_data:
        print(colored("No overlap detected between subdevices.", "cyan"))
    elif show_available_cores:
        print(
            colored(
                "Warning: this capture has no usable DEVICE FW END CYCLE data, so overlap between subdevices "
                "cannot be detected. Totals assume ops ran sequentially and overcount any overlapped work: "
                "summed device time, the overall DRAM roofline (so its achieved GB/s is understated) and "
                "the tracing-savings estimate.",
                "yellow",
            )
        )

    base_visible_headers = [
        "ID",
        "Total %",
        "Bound",
        "OP Code",
        "Device",
        "Device Time",
        "Op-to-Op Gap",
        "Cores",
        "DRAM",
        "DRAM %",
        "FLOPs",
        "FLOPs %",
        "Math Fidelity",
    ]

    additional_headers = [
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
        "Overlap",
        DEVICE_ROW_IDS_HEADER,
        *MEASURED_HEADERS,
    ]

    # The CSV is a machine-readable contract for downstream consumers, so its
    # column set and order must not depend on the contents of the input. The
    # terminal table is free to vary: on a partitioned run the subdevice columns
    # are the point, and on every other run they would be blank.
    csv_headers = base_visible_headers + additional_headers

    visible_headers = list(base_visible_headers)
    if show_sub_device_ids:
        visible_headers.insert(visible_headers.index("Device") + 1, "Sub Device ID")
    if show_available_cores:
        visible_headers.insert(visible_headers.index("Cores") + 1, "Available Cores")
    if has_overlap:
        visible_headers.insert(visible_headers.index("Op-to-Op Gap") + 1, "Overlap")

    # --csv and --json carry the same columns, optional ones included.
    all_headers = list(csv_headers)
    if not no_advice:
        all_headers.append("Advice")
    if raw_op_codes:
        all_headers.append("Raw OP Code")
    if not no_advice and (csv_output_file or json_output_file):
        for op_data in rows:
            advice = generate_matmul_advice(op_data) if is_matmul_op(op_data) else ""
            op_data["Advice"] = Cell(" • ".join(advice))

    if json_output_file:
        write_json_report(json_output_file, rows, all_headers, measured_inputs)
    if csv_output_file:
        print(colored(f"Writing CSV output to {csv_output_file}", "cyan"))
        with open(csv_output_file, "w") as f:
            csv_writer = csv.DictWriter(
                f,
                fieldnames=[
                    report_csv_column_labels.get(header, header)
                    for header in all_headers
                ],
            )
            csv_writer.writeheader()
            for op_data in rows:
                row = {
                    header: escape_csv_formula(op_data[header].raw_value)
                    for header in all_headers
                    if header in op_data
                }
                csv_writer.writerow(
                    {report_csv_column_labels.get(k, k): v for k, v in row.items()}
                )
        overall_dram_speed, overall_dram_percentage = calculate_overall_dram_roofline(
            rows, timeline.busy
        )
        if overall_dram_percentage is not None:
            print(
                colored(
                    f"Overall DRAM roofline (modeled ops): {overall_dram_percentage:.1f}% ({overall_dram_speed:.0f} GB/s)",
                    "cyan",
                )
            )
        elif overall_dram_speed is not None:
            print(
                colored(
                    f"Overall DRAM bandwidth (modeled ops): {overall_dram_speed:.0f} GB/s",
                    "cyan",
                )
            )
    else:
        if not rows:
            print(colored("No operations to display after applying filters.", "yellow"))
            return

        col_widths = [
            max(
                max(visible_length(str(row[header])) for row in rows),
                visible_length(header),
            )
            for header in visible_headers
        ]
        dev_idx = visible_headers.index("Device")
        col_widths[dev_idx] = max(col_widths[dev_idx], 7)

        print_performance_table(
            rows,
            visible_headers,
            col_widths,
            device_ops,
            host_ops,
            signpost_count,
            timeline,
        )
        if not no_advice:
            print_advice_section(rows, visible_headers, col_widths, timeline)

    # handle stacked report generation
    if not (no_stacked_report) and rows:
        stacked_report = generate_stacked_report(
            rows,
            visible_headers,
            stack_by_in0,
            stack_by_category,
            no_merge_devices,
            no_host_ops,
        )

        if stacked_report.empty:
            print(colored("No data available for stacked report generation.", "yellow"))
            return

        if not csv_output_file:
            print_stacked_report(stacked_report)
        stacked_caption = None
        if timeline.has_overlap:
            # The column names are a CSV contract, so the caveat goes alongside
            # the report - and into the PNG's title - rather than into its headers.
            print(
                colored(
                    f"Stacked report: Device Time Sum and Total % add up summed op time ({timeline.summed:,.0f} μs), "
                    f"{timeline.overlap_phrase}; {timeline.busy_label} was {timeline.busy:,.0f} μs.",
                    "cyan",
                )
            )
            stacked_caption = (
                f"Summed op time {timeline.summed:,.0f} μs; {timeline.overlap_phrase}; "
                f"{timeline.busy_label} {timeline.busy:,.0f} μs"
            )
        if stacked_report_file or csv_output_file:
            base = (
                stacked_report_file or f"{os.path.splitext(csv_output_file)[0]}_stacked"
            )
            print(colored(f"Writing CSV stacked report to {base}.csv", "cyan"))
            dump_stacked_report(stacked_report, f"{base}.csv")
            print(colored(f"Plotting PNG stacked report to {base}.png", "cyan"))
            plot_stacked_report(
                stacked_report,
                f"{base}.png",
                stack_by_category,
                not use_simple_colors,
                no_merge_devices=no_merge_devices,
                caption=stacked_caption,
            )


def is_host_op(op_data):
    return HOST_OP_MARKER in op_data["OP Code"].raw_value


def is_signpost_op(op_data):
    return "signpost" in op_data["OP Code"].raw_value


if __name__ == "__main__":
    main()
