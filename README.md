# Performance Report Analysis Tool

![Example perf report](images/example_perf_report.png)

This tool analyzes performance traces from Metal operations, providing insights into throughput, bottlenecks, and optimization opportunities.

## Installation

This tool can be installed from PyPI:

```bash
pipx install tt-perf-report
```

Installing with pipx will automatically create a virtual environment and make the `tt-perf-report` command available.

Python 3.10 or later is required, the same minimum as [tt-metal](https://github.com/tenstorrent/tt-metal) and [ttnn-visualizer](https://github.com/tenstorrent/ttnn-visualizer). If the minimum changes in any of these repositories, update it in the others too. Use Python 3.11 or later where you can: newer Pillow releases with security fixes no longer support Python 3.10, so a 3.10 install gets an older Pillow (see the Pillow floors in `pyproject.toml`). The tool only writes PNG charts and never reads images, so the exposure is small.

## Generating Performance Traces

1. Build Metal with performance tracing (enabled in default build):
```bash
./build_metal
```

2. Run your test in TT-Metal with the tracy module to capture traces:
```bash
python -m tracy -r -p -v -m pytest path/to/test.py
```
This generates a CSV file containing operation timing data.

## Using Tracy Signposts

Tracy signposts mark specific sections of code for analysis. Add signposts to your Python code:

```python
import tracy

# Mark different sections of your code
tracy.signpost("Compilation pass")
model(input_data)

tracy.signpost("Performance pass")
for _ in range(10):
    model(input_data)
```

The tool uses the last signpost by default, which is typically the most relevant section for a performance test(e.g., the final iteration after compilation / warmup).

Common signpost usage:
- `--start-signpost NAME`: Analyze ops after the specified signpost
- `--end-signpost NAME`: Analyze ops before the specified signpost
- `--ignore-signposts`: Analyze the entire trace
- `--print-signposts`: Prints any signposts within the window defined when using the start/end signpost arguments

## Filtering Operations

The output of the performance report is a table of operations. Each operation is assigned a unique ID starting from 1. You can re-run the tool with different IDs to focus on specific sections of the trace.

Use `--id-range` to analyze specific sections:
```bash
# Analyze ops 5 through 10
tt-perf-report trace.csv --id-range 5-10

# Analyze from op 31 onwards
tt-perf-report trace.csv --id-range 31-

# Analyze up to op 12
tt-perf-report trace.csv --id-range -12
```

This is particularly useful for:
- Isolating decode pass in prefill+decode LLM inference
- Analyzing single transformer layers without embeddings/projections
- Focusing on specific model components

## Output Options

- `--min-percentage value`: Dim ops below specified % of total time (default: 0.5)
- `--color/--no-color`: Force colored/plain output
- `--csv FILENAME`: Output the table to CSV format for further analysis or inclusion into automated reporting pipelines. Values are written unrounded, without the units the terminal table puts in each cell, so columns with a unit carry it in the header instead: **Total [%]**, **Device Time [μs]**, **Op-to-Op Gap [μs]**, **DRAM [GB/s]**, **DRAM [%]**, **FLOPs [TFLOPs]**, **FLOPs [%]** and **Overlap [μs]**, following the stacked report CSV. A blank cell means no value. Rounding a CSV value to the table's precision gives the printed figure.
- `--no-advice`: Show only performance table, skip optimization advice
- `--active-experts K`: Use K active experts per input batch group for `ttnn.sparse_matmul` rows whose CSV attributes do not include numeric `nnz`
- `--arch ARCH`: Override architecture/SKU detection. Use `p100` for Blackhole P100 traces because profiler CSVs identify the chip family but not the card SKU. When `DEVICE ARCH` names an architecture with no spec here, the report still runs with a warning, and leaves **FLOPs %**, **DRAM %** and **Bound** blank (except `HOST` for host ops) rather than judge the op against another architecture's peaks. An unknown `--arch` is still an error.

> **Upgrading from 1.5.x:** `--csv` gains one column, **Device Row IDs**, after **Overlap [μs]** and before **Advice**. Every other column keeps its name and relative order, so a reader that looks columns up by name is unaffected; one that reads columns by position must account for it.

> **Upgrading from 1.4.x:** the eight `--csv` columns listed above gained a bracketed unit in their header, and the percentage columns dropped the `%` from their name (`DRAM %` is now `DRAM [%]`), so a reader that looks columns up by name must use the new names. The stacked report CSV's `Total % [%]` column is now `Total [%]`. Column order is unchanged in both files. With `--no-merge-devices` the stacked report's rows, printed and in its CSV, are now grouped by device, each device's rows in descending device time; the CSV was previously sorted by device time across all devices. Blank datatype and **Global Call Count** cells are now written empty rather than as `nan`, and **Global Call Count** as a whole number (`1024`, not `1024.0`).

## Understanding the Performance Report

The performance report provides several key metrics for analyzing operation performance:

### Core Metrics

- **Device Time**: Time spent executing the operation on device (in microseconds)
- **Op-to-op Gap**: Time between operations, including host overhead and kernel dispatch (in microseconds). A negative gap means the operation started before its predecessor finished, which is what concurrent subdevices look like; it is shown as reported but adds nothing to the gap total or to **Total %**. It need not match **Overlap** for the same op: the gap is measured against the previous op only, while **Overlap** is how much of this op any earlier op on the device covered
- **Total %**: This operation's share of the report's summed device time and op-to-op gaps. The shares always sum to 100%. When operations overlap, that sum is larger than the wall-clock time, so a share of summed time is not a share of elapsed time (see **Overlap**)
- **Overlap**: On a run partitioned into subdevices, how much of this operation's device time was already covered by an earlier operation on the same device, i.e. the ops ran concurrently on disjoint core ranges. It is blank when there is no overlap, and blank throughout on a run that is not partitioned. The terminal table only shows the column when some op overlapped; `--csv` always emits it.
  - When ops overlap, the total row's **Device Time** is the wall-clock **busy time**, its **Overlap** is the overlapped op time, and its **Total %** reads `100%*`: the op shares add up to 100% of summed op time, not of elapsed time, and a footnote under the total row says so and gives both times. Merged devices ran in parallel, so busy time, overlap and idle time are those of the slowest device, measured on that device's own timeline, and whether ops overlapped at all is judged on each device's timeline. The merged rows each take one device's timing, so their Overlap cells need not add up to the total row's. With `--no-merge-devices` the devices ran in parallel, so busy time is summed over them and is not elapsed time either. The overall DRAM roofline (both its GB/s and its DRAM %) is then computed against busy time. The tracing-savings estimate counts only idle time no op covered: a gap another subdevice was busy through is not time tracing could save. **Total %** and the stacked report's **Device Time Sum** and percentages stay based on summed op time. Their column names do not say so, so a note printed alongside the stacked report, and a caption in its PNG title, give the summed and busy times; the CSV files carry no such marker, but **Overlap** in `--csv` shows which ops overlapped.
  - Each op is placed in time as the interval ending at `DEVICE FW END CYCLE` and lasting its kernel duration. Cycles are converted with a ratio read from the file (`DEVICE FW DURATION [ns]`), and ops on different devices are never compared, because device clocks are not synchronised. The anchoring is empirical: raw FW start-to-end spans overlap even on sequential runs, while these intervals do not on any sequential capture tested.
  - Overlap needs `DEVICE FW START CYCLE` and `DEVICE FW END CYCLE`. Ops whose counters are missing, or whose end does not follow their start, are not measured and count in full; when only some ops are measured the report says how many.
  - On a partitioned capture, a long negative op-to-op gap does not by itself mark an op's duration as invalid: it does only when the op would have started before the previous op on its device did, as in corrupt trace captures.
  - Ops running concurrently still share one memory system, so their **DRAM %** figures can add up to more than 100% of the chip, and so can the overall DRAM %.
  - With `--id-range`, overlap is measured among the ops in the range only, so an op is not shown as overlapping one the range left out.
- **Cores**: Number of compute cores used by the operation.
  DRAM-sharded matmuls use the architecture's DRAM-interface workers: 12 on Wormhole, 8 on Blackhole P150, and 7 on Blackhole P100.
- **Available Cores**: Worker cores the operation could have used, read per operation from newer profiler CSVs. On a run that partitions the chip into subdevices this is that subdevice's own budget; otherwise it is the full worker grid the profiler reports. When the whole column is absent it falls back to the architecture's registered grid (e.g. 64 on Wormhole, 110 on Blackhole, 20 on `bh20` and `n1`); when only an individual cell is blank or malformed, it falls back to the largest budget the file does report, which on a partitioned run may be another subdevice's. Grid-size advice and the **Cores** coloring are measured against this value rather than against the whole chip; **FLOPs %** is unaffected, since utilization is based on the cores the operation actually used
- **Sub Device ID**: Subdevice the operation ran on. Blank means the full worker grid *only* when the input carries the `SUB DEVICE ID` column. On a capture that predates that column every cell is blank because no id was recorded, so a blank there means unknown rather than full-grid — including on a run whose differing **Available Cores** budgets show the chip was partitioned. The terminal table hides the column in that case, but `--csv` always emits it, so downstream consumers should read an entirely blank column as absent data, not as confirmed full-grid operation

**Sub Device ID** appears in the terminal table only when the run reports subdevices, and **Available Cores** only when subdevices or differing core budgets are reported — otherwise they would be columns of blanks or of one repeated value. Both are always present in `--csv` output, whose column set and order do not vary with the input.

- **Device Row IDs** (`--csv` only): When devices are merged, the **ID**s of the per-device rows a merged row stands for, separated by spaces in device-ID order (e.g. `6 3`), the row's own **ID** among them. Use it to link a merged op to every device's row of a `--no-merge-devices` report of the same capture, since which device's row a merged op keeps depends on its timing. Blank when the row stands only for itself: host ops, signposts, a single-device capture, an op only one device ran, and every row with `--no-merge-devices`

### Performance Metrics

- **DRAM**: Memory bandwidth achieved (in GB/s)
- **DRAM %**: Percentage of theoretical peak DRAM bandwidth (288 GB/s on Wormhole, 512 GB/s on Blackhole P150, or 448 GB/s on Blackhole P100)
- **Overall DRAM roofline**: The total row reports modeled DRAM bandwidth and DRAM % across the visible report window. Ops that declare their DRAM bytes (see **Bound Analysis**) count towards it alongside matmuls
- **FLOPs**: Compute throughput achieved (in TFLOPs)
- **FLOPs %**: Percentage of theoretical peak compute for the given math fidelity
- **Bound**: Performance classification of the operation:
  - `DRAM`: Memory bandwidth bound (>65% of peak DRAM)
  - `FLOP`: Compute bound (>65% of peak FLOPs)
  - `BOTH`: Both memory and compute bound
  - `SLOW`: Analysed, but neither DRAM nor FLOPs explains the duration (both below 65%)
  - `HOST`: Operation running on host CPU

  `DRAM`, `FLOP`, `BOTH` and `SLOW` are only derived for matmuls and for ops that declare their work (see **Bound Analysis**). A matmul needs both figures. An op that declares only its bytes or only its FLOPs gets `DRAM` or `FLOP` once that one figure reaches 65%, and a blank **Bound** below it, since the undeclared figure could still be the limit. A blank **Bound**, **DRAM %** or **FLOPs %** does not mean the op is fine: for most op types those figures are never modelled. `--csv` records which model ran in **Bound Analysis**, so read that before concluding an op is not a bottleneck.

### Classification Fields

Added to the per-op `--csv` output; the terminal table is unchanged. The stacked report's **Op Category** uses the same values.

- **Op Category**: The operation's category, as used by the stacked report. One of:
  - `Compute`: Matmuls, convolutions, eltwise, normalisation, attention and reductions. Ops that fuse a collective with real compute (for example `AllGatherMatmul`, `RMSAllGather`) are counted here.
  - `CCL`: Collective communication between devices over the fabric (all-gather, reduce-scatter, all-reduce, all-to-all, broadcast, send/receive, and the DeepSeek MoE `Dispatch`/`Combine` pair)
  - `DM`: Data movement within a device (sharding, copies, halo)
  - `TM`: Tensor manipulation (reshape, transpose, slice, concat, tilize)
  - `Host`: Operations running on the host CPU (`(torch)` ops)
  - `Other`: Not yet classified. The tool prints a warning naming each such op
  - Blank for signposts
- **Bound Analysis**: Which roofline model produced **DRAM %**, **FLOPs %** and **Bound**:
  - `full`: DRAM and FLOPs, from the op's shapes (matmuls) or from the work it declares (below). Either figure can still be blank when the trace lacks the inputs the model needs
  - `flops_only`: FLOPs only (convolutions), so **DRAM %** is always blank and **Bound** is never set
  - `none`: Not analysed; **DRAM %** and **FLOPs %** are blank whatever the op's real behaviour, and so is **Bound**, except `HOST` for host (`(torch)`) ops. Every op is `none` when the CSV's architecture has no spec

  Any op whose **ATTRIBUTES** declare its work on one device (`declared_dram_bytes_read`, `declared_dram_bytes_written`, `declared_flops`, optionally `declared_math_fidelity`; `ttnn.generic_op` writes them from `ProgramDescriptor.performance`) is analysed from those numbers, and a declaration overrides the matmul shape model. **DRAM** is the declared bytes over the device kernel duration, and **FLOPs %** uses the declared fidelity, else the op's **MATH FIDELITY**, and the op's core count. A negative or implausibly large declared count is read as undeclared, and a fidelity other than `HiFi4`, `HiFi3`, `HiFi2` or `LoFi` leaves **FLOPs %** blank
### Additional Fields

- **Math Fidelity**: Precision configuration used for matrix operations. Utilization is based on the operation's actual core count. Blackhole-family per-core peaks use phase divisors (HiFi4=/4, HiFi3=/3, HiFi2=/2, LoFi=/1). Wormhole uses published chip peaks; HiFi3 is HiFi4×4/3 (LoFi is empirical). Full-chip reference peaks are:
  - `HiFi4`: Highest precision — Wormhole 74 TFLOPs, Blackhole ~166 TFLOPs
  - `HiFi3`: High precision — Wormhole ~98.7 TFLOPs, Blackhole ~221 TFLOPs
  - `HiFi2`: Medium precision — Wormhole 148 TFLOPs, Blackhole ~332 TFLOPs
  - `LoFi`: Lowest precision — Wormhole 262 TFLOPs, Blackhole ~664 TFLOPs

The tool automatically highlights potential optimization opportunities:
- Red op-to-op times indicate high host or kernel launch overhead (>6.5μs)
- Red core counts indicate underutilization (fewer than 10 cores, and less than half of the cores the operation was given), excluding DRAM-sharded matmuls
- Green core counts indicate either all the cores the operation was given — the subdevice's budget on a partitioned run — or a DRAM-sharded matmul, which runs on a fixed set of DRAM-interface workers rather than on a grid it could grow into
- Green DRAM % and FLOPs % indicate good utilization of available resources
- Yellow metrics indicate room for optimization

## Measured columns

Besides the modelled DRAM % and FLOPs %, the report fills a measured block for any op, `ttnn.generic_op` and fused
kernels included, when the trace carries the inputs. Capture them in one run:

```bash
python -m tracy -r -o PROFILE_DIR \
    --collect-noc-traces --sync-host-device --enable-sum-profiling \
    --profiler-capture-perf-counters=fpu,pack,unpack,instrn,l1_0 --op-support-count 8000 \
    -m pytest path/to/test.py
tt-perf-report PROFILE_DIR/reports/<date>/ops_perf_results_<date>.csv --csv report.csv --json report.json
```

A capture with perf counters is processed without the C++ post-processing, and its CSV leaves **DEVICE ARCH** blank; pass `--arch blackhole` (or the right architecture) there, or the peaks default to Wormhole's.

tt-perf-report finds the NoC traces and `sync_device_info.csv` in `PROFILE_DIR/.logs` on its own: it looks two levels
above the CSV only while the CSV is still at `reports/<date>/ops_perf_results_*.csv`, and otherwise in a `.logs` folder
next to the CSV. `--noc-traces DIR` and `--sync-file FILE` point elsewhere, and `--no-auto-logs` turns the search off.
With several CSVs each uses its own `.logs`, and the two options apply to the first. A malformed trace file is skipped
with a warning. Each column stays blank without its input, and `--json` lists under `inputs` the NoC traces and sync
data used (paths relative to their CSV) and the perf-counter and sum-profiling columns the CSV carries, each an empty
list when absent.

| column | input | meaning |
|---|---|---|
| **Measured DRAM Bytes [B]**, **Measured DRAM [GB/s]**, **Measured DRAM [%]** | `--collect-noc-traces` | bytes of the op's NoC transfers whose remote end is a DRAM endpoint, per device, over the device kernel duration; % of the architecture's peak. Only transfers made through the instrumented dataflow API are traced |
| **Modelled DRAM Bytes [B]**, **Measured/Modelled DRAM**, **DRAM Model Mismatch** | NoC traces and a DRAM model (matmul shapes or the op's declared bytes) | measured over modelled bytes; the flag is set when they differ by more than 20 %, or when a model of zero bytes meets measured traffic |
| **FPU Util [%]**, **SFPU Util [%]**, **Math Util [%]**, **Packer Util [%]**, **Math Waiting on Unpack [%]**, **Thread Stall [%]** | `--profiler-capture-perf-counters` | means over the cores that ran a compute kernel (cores without one have no counters); Thread Stall is the highest of the three TRISC threads' stall rates |
| **CB Wait [%]** | `--enable-sum-profiling` | compute-side circular-buffer wait (wait front plus reserve back) as a share of the op's core time on its device |
| **Last Chip In**, **Arrival Spread [μs]**, **Last Chip Out**, **Finish Spread [μs]**, **Self Arrival Lead [μs]**, **Chip Sync Error [μs]** | `--sync-host-device` (or SYNCED START/END [ns] columns) | for the same op on every chip, on one clock: the chip that started last and by how much after the first, the chip that finished last, and how long this row's chip started before the last one. The device sync runs at device open and close; Chip Sync Error is how far those two fits disagree at the op, and can reach tens of μs on a long run, so read the arrival columns against it (Bound By does). It is blank when not measured: with the SYNCED columns, or when a device has only one fit |
| **Bound By** | all of the above, then the modelled roofline | one line per op, the first that applies: `host` for host ops, `DRAM (..% of peak)` from measured DRAM, `math (..% util)` from the counters, `waiting on chip N (.. μs)`, `waiting on CB (..% of compute time)`, `dispatch (gap .. μs > op .. μs)`, then the modelled **Bound** as `DRAM (modelled roofline)`, `math (modelled roofline)` or `DRAM and math (modelled roofline)`, else `unexplained`. Thresholds: 65 % for DRAM and math, a chip lead of at least 2 μs, 20 % of the op and twice the Chip Sync Error, CB waits from 30 % |

The CSV column set and order do not depend on the input, and `--json` writes the same columns per op, **Advice** and
**Raw OP Code** included when enabled, under the schema tag `tt-perf-report/ops/v1`, so a script or an agent can read
either without inspecting the file first. Blank cells are `null` in the JSON.

## Examples


> **Note:**  
> `trace.csv` in the examples below refers to your input CSV file (the performance trace you want to analyze).

Typical use:

```bash
tt-perf-report trace.csv
```

Merge traces captured on multiple machines from the same workload run:

```bash
tt-perf-report trace_host0.csv trace_host1.csv trace_host2.csv
```

Build a table of all ops with no advice:

```bash
tt-perf-report trace.csv --no-advice
```

View ops 100-200 with advice:

```bash
tt-perf-report trace.csv --id-range 100-200
```

Export the table of ops and columns as a CSV file:

```bash
tt-perf-report trace.csv --csv my_report.csv
```

## Releasing

Releases are published to PyPI by `.github/workflows/build-pypi.yml`:

1. In a pull request, bump `version` in `pyproject.toml` to a plain `X.Y.Z` version.
2. Add the `release` label to the pull request.
3. Merge it into `main`.

The push to `main` publishes the version to PyPI and creates the `vX.Y.Z` tag. Publishing runs only from `main`. If the version is already on PyPI, the run fails. If you add the label after the merge, re-run the workflow run for the merge commit.
