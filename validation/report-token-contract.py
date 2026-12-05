"""Summarize every measured vocabulary row without turning failed gates into passes."""
import argparse
import json
import math
from pathlib import Path
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", type=Path)
parser.add_argument("--grade-packed", action="store_true", help="Grade cross-backend logits and same-history isolation; report original-mode shift diagnostics separately")
args = parser.parse_args()
lines = args.log.read_text(errors="replace").splitlines()
ranking = re.compile(r"^ranking split=(\d) position=(\d+) reference=(\d+) candidate=(\d+) top5_overlap=(\d+) margin=(\S+)$")
metric = re.compile(r"^per-position context fill max abs (\S+) relative RMS (\S+) reference_l2 (\S+) near_zero_n (\d+) near_zero_peak (\S+)$")
rows = []
greedy = []
failures = []
for line in lines:
    if line.startswith("numerical gate failed:"):
        failures.append(line)
    if line.startswith("greedy first_difference="):
        greedy.append(int(line.split()[1].split("=")[1]))

ordered = [line for line in lines if line.startswith(("ranking ", "per-position context fill max abs "))]
for index, line in enumerate(ordered):
    hit = ranking.fullmatch(line)
    if not hit:
        continue
    # stdout and stderr may be interleaved. Match on stdout written in line mode.
    if index + 1 == len(ordered) or not (stats := metric.fullmatch(ordered[index + 1])):
        raise SystemExit("Missing per-position measurements after " + line)
    split, pos, reference, candidate, overlap, margin = hit.groups()
    peak, relative, norm, near_count, near_peak = stats.groups()
    if not all(math.isfinite(float(v)) and float(v) >= 0 for v in (peak, relative, norm, near_peak)):
        raise SystemExit("Invalid per-position metric")
    rows.append(dict(split=int(split), position=int(pos), top1_match=reference == candidate,
                     top5_overlap=int(overlap), reference_top1_margin=float(margin),
                     absolute_peak=float(peak), relative_l2=float(relative), reference_l2=float(norm),
                     near_zero_n=int(near_count), near_zero_peak=float(near_peak)))
if len(greedy) != 2 or not rows:
    raise SystemExit("Incomplete cache layout runs")
layouts = dict((int(a), int(b)) for a,b in re.findall(r"^context-layout split=(\d) rows=(\d+)$","\n".join(lines),re.M))
for split in (0, 1):
    positions = [r["position"] for r in rows if r["split"] == split]
    if not positions or positions != list(range(layouts.get(split,len(positions)))):
        raise SystemExit("Missing context positions")
shapes = {}
shape_lines = [line for line in lines if line.startswith(("shape split=", "batch-shape logits max abs "))]
for descriptor, measured in zip(shape_lines[::2], shape_lines[1::2], strict=True):
    info = re.fullmatch(r"shape split=(\d) length=(\d+) position=(\d+)", descriptor)
    stat = metric.fullmatch(measured.replace("batch-shape logits", "per-position context fill", 1))
    if not info or not stat:
        raise SystemExit("Invalid shape comparison record")
    split, length, pos = map(int, info.groups())
    peak, relative = map(float, stat.groups()[:2])
    if not all(math.isfinite(float(v)) and float(v) >= 0 for v in (peak, relative, stat[3], stat[5])):
        raise SystemExit("Invalid batch metric")
    result = shapes.setdefault(length, dict(rows=0, peak_absolute=0, worst_relative=0, above_025=0))
    result["rows"] += 1
    result["peak_absolute"] = max(result["peak_absolute"], peak)
    result["above_025"] += relative > 0.025
    if relative >= result["worst_relative"]:
        result.update(worst_relative=relative, worst_position=pos, worst_split=split)
if any(item["rows"] != 2 * n for n, item in shapes.items()):
    raise SystemExit("Missing batch shape rows")
invariants = ("same-backend shift equivariance", "shift with matched cache restoration",
              "absolute-position snapshot replay", "fork isolation", "GPU state serialization/restoration")
within = [line for line in failures if any(": " + label + " relative=" in line for label in invariants)]
cross = [line for line in failures if line not in within]
print(json.dumps(dict(batch_shapes=shapes, rows=len(rows), cross_backend_gate_failures=len(cross),
                      same_backend_gate_failures=len(within), worst_relative=max(rows,key=lambda r:r["relative_l2"]),
                      worst_absolute=max(rows,key=lambda r:r["absolute_peak"]),
                      minimum_top5_overlap=min(r["top5_overlap"] for r in rows),
                      top1_changes=[r for r in rows if not r["top1_match"]],
                      rows_above_025=sum(r["relative_l2"]>0.025 for r in rows),
                      near_zero_elements=sum(r["near_zero_n"] for r in rows),
                      near_zero_peak=max(r["near_zero_peak"] for r in rows),
                      greedy_first_difference=greedy, failed_gates=failures), indent=2))

if args.grade_packed:
    # The owner qualifies positional translation in the separate FP32 grid.
    # Fork/serialization checks with identical history remain mandatory here.
    independent_shift = ("same-backend shift equivariance", "shift with matched cache restoration",
                         "absolute-position snapshot replay")
    unexpected = [f for f in failures if not any(": "+label+" relative=" in f for label in independent_shift)]
    if (unexpected or set(layouts) != {0, 1} or set(shapes) != {1, 7, 16, 31, 32, 33, 63}
            or any(shape["above_025"] for shape in shapes.values()) or greedy != [-1, -1]
            or any(r["relative_l2"] > 0.025 or not r["top1_match"] for r in rows)):
        raise SystemExit("Packed compatibility qualification failed")
