"""Check all CPU and CUDA shift trials and summarize synchronized decode latency."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
from collections import Counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("evidence", type=Path)
parser.add_argument("--cost", action="store_true", help="Report the separate untraced cost measurements")
args = parser.parse_args()
failed = False
for backend in ("cpu", "native"):
    medians = []
    for mode in (0, 1):
        expected_backend = "cpu" if backend == "cpu" else "cuda"
        if args.cost:
            path = args.evidence / f"cost-{backend}-{mode}.log"
            records = re.findall(
                rf"^decode-cost backend={expected_backend} fp32_decode={mode} warmup=([01]) tokens=32 milliseconds=(\S+)$",
                path.read_text(), re.MULTILINE,
            )
            if [warmup for warmup, _ in records] != ["1"] + ["0"] * 7:
                raise SystemExit(f"Incomplete untraced cost records in {path}")
            samples = [float(ms) / 32 for _, ms in records[1:]]
            if not all(math.isfinite(value) and value > 0 for value in samples):
                raise SystemExit(f"Invalid decode timing in {path}")
            medians.append(statistics.median(samples))
            print(json.dumps(dict(backend=backend, fp32_decode=mode, untraced_warm_ms_per_token=samples,
                                  median=medians[-1], minimum=min(samples), maximum=max(samples))))
            continue
        path = args.evidence / f"shift-{backend}-{mode}.log"
        text = path.read_text()
        case = None
        results = []
        for line in text.splitlines():
            if line.startswith("shift-case "):
                case = dict(field.split("=") for field in line.split()[1:])
            elif line.startswith("grid "):
                m = re.fullmatch(r"(.*?) max abs (\S+) relative RMS (\S+) reference_l2 .*", line)
                if m is None or case is None:
                    raise SystemExit("Invalid shift record")
                results.append(dict(case=case, operation=m[1], peak_absolute=float(m[2]), relative_l2=float(m[3])))
        if len(results) != 72 or len({tuple(sorted(r["case"].items())) for r in results}) != 24:
            raise SystemExit("Incomplete shift matrix")
        per_case = Counter((tuple(sorted(r["case"].items())), r["operation"]) for r in results)
        operations = {"grid cross-slot absolute restore", "grid original to shifted", "grid matched restore to shifted"}
        if (set(r["operation"] for r in results) != operations or len(per_case) != 72
                or any(r["case"]["fp32_decode"] != str(mode) or r["case"]["backend"] != expected_backend
                       or not all(math.isfinite(r[k]) and r[k] >= 0 for k in ("peak_absolute", "relative_l2"))
                       for r in results)):
            raise SystemExit(f"Invalid shift evidence in {path}")
        samples = [float(v)/32 for v in re.findall(r"warmup=0 tokens=32 milliseconds=(\S+)", text)]
        if len(samples) != 3:
            raise SystemExit("Incomplete decode cost evidence")
        medians.append(statistics.median(samples))
        bad = [r for r in results if r["relative_l2"]>.005]
        if mode:
            failed |= bool(bad)
        print(json.dumps(dict(backend=backend, fp32_decode=mode, comparisons=len(results), above_005=len(bad),
                              worst=max(results,key=lambda r:r["relative_l2"]),
                              max_absolute=max(r["peak_absolute"] for r in results),
                              warm_ms_per_token=samples, median_ms_per_token=medians[-1])))
    print(json.dumps(dict(backend=backend, fp32_to_original_median_latency_ratio=medians[1]/medians[0])))
raise SystemExit(int(failed))
