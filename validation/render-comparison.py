"""Render the verified corpus comparison without embedding model inputs or responses."""
import argparse
import json
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path)
args = parser.parse_args()
rows = json.loads(args.results.read_text())

def values(samples, key):
    return ", ".join(f"{s[key]:.2f}" for s in samples)

print("| Backend | Cue and pixels | Warm wall, seconds | Median | Vision, seconds | Prompt incl. vision, seconds | Decode, seconds | Run peak, MiB |")
print("| --- | --- | --- | ---: | --- | --- | --- | ---: |")
for r in rows:
    s = r["samples"]
    width, height = s[0]["width_height"]
    print(f'| {r["backend"]} | {r["cue"]} {width}×{height} | {values(s,"wall_s")} | {r["median_s"]:.2f} '
          f'| {values(s,"vision_s")} | {values(s,"prompt_including_vision_s")} | {values(s,"decode_s")} '
          f'| {max(x["sampled_run_peak_mib"] for x in s)} |')

print("\nThe separate warmup request included model loading. Across the fresh containers in each arm, warmup wall-time and reported load-time ranges in seconds were as follows.\n")
for backend in ("cpu", "bridge", "native"):
    s = [sample for row in rows if row["backend"] == backend for sample in row["samples"]]
    print(f'- {backend}: warmup {min(x["warmup_wall_s"] for x in s):.2f}–{max(x["warmup_wall_s"] for x in s):.2f}, '
          f'load {min(x["warmup_load_s"] for x in s):.2f}–{max(x["warmup_load_s"] for x in s):.2f}.')

print("\nNative CUDA buffer-boundary traffic and scheduler time below are per warm request, reported as medians. Dispatch time can include waiting. The final fence can wait for earlier asynchronous operations. Keep these intervals separate from request wall time.\n")
print("| Cue | Vision upload/download, MiB | Post-vision upload/download, MiB | Vision dispatch/final fence, s | Post-vision dispatch/final fence, s |")
print("| --- | ---: | ---: | ---: | ---: |")
for r in rows:
    if r["backend"] != "native":
        continue
    parts=[]
    for fields in (("H2D","D2H"),("dispatch_ns","final_fence_ns")):
        for key in ("vision_buffer_traffic","post_vision_text_traffic"):
            records=[s["native_counters"][key] for s in r["samples"]]
            nums=[median(row[f]["bytes"]/1048576 if f in ("H2D","D2H") else row[f]/1e9 for row in records) for f in fields]
            parts.append("/".join(f"{v:.2f}" for v in nums))
    print("| " + " | ".join([r["cue"], *parts]) + " |")
