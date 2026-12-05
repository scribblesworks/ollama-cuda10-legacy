#!/usr/bin/env python3
"""Summarize an isolated runner window without printing prompts or image contents."""
import argparse
import json
import re
import statistics
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("window", type=Path)
parser.add_argument("--require", choices=("native", "native-timed", "native-text", "native-vision", "hybrid", "cpu"))
parser.add_argument("--parity-arm", action="store_true",
                    help="Report raw mismatches separately; require a distinct CPU/CUDA response comparison")
args = parser.parse_args()
root = args.window
log = (root / "server.log").read_text(errors="replace")
responses = sorted(p for p in (root / "responses").glob("warm-*.json") if not p.name.endswith(".error.json"))
meta_path = root / "responses" / "metadata.json"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
issues = [f"{p.name}: request failed" for p in sorted((root / "responses").glob("*.error.json"))]
if "planned_warm_results" in meta:
    planned = set(meta["planned_warm_results"])
    recorded = {p.name for p in responses}
    issues.extend(f"{name}: missing planned response" for name in sorted(planned - recorded))
    issues.extend(f"{name}: unexpected response" for name in sorted(recorded - planned))
cancel_recovered = None
if meta.get("cancel_requested"):
    request = re.search(r"cancel task, id_task = (\d+)", log)
    cancel_recovered = False
    if request:
        released = re.search(r"slot\s+release:.*?task "+request.group(1)+r" \| stop processing", log[request.end():])
        if released:
            after = log[request.end()+released.end():]
            cancel_recovered = bool(re.search(r"slot\s+release:.*?task \d+ \| stop processing", after))
    if not cancel_recovered:
        issues.append("missing cancelled slot release or subsequent completed slot")
raw_mismatches = []
timings = {}
request_stages = {}
first_request = None
planned = meta.get("planned_warm_results", [])
cold_name = planned[0] if meta.get("skip_warmup") and planned else None
for path in responses:
    label = path.stem.split("-", 1)[1]
    case = re.sub(r"^\d+-", "", label)
    row = json.loads(path.read_text())
    if row.get("done") is not True:
        issues.append(f"{path.name}: missing Ollama completion flag")
    if path.name == cold_name:
        first_request = {"case": case, "wall_seconds": round(row["wall_seconds"],3),
                         "load_seconds": row.get("load_duration",0)/1e9}
    else:
        timings.setdefault(case, []).append(round(row["wall_seconds"], 3))
    request_stages.setdefault(case, []).append({
        field: round(row[field] / 1e6, 3) for field in
        ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration")
        if isinstance(row.get(field), int)
    })
    if not row["raw_exact"]:
        raw_mismatches.append(path.name)
        if not args.parity_arm or not row["exact"] or not row["message"]["content"].strip():
            issues.append(f"{path.name}: text mismatch")
if not responses:
    issues.append("no completed measured request")
vision = [float(v) for v in re.findall(r"vision encode time =\s*([\d.]+) ms", log)]
tasks = set(re.findall(r"task (\d+) \| vision encode time", log))
reports = {}
stage_order = []
for stage, values in re.findall(r"Kepler process metrics (vision-start|vision-end|request-end): ([^\n]+)", log):
    records = dict(re.findall(r"(\w+)=(\d+(?:/\d+)?)", values))
    reports.setdefault(stage, []).append(records)
    stage_order.append(stage)
def get_count(row, key):
    return int(row.get(key, "0").split("/")[0])
def transfer_delta(start, end):
    out = {}
    for key in ("H2D", "D2H", "D2D"):
        left = [int(x) for x in start[key].split("/")]
        right = [int(x) for x in end[key].split("/")]
        out[key] = {"calls": right[0]-left[0], "bytes": right[1]-left[1]}
    for key in ("dispatch_ns", "final_fence_ns"):
        out[key] = int(end[key])-int(start[key])
    return out

def op_delta(start, end):
    keys = (k for k in end if k.startswith("host_") or (k.isupper() and k not in ("H2D", "D2H", "D2D")))
    return {k: n for k in keys if (n := get_count(end, k) - get_count(start, k)) != 0}

vision_cuda = []
vision_traffic = []
vision_placement = []
for start, end in zip(reports.get("vision-start", []), reports.get("vision-end", [])):
    vision_traffic.append(transfer_delta(start, end))
    vision_placement.append(op_delta(start, end))
    vision_cuda.append(sum(get_count(end, op) - get_count(start, op)
                           for op in ("MUL_MAT", "FLASH_ATTN_EXT", "IM2COL", "GLU")))
request_end = reports.get("request-end", [])
# These are process counters. Attribute the post-vision tail only for
# serial single-image requests with complete, unambiguous stage triples.
text_tail_ops = []
text_tail_traffic = []
if stage_order == ["vision-start", "vision-end", "request-end"] * len(request_end):
    for end, done in zip(reports.get("vision-end", []), request_end):
        text_tail_ops.append(op_delta(end, done))
        text_tail_traffic.append(transfer_delta(end, done))
vision_images = any(json.loads(p.read_text()).get("image_sha256") for p in responses)
if args.require == "native":
    if not request_end or not get_count(request_end[-1], "MUL_MAT"):
        issues.append("missing successful native projection evidence")
    if vision_images and (not vision_cuda or min(vision_cuda) <= 0):
        issues.append("missing native vision execution between stage markers")
if args.require == "native-text":
    layers = re.findall(r"offloaded (\d+)/(\d+) layers", log)
    if not layers or layers[-1][0] != layers[-1][1] or not int(layers[-1][0]):
        issues.append("incomplete native text-layer placement")
    if not request_end or not all(get_count(request_end[-1], op) for op in ("SET_ROWS", "FLASH_ATTN_EXT", "MUL_MAT", "ROPE")):
        issues.append("missing native KV, attention, projection or rotation evidence")
    if vision_images and (not text_tail_ops or any(not all(row.get(op, 0)>0 for op in
            ("SET_ROWS", "FLASH_ATTN_EXT", "MUL_MAT", "ROPE")) for row in text_tail_ops)):
        issues.append("missing per-request CUDA text computation after vision")
    if request_end and any(k.startswith("host_") and k.endswith("_SET_ROWS") and get_count(request_end[-1], k) for k in request_end[-1]):
        issues.append("host executed a cache row write")
if args.require == "native-vision":
    if not vision_placement or any(not row.get("MUL_MAT") or not row.get("FLASH_ATTN_EXT") or
                                   any(k.startswith("host_") for k in row) for row in vision_placement):
        issues.append("incomplete native vision graph placement")
if args.require == "native-timed" and (not re.search(r"offloaded [1-9]\d*/", log) or not re.search(r"Kepler synchronized native projection graph: MUL_MAT=[1-9]|Kepler device BLAS completed matmul=[1-9]", log)):
    issues.append("missing positive layer placement or verified device projection")
if args.require == "hybrid" and not re.search(r"CUDA10 SGEMM planes=[1-9]", log):
    issues.append("missing successful CUDA bridge operation")
if args.require == "cpu" and (vision_cuda or re.search(r"CUDA10 SGEMM planes=[1-9]|Kepler device graph", log)):
    issues.append("unexpected CUDA execution")
if vision_images and len(tasks) < len(responses) + len(list((root / "responses").glob("warmup-*.json"))):
    issues.append("insufficient distinct image encodes; exclude cache hits from latency comparisons")
vram = [int(x) for x in re.findall(r",\s*(\d+) MiB", (root / "vram.csv").read_text())]
# A name may have supported and unsupported instances (for example CPY with
# different storage types). Report independent counts from one process record.
placement = {}
for key, value in (request_end[-1] if request_end else {}).items():
    reason = "cuda"
    name = key
    for prefix, column in (("host_scheduler_", "cpu_selected"), ("host_unsupported_", "cpu_missing_cuda"),
                           ("host_excluded_", "cpu_cuda_excluded")):
        if key.startswith(prefix):
            reason, name = column, key[len(prefix):]
            break
    if name.isupper() and name not in {"H2D", "D2H", "D2D"}:
        placement.setdefault(name, {})[reason] = int(value)
print(json.dumps({
    "source_prompt_sha256": meta.get("prompt_file_sha256"),
    "request_prompt_sha256": meta.get("request_prompt_sha256"),
    "skip_warmup": meta.get("skip_warmup"),
    "cancel_requested": meta.get("cancel_requested"),
    "cancelled_slot_released_and_reused": cancel_recovered,
    "image": (root / "image").read_text().strip(),
    "raw_mismatches": raw_mismatches,
    "first_request_without_warmup": first_request,
    "warm_seconds": {k: {"samples": v, "median": statistics.median(v), "range": [min(v), max(v)]} for k, v in timings.items()},
    "request_stages_ms": request_stages,
    "vision_ms_including_warmup_and_cancellation": vision,
    "decode_png_ms": [float(x) for x in re.findall(r"image decode: \d+x\d+ ([\d.]+) ms CPU", log)],
    "preprocess_ms": [float(x) for x in re.findall(r"image resize and preprocessing: ([\d.]+) ms (?:CPU|elapsed)", log)],
    "cuda_pixel_resize_calls": log.count("Kepler RGB resampling completed:"),
    "cuda_pixel_normalization_calls": log.count("Kepler RGB conversion and normalization completed:"),
    "sample_cpu_ms": [float(x) for x in re.findall(r"sampling: logits wait [\d.]+ ms, sampler ([\d.]+) ms", log)],
    "native_vision_operations": [sum(n for op, n in row.items() if not op.startswith("host_"))
                                 for row in vision_placement],
    "native_vision_projection_attention_im2col_glu": vision_cuda,
    "vision_buffer_traffic": vision_traffic,
    "vision_placement_counts": vision_placement,
    "post_vision_text_counts": text_tail_ops,
    "operation_counts_last_process_at_request_end": placement,
    "post_vision_text_traffic": text_tail_traffic,
    "request_end_buffers_bytes": [get_count(r, "buffers") for r in request_end],
    "last_cumulative_process_counters": request_end[-1] if request_end else {},
    "sampled_device_peak_mib": max(vram, default=None), "issues": issues
}, indent=2))
raise SystemExit(bool(issues))
