"""Compare repeated warm requests from isolated, matched production-capture arms."""
import argparse
import base64
import hashlib
import json
import re
import statistics
import struct
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--captures", required=True, type=Path)
for backend in ("cpu", "bridge", "native"):
    p.add_argument("--" + backend, required=True, nargs="+", type=Path)
p.add_argument("--cases", required=True, nargs="+")
p.add_argument("--repeats", required=True, type=int)
args = p.parse_args()
hashes = {}
rows = []
seen = set()
model_context = None
for backend in ("cpu", "bridge", "native"):
    by_case = {case: [] for case in args.cases}
    for root in getattr(args, backend):
        if root.resolve() in seen:
            raise SystemExit("A run was supplied more than once")
        seen.add(root.resolve())
        placement = json.loads(subprocess.run([sys.executable, str(Path(__file__).with_name("read-window.py")), str(root),
                        "--require", {"cpu":"cpu","bridge":"hybrid","native":"native"}[backend]],
                       capture_output=True, check=True).stdout)
        info, = json.loads((root/"placement.json").read_text())
        identity = (info["name"],info["digest"],info["context_length"])
        if not re.fullmatch("[0-9a-f]{64}", info["digest"]) or (model_context and identity != model_context):
            raise SystemExit(f"Model digest or context differs in {root}")
        model_context = identity
        responses = root/"responses"
        meta = json.loads((responses/"metadata.json").read_text())
        if meta["mode"] != "seconv-production" or meta["skip_warmup"]:
            raise SystemExit(f"Missing production capture or warmup in {root}")
        log=(root/"server.log").read_text(errors="replace")
        encodes = [float(x) for x in re.findall(r"vision encode time\s*=\s*([\d.]+) ms",log)]
        measured = sorted(responses.glob("warm-*.json"), key=lambda f:f.stat().st_mtime_ns)
        if {f.name for f in measured} != set(meta["planned_warm_results"]):
            raise SystemExit(f"Incomplete trial plan in {root}")
        warmup=list(responses.glob("warmup-*.json"))
        if len(warmup)!=1 or len(encodes)!=len(measured)+1:
            raise SystemExit(f"Cannot associate image encodes with requests in {root}")
        memory = [int(x) for x in re.findall(r",\s*(\d+) MiB", (root/"vram.csv").read_text())]
        if not memory:
            raise SystemExit(f"Missing memory samples in {root}")
        warmup_data = json.loads(warmup[0].read_text())
        for index, (file, vision) in enumerate(zip(measured,encodes[1:],strict=True), start=1):
            for cue in by_case:
                if file.name in {f"warm-{cue}.json", *(f"warm-{i}-{cue}.json" for i in range(1,args.repeats+1))}:
                    break
            else: raise SystemExit(f"Unexpected case {file.name}")
            j = json.loads(file.read_text())
            png = (args.captures/(cue+".png")).read_bytes()
            if hashlib.sha256(png).hexdigest()!=j["image_sha256"]:
                raise SystemExit(f"Image differs from capture for {cue}")
            captured = json.loads((args.captures / (cue + ".request.json")).read_text())
            captured["model"] = info["name"]
            message, = captured["messages"]
            if (hashlib.sha256(message["content"].encode()).hexdigest() != meta["request_prompt_sha256"]
                    or j["request_prompt_sha256"] != meta["request_prompt_sha256"]
                    or j["think"] is not False or captured["think"] is not False
                    or j["request_options"] != captured["options"]):
                raise SystemExit(f"Prompt or generation settings differ from the capture for {cue}")
            message["images"] = [base64.b64encode(png).decode("ascii")]
            body = json.dumps(captured, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            digest=j["request_body_sha256"]
            if hashlib.sha256(body).hexdigest() != digest:
                raise SystemExit(f"Request differs from the saved Subtitle Edit capture for {cue}")
            if not re.fullmatch("[0-9a-f]{64}",digest) or hashes.setdefault(cue,digest)!=digest:
                raise SystemExit(f"Request body mismatch for {cue}")
            if not j.get("done") or not j.get("raw_exact") or not j["message"]["content"].strip():
                raise SystemExit(f"Incomplete or incorrect OCR in {file}")
            detail = {}
            if backend == "native":
                for key in ("vision_buffer_traffic", "post_vision_text_traffic", "request_end_buffers_bytes",
                            "vision_placement_counts", "post_vision_text_counts"):
                    records = placement[key]
                    if len(records) != len(encodes):
                        raise SystemExit(f"Cannot associate {key} with the request in {file}")
                    detail[key] = records[index]
            by_case[cue].append(dict(evidence=str(root), native_counters=detail,
                source_prompt_sha256=meta["prompt_file_sha256"], final_prompt_sha256=meta["request_prompt_sha256"],
                warmup_wall_s=warmup_data["wall_seconds"], warmup_load_s=warmup_data["load_duration"]/1e9,
                wall_s=j["wall_seconds"], vision_s=vision/1000,
                prompt_including_vision_s=j["prompt_eval_duration"]/1e9, decode_s=j["eval_duration"]/1e9,
                sampled_run_peak_mib=max(memory), image_id=(root/"image").read_text().strip(),
                width_height=struct.unpack(">II", png[16:24])))
    for cue, samples in by_case.items():
        if len(samples)!=args.repeats: raise SystemExit(f"{backend}/{cue}: expected {args.repeats} warm samples")
        rows.append(dict(backend=backend,cue=cue,model_and_context=model_context,request_sha256=hashes[cue],samples=samples,
                         median_s=statistics.median(s["wall_s"] for s in samples)))
print(json.dumps(rows,indent=2))
