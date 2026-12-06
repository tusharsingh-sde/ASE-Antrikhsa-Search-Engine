import json
import urllib.parse
import urllib.request

BASE = "http://127.0.0.1:8000"


def req(path, payload=None, method=None):
    data = json.dumps(payload).encode() if payload is not None else (b"" if method == "POST" else None)
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    r = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(r, timeout=30) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


print("1) /api/health ->", json.loads(req("/api/health")[2]))

stats = json.loads(req("/api/stats")[2])
print(
    "2) /api/stats  ->",
    {k: stats[k] for k in ("total_pairs", "splits", "semantic_engine_ready", "structural_engine_ready")},
)

samples = json.loads(req("/api/samples?split=val&count=3")[2])
first = samples["samples"][0]
print("3) /api/samples ->", len(samples["samples"]), "val samples | first:", first["pair_key"])

txt = json.loads(req("/api/search/text", {"query": "river winding through dense forest", "top_k": 3})[2])
print(
    "4) /api/search/text ->",
    txt["route"],
    "| latency:",
    txt["latency"],
    "| top1:",
    txt["results"][0]["filename"],
    "sim:",
    txt["results"][0]["similarity"],
)

st, ct, body = req(txt["results"][0]["image_url"])
print("5) /gallery static ->", st, ct, f"({len(body)} bytes)")

if stats["structural_engine_ready"]:
    qs = urllib.parse.urlencode(
        {"pair_key": first["pair_key"], "query_modality": "SAR", "retrieval_mode": "cross_modal", "top_k": 5}
    )
    img_res = json.loads(req(f"/api/search/sample?{qs}", method="POST")[2])
    print(
        "6) /api/search/sample ->",
        img_res["route"],
        "| latency:",
        img_res["latency"],
        "| GT rank:",
        img_res["ground_truth_rank"],
        "| top1 sim:",
        img_res["results"][0]["similarity"],
    )
else:
    print("6) /api/search/sample -> skipped (structural engine not ready)")
