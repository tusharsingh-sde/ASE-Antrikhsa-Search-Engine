import io

import pytest
from PIL import Image


def _make_png_bytes(width: int = 256, height: int = 256, color: tuple[int, int, int] = (40, 110, 75)) -> bytes:
    buf = io.BytesIO()
    with Image.new("RGB", (width, height), color=color) as img:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _assert_security_headers(resp) -> None:
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    _assert_security_headers(resp)
    body = resp.json()
    assert body["status"] == "ok"
    assert body["semantic_engine_ready"] is True
    assert body["structural_engine_ready"] is True
    assert body["gallery_mounted"] is True


def test_stats(client):
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    _assert_security_headers(resp)
    body = resp.json()
    assert body["total_pairs"] == 15999
    assert body["total_images"] == 31998
    assert body["embed_dim"] == 512
    assert body["splits"] == {"train": 12641, "val": 3358}
    assert body["benchmarks"] is not None


def test_samples_and_gallery_serving(client):
    resp = client.get("/api/samples?split=val&count=4")
    assert resp.status_code == 200
    _assert_security_headers(resp)
    data = resp.json()
    assert data["split"] == "val"
    assert data["count"] == 4
    assert len(data["samples"]) == 4

    sample = data["samples"][0]
    assert sample["split"] == "val"
    img_resp = client.get(sample["opt_url"])
    assert img_resp.status_code == 200
    assert img_resp.headers.get("content-type") == "image/png"
    assert len(img_resp.content) > 1000
    _assert_security_headers(img_resp)


def test_search_text(client):
    resp = client.post(
        "/api/search/text",
        json={"query": "river winding through dense forest", "top_k": 3, "split": "val"},
    )
    assert resp.status_code == 200
    _assert_security_headers(resp)
    body = resp.json()
    assert body["engine"] == "semantic_remoteclip"
    assert body["route"] == "TEXT → OPT"
    assert body["total_candidates"] == 3358
    assert len(body["results"]) == 3
    assert all(r["split"] == "val" for r in body["results"])


def test_search_sample_cached_and_live(client):
    samples_resp = client.get("/api/samples?split=val&count=1")
    pair_key = samples_resp.json()["samples"][0]["pair_key"]

    cached = client.post(
        "/api/search/sample",
        params={
            "pair_key": pair_key,
            "query_modality": "SAR",
            "retrieval_mode": "cross_modal",
            "top_k": 5,
            "live_encode": False,
        },
    )
    assert cached.status_code == 200
    _assert_security_headers(cached)
    cached_body = cached.json()
    assert cached_body["engine"] == "structural_dual_convnext"
    assert cached_body["route"] == "SAR → OPT"
    assert cached_body["ground_truth_rank"] is not None
    assert cached_body["latency"]["encode_ms"] < 5.0

    live = client.post(
        "/api/search/sample",
        params={
            "pair_key": pair_key,
            "query_modality": "SAR",
            "retrieval_mode": "cross_modal",
            "top_k": 5,
            "live_encode": True,
        },
    )
    assert live.status_code == 200
    _assert_security_headers(live)
    live_body = live.json()
    assert live_body["ground_truth_rank"] is not None
    assert abs(live_body["ground_truth_rank"] - cached_body["ground_truth_rank"]) <= 5
    assert live_body["latency"]["encode_ms"] > cached_body["latency"]["encode_ms"]


def test_search_image_valid_png(client):
    png_bytes = _make_png_bytes(256, 256)
    resp = client.post(
        "/api/search/image",
        files={"file": ("query_SAR.png", png_bytes, "image/png")},
        data={"query_modality": "SAR", "retrieval_mode": "cross_modal", "top_k": "3"},
    )
    assert resp.status_code == 200
    _assert_security_headers(resp)
    body = resp.json()
    assert body["engine"] == "structural_dual_convnext"
    assert body["route"] == "SAR → OPT"
    assert len(body["results"]) == 3


def test_oversized_upload_rejected(client):
    oversized = b"0" * (5 * 1024 * 1024 + 1024)
    resp = client.post(
        "/api/search/image",
        files={"file": ("huge.png", oversized, "image/png")},
    )
    assert resp.status_code == 413
    _assert_security_headers(resp)


def test_corrupted_fake_image_rejected(client):
    resp = client.post(
        "/api/search/image",
        files={"file": ("evil.png", b"<script>alert(1)</script>", "image/png")},
    )
    assert resp.status_code == 400
    _assert_security_headers(resp)


def test_excessive_image_dimensions_rejected(client):
    tall_png = _make_png_bytes(width=32, height=4100)
    resp = client.post(
        "/api/search/image",
        files={"file": ("tall.png", tall_png, "image/png")},
    )
    assert resp.status_code == 400
    _assert_security_headers(resp)


@pytest.mark.parametrize(
    "path",
    [
        "/gallery/../../backend/app/config.py",
        "/gallery/%2e%2e/%2e%2e/backend/app/config.py",
        "/api/search/sample?pair_key=../../etc/passwd",
    ],
)
def test_path_traversal_returns_404(client, path):
    method = client.post if path.startswith("/api/search/sample") else client.get
    resp = method(path)
    assert resp.status_code == 404
    _assert_security_headers(resp)


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "a" * 301},
        {"query": "dense forest", "top_k": 999},
        {"query": "dense forest", "season": "winter"},
    ],
)
def test_invalid_text_search_payload_returns_422(client, payload):
    resp = client.post("/api/search/text", json=payload)
    assert resp.status_code == 422
    _assert_security_headers(resp)


def test_cors_unauthorized_origin_not_echoed(client):
    resp = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
    assert resp.status_code == 200
    assert "access-control-allow-origin" not in resp.headers
    _assert_security_headers(resp)

    allowed = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert allowed.headers.get("access-control-allow-credentials") != "true"


def test_filtered_gt_rank_respects_subset_and_bounds(client):
    unfiltered_val = client.post(
        "/api/search/sample",
        params={
            "pair_key": "ROIs1970_fall_s1_145_p1",
            "query_modality": "SAR",
            "retrieval_mode": "cross_modal",
            "top_k": 3,
        },
    )
    assert unfiltered_val.status_code == 200
    unfiltered_rank = unfiltered_val.json()["ground_truth_rank"]

    filtered_val = client.post(
        "/api/search/sample",
        params={
            "pair_key": "ROIs1970_fall_s1_145_p1",
            "query_modality": "SAR",
            "retrieval_mode": "cross_modal",
            "top_k": 3,
            "split": "val",
        },
    )
    assert filtered_val.status_code == 200
    val_body = filtered_val.json()
    assert val_body["total_candidates"] == 3358
    assert 1 <= val_body["ground_truth_rank"] <= val_body["total_candidates"]
    assert val_body["ground_truth_rank"] <= unfiltered_rank
    assert all(r["split"] == "val" for r in val_body["results"])

    filtered_summer = client.post(
        "/api/search/sample",
        params={
            "pair_key": "ROIs1868_summer_s1_59_p1000",
            "query_modality": "SAR",
            "retrieval_mode": "cross_modal",
            "top_k": 3,
            "season": "summer",
        },
    )
    assert filtered_summer.status_code == 200
    summer_body = filtered_summer.json()
    assert summer_body["total_candidates"] == 1370
    assert 1 <= summer_body["ground_truth_rank"] <= summer_body["total_candidates"]
    assert all(r["season"] == "summer" for r in summer_body["results"])

    excluded = client.post(
        "/api/search/sample",
        params={
            "pair_key": "ROIs1970_fall_s1_145_p1",
            "query_modality": "SAR",
            "retrieval_mode": "cross_modal",
            "top_k": 3,
            "season": "summer",
        },
    )
    assert excluded.status_code == 200
    excluded_body = excluded.json()
    assert excluded_body["total_candidates"] == 1370
    assert excluded_body["ground_truth_rank"] is None


def test_client_ip_uses_forwarded_header():
    from starlette.requests import Request

    from app.main import _client_ip

    req_fwd = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/health",
            "headers": [(b"x-forwarded-for", b"203.0.113.42, 10.0.0.5")],
            "client": ("10.0.0.1", 12345),
        }
    )
    assert _client_ip(req_fwd) == "203.0.113.42"

    req_blank = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/health",
            "headers": [(b"x-forwarded-for", b"   ")],
            "client": ("198.51.100.9", 12345),
        }
    )
    assert _client_ip(req_blank) == "198.51.100.9"


def test_gallery_base_url_override(client, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "GALLERY_BASE_URL", "https://cdn.example.com/gallery/")
    resp = client.get("/api/samples?split=val&count=1")
    assert resp.status_code == 200
    sample = resp.json()["samples"][0]
    assert sample["sar_url"] == f"https://cdn.example.com/gallery/{sample['sar_file']}"
    assert sample["opt_url"] == f"https://cdn.example.com/gallery/{sample['opt_file']}"
