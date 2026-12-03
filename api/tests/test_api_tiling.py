"""Integration tests for Day 17 tiled inference, pixel inspection, and PNG tile routes."""

from fastapi.testclient import TestClient

from api.main import app


def test_tiled_heatmap_inference_vit_and_filtering() -> None:
    with TestClient(app) as client:
        # Full step=5 grid using Hybrid3DCNNViT
        resp = client.get("/api/v1/heatmap?model_type=vit_hybrid&step=5")
        assert resp.status_code == 200
        body = resp.json()
        assert body["modelType"] == "vit_hybrid"
        assert body["modelArchitecture"] == "Hybrid3DCNNViT"
        assert body["inferenceResolutionMeters"] == 50
        assert body["gridShape"] == [41, 41]
        assert len(body["cells"]) == 41 * 41
        assert body["atRiskAcreage"] > 2.0

        # Threshold + Zone B filter isolates hotspot
        filtered = client.get(
            "/api/v1/heatmap?model_type=vit_hybrid&step=5&min_prob=0.65&zone=Zone%20B"
        )
        assert filtered.status_code == 200
        f_cells = filtered.json()["cells"]
        assert len(f_cells) >= 3
        assert all(c["blightProbability"] >= 0.65 for c in f_cells)
        assert all("Zone B" in c["zone"] for c in f_cells)


def test_tiled_heatmap_3dcnn_architecture_switching() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/v1/heatmap?model_type=3dcnn&step=5&min_prob=0.70")
    assert resp.status_code == 200
    body = resp.json()
    assert body["modelType"] == "3dcnn"
    assert body["modelArchitecture"] == "SpatialSpectral3DCNN"
    assert len(body["cells"]) >= 3


def test_pixel_inspect_blight_vs_healthy_and_latlon() -> None:
    with TestClient(app) as client:
        # Known Zone B pre-visual blight epicenter (row=62, col=138)
        blight_resp = client.get("/api/v1/inspect?row=62&col=138&model_type=vit_hybrid")
        assert blight_resp.status_code == 200
        b_data = blight_resp.json()
        assert b_data["zone"] == "Zone B (NE)"
        assert b_data["predictedClass"] == 2
        assert b_data["probabilities"]["blight"] > 0.75
        assert len(b_data["spectralAttention"]) == 16
        assert abs(sum(b_data["spectralAttention"]) - 1.0) < 1e-3
        assert len(b_data["spectrum"]) == 44

        # Healthy Zone A pixel via WGS84 lat/lon query
        healthy_resp = client.get(
            "/api/v1/inspect?lat=36.631&lon=-120.200&model_type=vit_hybrid"
        )
        assert healthy_resp.status_code == 200
        h_data = healthy_resp.json()
        assert h_data["zone"] == "Zone A (NW)"
        assert h_data["predictedClass"] == 1
        assert h_data["probabilities"]["healthy"] > 0.80

        # Missing coordinates returns 400
        bad_resp = client.get("/api/v1/inspect")
        assert bad_resp.status_code == 400


def test_dynamic_risk_png_tile_route() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/v1/tiles/risk.png?model_type=vit_hybrid&step=5")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content[:8] == b"\x89PNG\r\n\x1a\n"
