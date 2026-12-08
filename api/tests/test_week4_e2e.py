"""Full-stack Week 4 end-to-end integration test across ML, FastAPI, and Frontend payloads."""

import json

from fastapi.testclient import TestClient

from api.main import app
from api.temporal import FRONTEND_TEMPORAL_SNAPSHOTS_PATH
from src.config import DEFAULT_ANALYTICS_PAYLOAD_PATH, FRONTEND_ANALYTICS_PAYLOAD_PATH


def test_full_week4_capstone_end_to_end() -> None:
    with TestClient(app) as client:
        # 1. Health check confirms models, PCA cube, and analytics are ready
        health = client.get("/health")
        assert health.status_code == 200
        h_body = health.json()
        assert h_body["status"] == "ok"
        assert set(h_body["models_loaded"]) >= {"3dcnn", "vit_hybrid"}
        assert h_body["pca_cube_ready"] is True
        assert h_body["analytics_ready"] is True

        # 2. Parcel geospatial parity
        parcel = client.get("/api/v1/parcel")
        assert parcel.status_code == 200
        p_body = parcel.json()
        assert p_body["crs"] == "EPSG:32610"
        assert p_body["total_acres"] == 998.33
        assert p_body["shape"] == [220, 201, 201]

        # 3. Live batched tiled inference for both Hybrid ViT and 3D-CNN
        for model_type in ("vit_hybrid", "3dcnn"):
            hm = client.get(f"/api/v1/heatmap?model_type={model_type}&step=5&min_prob=0.65")
            assert hm.status_code == 200
            hm_data = hm.json()
            assert hm_data["modelType"] == model_type
            assert len(hm_data["cells"]) >= 3
            assert any("Zone B" in c["zone"] for c in hm_data["cells"])

        # 4. Pixel-level telemetry + ViT attention inspection on Zone B epicenter
        inspect = client.get("/api/v1/inspect?row=62&col=138&model_type=vit_hybrid")
        assert inspect.status_code == 200
        insp_data = inspect.json()
        assert insp_data["predictedClass"] == 2
        assert insp_data["probabilities"]["blight"] > 0.75
        assert len(insp_data["spectralAttention"]) == 16
        assert len(insp_data["spectrum"]) == 44

        # 5. Dynamic RGBA PNG risk raster tile
        tile = client.get("/api/v1/tiles/risk.png?model_type=vit_hybrid&step=5")
        assert tile.status_code == 200
        assert tile.headers["content-type"] == "image/png"
        assert tile.content[:8] == b"\x89PNG\r\n\x1a\n"

        # 6. Temporal progression (D-21 -> D0) untreated vs spot-treated parity
        u_snaps = client.get("/api/v1/temporal/snapshots?scenario=untreated&step=5").json()["snapshots"]
        t_snaps = client.get("/api/v1/temporal/snapshots?scenario=spot_treated&step=5").json()["snapshots"]
        assert len(u_snaps) == 5 and len(t_snaps) == 5
        assert u_snaps[-1]["atRiskAcreage"] > u_snaps[0]["atRiskAcreage"] * 4
        assert t_snaps[-1]["atRiskAcreage"] < u_snaps[-1]["atRiskAcreage"] * 0.25

        # 7. API analytics payload matches synced frontend JSON bundle
        api_analytics = client.get("/api/v1/analytics").json()
        backend_analytics = json.loads(DEFAULT_ANALYTICS_PAYLOAD_PATH.read_text())
        frontend_analytics = json.loads(FRONTEND_ANALYTICS_PAYLOAD_PATH.read_text())
        assert api_analytics == backend_analytics == frontend_analytics

    # 8. Offline temporal snapshot bundle present and well-formed for standalone frontend
    assert FRONTEND_TEMPORAL_SNAPSHOTS_PATH.exists()
    temporal_bundle = json.loads(FRONTEND_TEMPORAL_SNAPSHOTS_PATH.read_text())
    assert set(temporal_bundle["scenarios"]) == {"untreated", "spot_treated"}
    assert len(temporal_bundle["passes"]) == 5
