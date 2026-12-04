"""Integration tests for Day 18 temporal progression routes and offline snapshot export."""

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from api.model_service import get_service
from api.temporal import export_frontend_temporal_snapshots


def test_temporal_snapshots_untreated_expansion() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/v1/temporal/snapshots?scenario=untreated&step=5")
    assert resp.status_code == 200
    body = resp.json()
    assert body["scenario"] == "untreated"
    snaps = body["snapshots"]
    assert len(snaps) == 5
    assert [s["dayOffset"] for s in snaps] == [-21, -14, -7, -3, 0]

    # Pre-visual early passes must have rgbVisible == False, late passes True
    assert snaps[0]["rgbVisible"] is False
    assert snaps[-1]["rgbVisible"] is True

    # Untreated outbreak acreage increases steadily from D-21 to D0
    acres = [s["atRiskAcreage"] for s in snaps]
    assert acres[-1] > acres[0] * 4
    assert all(acres[i] <= acres[i + 1] for i in range(len(acres) - 1))


def test_temporal_snapshots_spot_treated_containment() -> None:
    with TestClient(app) as client:
        untreated_resp = client.get("/api/v1/temporal/snapshots?scenario=untreated&step=5")
        treated_resp = client.get("/api/v1/temporal/snapshots?scenario=spot_treated&step=5")

    assert untreated_resp.status_code == 200
    assert treated_resp.status_code == 200

    u_snaps = untreated_resp.json()["snapshots"]
    t_snaps = treated_resp.json()["snapshots"]

    # By D0, spot-treated scenario dramatically reduces active blight risk vs untreated
    assert t_snaps[-1]["atRiskAcreage"] < u_snaps[-1]["atRiskAcreage"] * 0.25
    assert t_snaps[-1]["maxBlightProbability"] < t_snaps[0]["maxBlightProbability"]


def test_temporal_heatmap_endpoint_and_validation() -> None:
    with TestClient(app) as client:
        d0_resp = client.get("/api/v1/temporal/heatmap?day_offset=0&scenario=untreated&step=5")
        assert d0_resp.status_code == 200
        d0_data = d0_resp.json()
        assert d0_data["dayLabel"] == "D0"
        assert d0_data["rgbVisible"] is True
        assert d0_data["atRiskAcreage"] > 30.0

        # Invalid day offset rejected with 400
        bad_day = client.get("/api/v1/temporal/heatmap?day_offset=-99")
        assert bad_day.status_code == 400

        # Invalid scenario rejected with 422 (FastAPI pattern validation)
        bad_scen = client.get("/api/v1/temporal/heatmap?scenario=invalid")
        assert bad_scen.status_code == 422


def test_export_frontend_temporal_snapshots(tmp_path: Path) -> None:
    svc = get_service()
    base = svc._ensure_tiled_inference(model_type="vit_hybrid", step=5)
    out_file = tmp_path / "temporal.json"
    bundle = export_frontend_temporal_snapshots(base, output_path=out_file)

    assert out_file.exists()
    assert len(bundle["passes"]) == 5
    assert set(bundle["scenarios"]) == {"untreated", "spot_treated"}
    assert bundle["scenarios"]["untreated"]["0"]["atRiskAcreage"] > 30.0
    assert bundle["scenarios"]["spot_treated"]["0"]["atRiskAcreage"] == 0.0
