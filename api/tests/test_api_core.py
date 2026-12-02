"""API integration tests for Day 16 core endpoints."""

from fastapi.testclient import TestClient

from api.main import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["pca_cube_ready"] is True
    assert body["analytics_ready"] is True
    assert "3dcnn" in body["models_loaded"]
    assert "vit_hybrid" in body["models_loaded"]


def test_parcel_metadata_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/v1/parcel")
    assert resp.status_code == 200
    body = resp.json()
    assert body["crs"] == "EPSG:32610"
    assert body["shape"] == [220, 201, 201]
    assert body["total_acres"] == 998.33
    assert body["wavelength_range_nm"] == "400-2500 nm"


def test_models_registry_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["default_model"] == "vit_hybrid"
    by_type = {m["model_type"]: m for m in body["models"]}
    assert set(by_type) == {"3dcnn", "vit_hybrid"}
    assert by_type["3dcnn"]["loaded"] is True
    assert by_type["vit_hybrid"]["loaded"] is True
    assert by_type["vit_hybrid"]["total_parameters"] == 101219


def test_analytics_summary_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/v1/analytics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["spectralCurves"]["sampledCount"] == 44
    assert len(body["quadrantRisk"]) == 4
    assert len(body["degradationTrajectory"]["points"]) == 22
