"""End-to-end test of the PredictIQ workflow through the HTTP API.

Run:  python -m pytest tests -q      (or)   python tests/test_workflow.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

client = TestClient(app)


def _load(name):
    r = client.post(f"/api/samples/{name}")
    assert r.status_code == 200, r.text
    return r.json()


def _prep(sid, **kw):
    r = client.post(f"/api/sessions/{sid}/preprocess", json=kw)
    assert r.status_code == 200, r.text
    return r.json()


def test_classification_workflow():
    up = _load("customer_purchase.csv")
    sid, prof = up["session_id"], up["profile"]
    assert prof["rows"] == 608 and prof["duplicate_rows"] >= 8 and prof["missing_cells"] > 0
    assert prof["suggested_target"] == "Purchase"

    pre = _prep(sid, target="Purchase")
    assert pre["task"] == "classification" and pre["duplicates_removed"] >= 8
    assert "CustomerID" not in pre["features"]  # identifier dropped automatically
    assert pre["class_names"] == ["No", "Yes"]

    eda = client.get(f"/api/sessions/{sid}/eda").json()
    assert eda["histograms"] and eda["correlation"]["matrix"] and eda["target_distribution"]["values"]

    tr = client.post(f"/api/sessions/{sid}/train", json={"test_size": 0.2, "cv_folds": 3}).json()
    best = [r for r in tr["results"] if r.get("is_best")][0]
    assert best["metrics"]["accuracy"] > 0.6
    assert len([r for r in tr["results"] if "error" not in r]) == 5

    imp = client.get(f"/api/sessions/{sid}/importance").json()
    assert abs(sum(i["percent"] for i in imp["items"]) - 100) < 1e-6

    sch = client.get(f"/api/sessions/{sid}/schema").json()
    values = {f["name"]: f["default"] for f in sch["fields"]}
    pr = client.post(f"/api/sessions/{sid}/predict", json={"values": values}).json()
    assert pr["prediction"] in ("Yes", "No") and abs(sum(p["probability"] for p in pr["probabilities"]) - 1) < 1e-6
    assert pr["explanation"]["items"]

    # blank / unseen values must not crash
    values["Region"] = "Mars"
    values["Age"] = ""
    pr2 = client.post(f"/api/sessions/{sid}/predict", json={"values": values})
    assert pr2.status_code == 200 and "Age" in pr2.json()["imputed_fields"]

    bad = client.post(f"/api/sessions/{sid}/predict", json={"values": {**values, "Salary": "abc"}})
    assert bad.status_code == 400

    csv = client.post(f"/api/sessions/{sid}/predict-csv",
                      files={"file": ("new.csv", open(Path(__file__).parent.parent / "sample_data" / "customer_purchase.csv", "rb"))})
    assert csv.status_code == 200 and "predicted_Purchase" in csv.text.splitlines()[0]
    assert client.get(f"/api/sessions/{sid}/model").status_code == 200


def test_regression_workflow():
    sid = _load("sales_forecast.csv")["session_id"]
    pre = _prep(sid, target="WeeklySales", numeric_missing="mean", outliers="clip")
    assert pre["task"] == "regression"
    tr = client.post(f"/api/sessions/{sid}/train", json={"models": ["linear_regression", "random_forest"]}).json()
    best = [r for r in tr["results"] if r.get("is_best")][0]
    assert best["metrics"]["r2"] > 0.8  # the demo data is strongly linear
    sch = client.get(f"/api/sessions/{sid}/schema").json()
    pr = client.post(f"/api/sessions/{sid}/predict",
                     json={"values": {f["name"]: f["default"] for f in sch["fields"]}}).json()
    assert isinstance(pr["prediction"], float) and pr["typical_error"] > 0


def test_user_errors_are_clean():
    assert client.post("/api/upload", files={"file": ("x.csv", b"")}).status_code == 400
    assert client.post("/api/upload", files={"file": ("x.csv", b"a\n1\n2\n")}).status_code == 400
    assert client.post("/api/upload", files={"file": ("x.pdf", b"a,b\n1,2\n")}).status_code == 400
    assert client.get("/api/sessions/nope/eda").status_code == 404
    sid = _load("customer_purchase.csv")["session_id"]
    assert client.post(f"/api/sessions/{sid}/train", json={}).status_code == 400  # not preprocessed
    assert client.post(f"/api/sessions/{sid}/preprocess", json={"target": "Nope"}).status_code == 400


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
