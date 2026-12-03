from fastapi.testclient import TestClient
from api.main import app

def test_health_and_compare():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

        payload = {
            "age": 35, "sex": "male", "bmi": 27.5,
            "children": 1, "smoker": "no", "region": "southwest"
        }
        comp = client.post("/compare/medical", json=payload)
        assert comp.status_code == 200
        assert len(comp.json()["results"]) > 0
