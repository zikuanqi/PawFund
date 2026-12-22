"""End-to-end tests for the PawFund demo (no real payment or external service)."""

from __future__ import annotations

import io
import json
import re
import sqlite3
import time

import pytest
from PIL import Image

import app.app as appmod
from app.app import create_app


@pytest.fixture()
def client(tmp_path):
    appmod._RATE.clear()
    application = create_app({
        "TESTING": True,
        "DATABASE": str(tmp_path / "test.db"),
        "UPLOAD_FOLDER": str(tmp_path / "uploads"),
        "SECRET_KEY": "test-secret-key",
        "SEED_DEMO": True,
    })
    with application.test_client() as c:
        yield c, tmp_path


def csrf_from_html(text):
    m = re.search(r'<meta name="csrf-token" content="([^"]+)"', text)
    assert m, "csrf meta tag missing"
    return m.group(1)


def make_ready(client):
    with client.session_transaction() as sess:
        sess["action_ready_at"] = 0
        return sess.get("_csrf", "")


def seed_pets():
    path = appmod.DEMO_PATH
    return json.loads(path.read_text(encoding="utf-8"))["pets"]


def test_public_pages_and_health(client):
    c, _ = client
    for path in ["/", "/radar", "/packs", "/allocator", "/about", "/healthz"]:
        r = c.get(path)
        assert r.status_code == 200, (path, r.status_code, r.data[:300])
    assert r.get_json()["ok"] is True
    home = c.get("/")
    assert "PawFund" in home.get_data(as_text=True)
    assert home.headers["Content-Security-Policy"]
    assert home.headers["X-Content-Type-Options"] == "nosniff"
    assert home.headers["X-Frame-Options"] == "DENY"


def test_studio_for_first_pet(client):
    c, _ = client
    pet = seed_pets()[0]
    r = c.get(f"/studio/{pet['id']}")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert pet["name"] in html
    assert "pawtrait-canvas" in html
    assert "GiveWise suggests" in html
    assert "Simulated" in html or "simulated" in html


def test_allocate_api_requires_csrf_and_respects_budget(client):
    c, _ = client
    r = c.post("/api/allocate", json={"budget": 500})
    assert r.status_code == 400
    c.get("/allocator")
    token = make_ready(c)
    r = c.post("/api/allocate", json={"budget": 500}, headers={"X-CSRF-Token": token})
    assert r.status_code == 200
    data = r.get_json()
    assert abs(sum(x["allocated_rm"] for x in data["rows"]) - 500) < 1e-6
    assert abs(sum(x["equal_rm"] for x in data["rows"]) - 500) < 1e-6
    # A monotone budget must not reduce the achievable utility.
    r2 = c.post("/api/allocate", json={"budget": 1000}, headers={"X-CSRF-Token": token})
    assert r2.status_code == 200
    assert r2.get_json()["utility_smart"] >= data["utility_smart"]


def test_pack_join_creates_points(client):
    c, tmp = client
    c.get("/packs")
    token = make_ready(c)
    r = c.post("/packs/join", data={"csrf_token": token, "code": "CAMPUS"}, follow_redirects=True)
    assert r.status_code == 200
    text = r.get_data(as_text=True)
    assert "Campus Paws" in text
    assert "your pack" in text.lower()
    assert "joined" not in text.lower() or "You're in!" in text
    con = sqlite3.connect(tmp / "test.db")
    n = con.execute("SELECT COUNT(*) FROM pack_members").fetchone()[0]
    assert n == 1
    pts = con.execute("SELECT COALESCE(SUM(points),0) FROM events WHERE kind='join_pack'").fetchone()[0]
    assert pts == 5
    con.close()


def test_donation_flow_idempotency_and_validation(client):
    c, tmp = client
    pet = seed_pets()[0]
    r = c.get(f"/studio/{pet['id']}")
    token = csrf_from_html(r.get_data(as_text=True))
    # Immediate POST is blocked by the dwell-time guard.
    r0 = c.post("/donate", data={"csrf_token": token, "pet_id": pet["id"], "amount": "20",
                                 "client_token": "tok-dwell-check"}, follow_redirects=True)
    assert r0.status_code == 200
    assert "Almost there" in r0.get_data(as_text=True) or "give it half a second" in r0.get_data(as_text=True)
    con = sqlite3.connect(tmp / "test.db")
    assert con.execute("SELECT COUNT(*) FROM donations WHERE client_token='tok-dwell-check'").fetchone()[0] == 0
    con.close()
    # Legitimate demo submit.
    c.get(f"/studio/{pet['id']}")
    token = make_ready(c)
    data = {"csrf_token": token, "pet_id": pet["id"], "amount": "20", "client_token": "tok-test-0001"}
    r = c.post("/donate", data=data, follow_redirects=True)
    assert r.status_code == 200
    text = r.get_data(as_text=True)
    assert "Simulated gift recorded" in text
    assert "RM20" in text
    con = sqlite3.connect(tmp / "test.db")
    rows = con.execute("SELECT id,amount_rm,match_amount_rm,kind FROM donations WHERE client_token='tok-test-0001'").fetchall()
    assert len(rows) == 1 and rows[0][1] == 20 and rows[0][3] == "gift"
    assert rows[0][2] >= 0
    # Replaying the same idempotency token must not double-charge.
    c.get(f"/studio/{pet['id']}")
    token = make_ready(c)
    r = c.post("/donate", data=data, follow_redirects=True)
    assert r.status_code == 200
    assert con.execute("SELECT COUNT(*) FROM donations WHERE client_token='tok-test-0001'").fetchone()[0] == 1
    con.close()
    # Invalid amount is rejected server-side.
    c.get(f"/studio/{pet['id']}")
    token = make_ready(c)
    r = c.post("/donate", data={**data, "amount": "15", "client_token": "tok-test-0002"})
    assert r.status_code == 400


def test_premium_unlocks_hd(client):
    c, tmp = client
    pet = seed_pets()[0]
    c.get(f"/studio/{pet['id']}")
    token = make_ready(c)
    r = c.post("/premium", data={"csrf_token": token, "pet_id": pet["id"]}, follow_redirects=True)
    assert r.status_code == 200
    assert "Pawtrait Plus unlocked" in r.get_data(as_text=True)
    r2 = c.get(f"/studio/{pet['id']}")
    text = r2.get_data(as_text=True)
    assert "Download 4K Plus" in text
    con = sqlite3.connect(tmp / "test.db")
    row = con.execute("SELECT amount_rm,kind FROM donations WHERE kind='premium'").fetchone()
    assert row == (12, "premium")
    con.close()


def test_upload_exif_stripping_and_validation(client):
    c, tmp = client
    r = c.get("/")
    token = csrf_from_html(r.get_data(as_text=True))
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), (241, 150, 95)).save(buf, format="JPEG", exif=b"Exif\x00\x00MM\x00*\x00\x00\x00\x08\x00\x00")
    buf.seek(0)
    c.get("/")
    token = make_ready(c)
    r = c.post("/studio/upload", data={
        "csrf_token": token, "name": "Test Pal", "species": "dog", "vibe": "sunbeam",
        "description": "Playful and gentle", "photo": (buf, "pal.jpg"),
    }, content_type="multipart/form-data", follow_redirects=True)
    assert r.status_code == 200, r.data[:500]
    text = r.get_data(as_text=True)
    assert "Test Pal" in text
    assert "Your companion" in text
    files = list((tmp / "uploads").glob("*.jpg"))
    assert len(files) == 1
    with Image.open(files[0]) as im:
        assert im.getexif() == {}
        assert im.size[0] <= 1600 and im.size[1] <= 1600
    # Unsupported bytes should not create another upload.
    c.get("/")
    token = make_ready(c)
    r = c.post("/studio/upload", data={"csrf_token": token, "name": "Bad", "species": "cat",
                                       "photo": (io.BytesIO(b"not an image"), "x.jpg")},
               content_type="multipart/form-data", follow_redirects=True)
    assert r.status_code == 200
    assert "read that image" in r.get_data(as_text=True)
    assert len(list((tmp / "uploads").glob("*.jpg"))) == 1


def test_share_paws_capped_per_day(client):
    c, _ = client
    c.get("/packs")
    token = make_ready(c)
    results = []
    for _ in range(4):
        r = c.post("/api/event", json={"kind": "share"}, headers={"X-CSRF-Token": token})
        assert r.status_code == 200
        results.append(r.get_json())
    assert sum(x["points"] for x in results) == 15
    assert results[-1]["points"] == 0


def test_ask_policy_and_allocator_units():
    from pawfund.allocator import allocate_budget
    from pawfund.giving import AskPolicy

    campaigns = json.loads((appmod.APP_DIR / "data" / "campaigns.json").read_text(encoding="utf-8"))
    out = allocate_budget(500, campaigns)
    assert abs(sum(r["allocated_rm"] for r in out["rows"]) - 500) < 1e-6
    assert out["utility_smart"] >= out["utility_equal"] - 1e-9
    for r in out["rows"]:
        assert r["allocated_rm"] <= r["need_rm"] + 1e-9
    policy = AskPolicy()
    ctx = {"segment": "new", "channel": "direct", "appeal": 0.55, "stay_risk": 0.5,
           "affinity": 0.5, "match_active": True, "streak": 0, "prior_gifts": 0,
           "prior_amount": 0, "is_mobile": 0, "is_weekend": 0}
    rec = policy.recommend(ctx)
    assert rec["recommended_ask"] in (10, 20, 30, 50)
    assert len(rec["alternatives"]) == 4
    assert rec["conversion_probability"] > 0
