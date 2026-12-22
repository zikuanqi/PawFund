"""PawFund — the working demo application for PetFinder.my AI Fur Good.

Run locally:
    python app/app.py

Design constraints:
  * no paid APIs, no outbound calls at request time;
  * SQLite is the only state store (deploy with a persistent disk or accept reset);
  * uploads are validated, stripped of EXIF and stored outside the repo data;
  * every payment path is a clearly labelled simulation in this hackathon build.
"""

from __future__ import annotations

import hmac
import html
import io
import json
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

from flask import (
    Flask, abort, flash, g, jsonify, redirect, render_template, request,
    send_from_directory, session, url_for,
)
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pawfund.allocator import allocate_budget  # noqa: E402
from pawfund.paths import MODELS, REPORTS  # noqa: E402
from pawfund.personality import clean_text, traits_from_text  # noqa: E402

DEMO_PATH = APP_DIR / "data" / "demo_pets.json"
PHOTO_TIPS = {
    "high": "Ready for the spotlight: lead with this photo and share the card far and wide.",
    "mid": "A bright, face-on close-up with the eyes in sharp focus could lift this photo further.",
    "low": "Soft daylight, a closer crop and fewer distractions can help this photo glow.",
}
ALLOWED_ASKS = (10, 20, 30, 50)
PREMIUM_PRICE_RM = 12
MEAL_COST_RM = 3.5
DEMO_SESSION_CAP_RM = 500
MAX_UPLOAD_BYTES = 8 * 1024 * 1024

_RATE_LOCK = threading.Lock()
_RATE: dict[tuple[str, str], deque] = defaultdict(deque)
_MODEL_LOCK = threading.Lock()
_ASK_POLICY = None
_APPEAL = None
_MODEL_ERROR = None


def _json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_demo_pets() -> list[dict]:
    return _json(DEMO_PATH, []).get("pets", [])


def get_appeal_predictor():
    global _APPEAL, _MODEL_ERROR
    if _APPEAL is None:
        with _MODEL_LOCK:
            if _APPEAL is None:
                try:
                    from pawfund.appeal import AppealPredictor
                    _APPEAL = AppealPredictor()
                except Exception as e:  # pragma: no cover - surfaced in /healthz
                    _MODEL_ERROR = f"appeal model: {e}"
                    raise
    return _APPEAL


def get_ask_policy():
    global _ASK_POLICY, _MODEL_ERROR
    if _ASK_POLICY is None:
        with _MODEL_LOCK:
            if _ASK_POLICY is None:
                try:
                    from pawfund.giving import AskPolicy
                    _ASK_POLICY = AskPolicy()
                except Exception as e:  # pragma: no cover
                    _MODEL_ERROR = f"giving model: {e}"
                    raise
    return _ASK_POLICY


def get_secret_key() -> str:
    env = os.environ.get("PAWFUND_SECRET_KEY")
    if env:
        return env
    path = APP_DIR / ".secret_key"
    if not path.exists():
        path.write_text(secrets.token_hex(32), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        db = sqlite3.connect(current_config("DATABASE"), timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        g.db = db
    return g.db


def current_config(key: str):
    from flask import current_app
    return current_app.config[key]


def init_db():
    db = get_db()
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY, display_name TEXT, created_at REAL, visits INTEGER DEFAULT 1,
            streak INTEGER DEFAULT 0, last_visit TEXT, pref TEXT DEFAULT 'both'
        );
        CREATE TABLE IF NOT EXISTS packs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
            emblem TEXT DEFAULT '🐾', base_points INTEGER DEFAULT 0, created_at REAL
        );
        CREATE TABLE IF NOT EXISTS pack_members (
            pack_id INTEGER NOT NULL, user_id TEXT NOT NULL, joined_at REAL,
            PRIMARY KEY (pack_id, user_id), FOREIGN KEY(pack_id) REFERENCES packs(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, pack_id INTEGER,
            kind TEXT NOT NULL, points INTEGER NOT NULL, dedupe_key TEXT UNIQUE, meta TEXT, created_at REAL
        );
        CREATE TABLE IF NOT EXISTS donations (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, pet_id TEXT NOT NULL, kind TEXT NOT NULL,
            amount_rm INTEGER NOT NULL, match_amount_rm INTEGER DEFAULT 0, sponsor TEXT,
            status TEXT DEFAULT 'simulated', client_token TEXT UNIQUE, created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS uploads (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT,
            payload TEXT NOT NULL, created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sponsors (
            name TEXT PRIMARY KEY, pool_total_rm INTEGER NOT NULL, per_gift_cap_rm INTEGER NOT NULL,
            active INTEGER DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
        CREATE INDEX IF NOT EXISTS idx_events_user ON events(user_id);
        CREATE INDEX IF NOT EXISTS idx_events_pack ON events(pack_id);
        CREATE INDEX IF NOT EXISTS idx_donations_user ON donations(user_id);
        """
    )
    db.commit()


def seed_database(seed_demo=True):
    db = get_db()
    if db.execute("SELECT COUNT(*) FROM sponsors").fetchone()[0] == 0:
        db.executemany(
            "INSERT INTO sponsors(name,pool_total_rm,per_gift_cap_rm,active) VALUES(?,?,?,1)",
            [("Kopi & Kin Café", 750, 25), ("The Good Boy Bakery", 400, 20)],
        )
    if db.execute("SELECT COUNT(*) FROM packs").fetchone()[0] == 0:
        db.executemany(
            "INSERT INTO packs(code,name,emblem,base_points,created_at) VALUES(?,?,?,?,?)",
            [
                ("CAMPUS", "Campus Paws", "🎓", 620, time.time()),
                ("KOPI", "Kopi Club", "☕", 510, time.time()),
                ("PAWJAM", "Pawjammers", "🎸", 430, time.time()),
                ("STUDIO", "Studio Pals", "🎨", 360, time.time()),
            ],
        )
    if seed_demo and not db.execute("SELECT value FROM settings WHERE key='seeded_demo'").fetchone():
        pets = load_demo_pets()
        if pets:
            rng = __import__("random").Random(11)
            amounts = [10, 20, 30, 50]
            seed_rows = []
            n = 0
            for p in pets[:8]:
                for j in range(2):
                    amt = rng.choice(amounts)
                    n += 1
                    seed_rows.append((
                        f"seed_{n:03d}", "seed_community", p["id"], "gift", amt, 0, None,
                        "simulated", f"seed-token-{n}", time.time() - (n * 1800),
                    ))
            db.executemany(
                "INSERT OR IGNORE INTO donations(id,user_id,pet_id,kind,amount_rm,match_amount_rm,sponsor,status,client_token,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)", seed_rows,
            )
        db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES('seeded_demo','1')")
    db.commit()


def _new_user(db, uid: str):
    db.execute(
        "INSERT OR IGNORE INTO users(id,display_name,created_at,visits,streak,last_visit,pref) VALUES(?,?,?,?,?,?,?)",
        (uid, None, time.time(), 0, 0, None, "both"),
    )
    db.commit()


def ensure_user():
    uid = session.get("uid")
    if not uid:
        uid = uuid.uuid4().hex
        session["uid"] = uid
    db = get_db()
    _new_user(db, uid)
    g.uid = uid


def touch_visit():
    """Count one visit per HTML page per day and maintain a simple daily streak."""
    if request.method != "GET" or request.path.startswith("/api/") or request.path.startswith("/media/"):
        return
    db = get_db()
    u = db.execute("SELECT * FROM users WHERE id=?", (g.uid,)).fetchone()
    if not u:
        return
    today = date.today()
    if u["last_visit"] == today.isoformat():
        return
    yesterday = (today - timedelta(days=1)).isoformat()
    streak = (u["streak"] or 0) + 1 if u["last_visit"] == yesterday else 1
    db.execute(
        "UPDATE users SET visits=COALESCE(visits,0)+1, streak=?, last_visit=? WHERE id=?",
        (streak, today.isoformat(), g.uid),
    )
    db.commit()


def get_csrf() -> str:
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_urlsafe(24)
    return session["_csrf"]


def rate_limit(bucket: str, limit: int, window: int):
    now = time.monotonic()
    key = (f"{g.get('uid', 'anon')}:{bucket}", request.remote_addr or "unknown")
    with _RATE_LOCK:
        q = _RATE[key]
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            abort(429, description="Too many requests. Please take a short pause and try again.")
        q.append(now)


def user():
    return get_db().execute("SELECT * FROM users WHERE id=?", (g.uid,)).fetchone()


def user_pack():
    return get_db().execute(
        "SELECT p.* FROM packs p JOIN pack_members m ON m.pack_id=p.id WHERE m.user_id=?",
        (g.uid,),
    ).fetchone()


def get_sponsor():
    db = get_db()
    rows = db.execute("SELECT * FROM sponsors WHERE active=1 ORDER BY rowid").fetchall()
    for s in rows:
        used = db.execute(
            "SELECT COALESCE(SUM(match_amount_rm),0) FROM donations WHERE sponsor=? AND status='simulated'",
            (s["name"],),
        ).fetchone()[0]
        remaining = int(s["pool_total_rm"]) - int(used)
        if remaining > 0:
            return {"name": s["name"], "pool_total_rm": s["pool_total_rm"], "per_gift_cap_rm": s["per_gift_cap_rm"],
                    "used_rm": int(used), "remaining_rm": remaining}
    return None


def award(user_id: str, kind: str, points: int, dedupe_key: str | None = None, meta: dict | None = None):
    db = get_db()
    pid_row = db.execute("SELECT pack_id FROM pack_members WHERE user_id=?", (user_id,)).fetchone()
    pack_id = pid_row["pack_id"] if pid_row else None
    cur = db.execute(
        "INSERT OR IGNORE INTO events(user_id,pack_id,kind,points,dedupe_key,meta,created_at) VALUES(?,?,?,?,?,?,?)",
        (user_id, pack_id, kind, int(points), dedupe_key, json.dumps(meta or {}), time.time()),
    )
    db.commit()
    return cur.rowcount > 0


def award_once_today(user_id: str, kind: str, points: int, key: str, meta: dict | None = None):
    return award(user_id, kind, points, f"{key}:{date.today().isoformat()}", meta)


def user_points(user_id: str) -> int:
    return int(get_db().execute(
        "SELECT COALESCE(SUM(points),0) FROM events WHERE user_id=?", (user_id,)
    ).fetchone()[0])


def leaderboard(limit=20):
    rows = get_db().execute(
        """
        SELECT p.id, p.code, p.name, p.emblem, p.base_points,
               p.base_points + COALESCE(SUM(e.points), 0) AS points,
               (SELECT COUNT(*) FROM pack_members m WHERE m.pack_id=p.id) AS member_count
        FROM packs p LEFT JOIN events e ON e.pack_id=p.id
        GROUP BY p.id ORDER BY points DESC, p.id ASC LIMIT ?
        """, (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_pet(pet_id: str) -> dict | None:
    for p in load_demo_pets():
        if p["id"] == pet_id:
            return p
    row = get_db().execute("SELECT payload FROM uploads WHERE id=?", (pet_id,)).fetchone()
    if row:
        try:
            return json.loads(row["payload"])
        except Exception:
            return None
    return None


def donation_stats():
    db = get_db()
    r = db.execute(
        "SELECT COALESCE(SUM(amount_rm + match_amount_rm),0) AS total, COUNT(*) AS gifts, "
        "COALESCE(SUM(CASE WHEN kind='premium' THEN 1 ELSE 0 END),0) AS plus "
        "FROM donations WHERE status='simulated'"
    ).fetchone()
    return {k: int(r[k] or 0) for k in r.keys()}


def pet_raised(pet_id: str) -> int:
    r = get_db().execute(
        "SELECT COALESCE(SUM(amount_rm + match_amount_rm),0) FROM donations WHERE pet_id=? AND status='simulated' AND kind='gift'",
        (pet_id,),
    ).fetchone()
    return int(r[0] or 0)


def meal_count(rm: float) -> int:
    return max(0, int(round(float(rm) / MEAL_COST_RM)))


def build_giving_context(pet: dict, is_own: bool = False) -> dict:
    u = user()
    db = get_db()
    gift_count = db.execute(
        "SELECT COUNT(*) FROM donations WHERE user_id=? AND kind='gift' AND status='simulated'", (g.uid,)
    ).fetchone()[0]
    premium_count = db.execute(
        "SELECT COUNT(*) FROM donations WHERE user_id=? AND kind='premium' AND status='simulated'", (g.uid,)
    ).fetchone()[0]
    avg_amount = db.execute(
        "SELECT COALESCE(AVG(amount_rm),0) FROM donations WHERE user_id=? AND kind='gift' AND status='simulated'", (g.uid,)
    ).fetchone()[0]
    if premium_count:
        segment = "gift_buyer"
    elif gift_count:
        segment = "returning"
    elif session.get("made_pawtrait"):
        segment = "pet_parent"
    else:
        segment = "new"
    pref = (u["pref"] if u else None) or "both"
    species = pet.get("species", "dog")
    if is_own:
        affinity = 0.72
    elif pref in ("both", "", None) or pref == species:
        affinity = 0.62
    else:
        affinity = 0.46
    sponsor = get_sponsor()
    channel = session.get("channel", "direct")
    if channel not in ("direct", "shared", "pack", "email"):
        channel = "direct"
    ua = request.headers.get("User-Agent", "")
    return {
        "segment": segment,
        "channel": channel,
        "appeal": float(pet.get("appeal", 50.0)) / 100.0,
        "stay_risk": float(pet.get("stay_risk", 0.5)),
        "affinity": float(max(0, min(1, affinity))),
        "match_active": sponsor is not None,
        "streak": int(u["streak"] or 0) if u else 0,
        "prior_gifts": int(gift_count),
        "prior_amount": float(avg_amount or 0),
        "is_mobile": int("Mobile" in ua or "Android" in ua or "iPhone" in ua),
        "is_weekend": int(date.today().weekday() >= 5),
    }


def hero_pet_photo(pet: dict) -> str:
    if pet.get("is_own"):
        return url_for("uploaded_media", filename=Path(pet["photo"]).name)
    return url_for("static", filename=pet["photo"])


def personalise_pet(base: dict, user_desc: str, vibe: str | None = None) -> dict:
    p = dict(base)
    pers = traits_from_text(user_desc, p.get("species", "dog"), vibe=vibe)
    p.update(pers)
    if not p.get("tagline"):
        p["tagline"] = "A little personality with a lot of heart."
    return p


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, static_folder=str(APP_DIR / "static"), template_folder=str(APP_DIR / "templates"))
    app.config.update(
        SECRET_KEY=get_secret_key(),
        DATABASE=os.environ.get("PAWFUND_DB", str(APP_DIR / "data" / "pawfund.db")),
        UPLOAD_FOLDER=os.environ.get("PAWFUND_UPLOADS", str(APP_DIR / "static" / "uploads")),
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
        DEMO_MODE=True,
        SEND_FILE_MAX_AGE_DEFAULT=3600,
    )
    if test_config:
        app.config.update(test_config)
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)

    @app.before_request
    def _before():
        ensure_user()
        # Reset rate-limit state per-process is intentional; for multi-worker
        # deployments put this in Redis or the edge proxy.
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            token = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token") or ""
            good = session.get("_csrf", "")
            if not good or not token or not hmac.compare_digest(str(token), str(good)):
                abort(400, description="Missing or expired form token. Refresh and try again.")
            if request.path == "/studio/upload":
                rate_limit("upload", 8, 600)
            elif request.path in ("/donate", "/premium"):
                rate_limit("payment", 18, 60)
        if request.method == "GET" and not request.path.startswith(("/api/", "/media/", "/static/")):
            session["action_ready_at"] = time.time() + 0.35
            touch_visit()
        # Optional referral/channel signal used by GiveWise (never inferred from scraping).
        ref = request.args.get("ref")
        if ref in ("direct", "shared", "pack", "email"):
            session["channel"] = ref
        if request.args.get("for") in ("dogs", "cats", "both"):
            get_db().execute("UPDATE users SET pref=? WHERE id=?", (
                {"dogs": "dog", "cats": "cat", "both": "both"}[request.args["for"]], g.uid,
            ))
            get_db().commit()

    @app.teardown_appcontext
    def _close_db(exc):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    @app.context_processor
    def _inject():
        return {
            "csrf_token": get_csrf(),
            "photo_url": hero_pet_photo,
            "meal_count": meal_count,
            "current_year": datetime.now().year,
            "demo_mode": current_config("DEMO_MODE"),
            "new_token": lambda: uuid.uuid4().hex,
        }

    @app.after_request
    def _headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        resp.headers["X-Robots-Tag"] = "noindex, nofollow"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        )
        if request.path.startswith("/api/") or request.path == "/healthz":
            resp.headers["Cache-Control"] = "no-store"
        return resp

    with app.app_context():
        init_db()
        seed_database(seed_demo=app.config.get("SEED_DEMO", True))

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        pets = load_demo_pets()
        hero = pets[:4]
        stats = donation_stats()
        metrics = _json(REPORTS / "making_metrics_for_site.json", {})
        return render_template(
            "index.html", active="home", pets=hero, all_pets=pets, stats=stats,
            total_raised=stats["total"], total_gifts=stats["gifts"],
            qwk=metrics.get("qwk"), appeal_rmse=metrics.get("appeal_rmse"),
            sponsor=get_sponsor(), leaderboard=leaderboard(4), pack=user_pack(),
            ask_grid=ALLOWED_ASKS, premium_price=PREMIUM_PRICE_RM, meal_cost=MEAL_COST_RM,
        )

    @app.get("/studio")
    def studio_empty():
        return redirect(url_for("index") + "#studio")

    @app.get("/studio/<pet_id>")
    def studio(pet_id):
        pet = get_pet(pet_id)
        if not pet:
            abort(404)
        style = request.args.get("style", pet.get("style", "sunbeam"))
        if style not in ("sunbeam", "mint", "lilac", "ink"):
            style = "sunbeam"
        session["made_pawtrait"] = True
        owned = bool(pet.get("is_own"))
        # 10 Paw points once per pet per day for making a card (and count it if
        # the user joins a pack later today).
        award_once_today(g.uid, "pawtrait_create", 10, f"create:{g.uid}:{pet_id}", {"pet_id": pet_id})
        ctx = build_giving_context(pet, is_own=owned)
        try:
            ask = get_ask_policy().recommend(ctx)
        except Exception as e:
            ask = {"recommended_ask": 20, "alternatives": [{"ask": a, "expected_revenue": 0} for a in ALLOWED_ASKS],
                   "model_error": str(e)[:200]}
        sponsor = get_sponsor()
        plus_done = get_db().execute(
            "SELECT 1 FROM donations WHERE user_id=? AND pet_id=? AND kind='premium' AND status='simulated' LIMIT 1",
            (g.uid, pet_id),
        ).fetchone() is not None
        plus_receipt = None
        if plus_done:
            rr = get_db().execute(
                "SELECT id FROM donations WHERE user_id=? AND pet_id=? AND kind='premium' ORDER BY created_at DESC LIMIT 1",
                (g.uid, pet_id),
            ).fetchone()
            plus_receipt = rr["id"] if rr else None
        raised = pet_raised(pet_id)
        others = [p for p in load_demo_pets() if p["id"] != pet_id]
        others.sort(key=lambda p: abs(float(p.get("appeal", 0)) - float(pet.get("appeal", 50))))
        return render_template(
            "studio.html", active="studio", pet=pet, style=style, is_own=owned, ask=ask,
            ask_grid=ALLOWED_ASKS, sponsor=sponsor, plus_done=plus_done, plus_receipt=plus_receipt,
            raised=raised, others=others[:3], points=user_points(g.uid), pack=user_pack(),
            premium_price=PREMIUM_PRICE_RM, meal_cost=MEAL_COST_RM,
            paw_json={
                "name": pet.get("name", "Your pet"), "species": pet.get("species", "dog"),
                "photo": hero_pet_photo(pet), "style": style, "traits": pet.get("traits", []),
                "archetype": pet.get("archetype", "The One and Only"), "serial": pet.get("serial", "PF-0000"),
                "appeal": pet.get("appeal", 50), "plus": plus_done,
                "tagline": pet.get("tagline", "A little personality with a lot of heart."),
                "is_own": owned,
            },
        )

    @app.post("/studio/upload")
    def upload():
        if request.form.get("website"):
            abort(400, description="The form could not be verified.")
        if time.time() < float(session.get("action_ready_at", 0)):
            flash("Take a breath, then try again — we block instant automated submissions.", "error")
            return redirect(url_for("index"))
        file = request.files.get("photo")
        if not file or not file.filename:
            flash("Please choose a photo of your pet first.", "error")
            return redirect(url_for("index") + "#studio")
        name = clean_text(request.form.get("name", ""), 24) or "Your pet"
        species = request.form.get("species", "dog")
        if species not in ("dog", "cat", "other"):
            species = "other"
        vibe = request.form.get("vibe", "sunbeam")
        if vibe not in ("sunbeam", "cuddle", "gentle", "explorer"):
            vibe = "sunbeam"
        desc = clean_text(request.form.get("description", ""), 160)
        raw = file.read(MAX_UPLOAD_BYTES + 1)
        if not raw:
            flash("That file is empty. Please choose a JPEG, PNG or WebP photo.", "error")
            return redirect(url_for("index") + "#studio")
        if len(raw) > MAX_UPLOAD_BYTES:
            flash("That photo is larger than 8 MB. Please pick a smaller one.", "error")
            return redirect(url_for("index") + "#studio")
        try:
            with Image.open(io.BytesIO(raw)) as test:
                test.verify()
            with Image.open(io.BytesIO(raw)) as src:
                if src.format not in ("JPEG", "PNG", "WEBP"):
                    raise UnidentifiedImageError("unsupported format")
                if min(src.size) < 160:
                    flash("Please use a photo at least 160 × 160 pixels.", "error")
                    return redirect(url_for("index") + "#studio")
                if max(src.size) > 9000:
                    raise UnidentifiedImageError("image too large")
                im = ImageOps.exif_transpose(src).convert("RGB")
                im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                clean = io.BytesIO()
                im.save(clean, format="JPEG", quality=90, optimize=True)
                clean_bytes = clean.getvalue()
        except Exception:
            flash("We couldn't read that image. Please upload a normal JPEG, PNG or WebP photo.", "error")
            return redirect(url_for("index") + "#studio")
        import hashlib
        digest = hashlib.sha256(clean_bytes).hexdigest()
        db = get_db()
        dup = db.execute(
            "SELECT id,payload FROM uploads WHERE user_id=? AND sha256=? ORDER BY created_at DESC LIMIT 1",
            (g.uid, digest),
        ).fetchone()
        if dup:
            pet_id = dup["id"]
            flash("We spotted that photo already — here is your saved Pawtrait instead.", "info")
            return redirect(url_for("studio", pet_id=pet_id))
        pet_id = "up_" + uuid.uuid4().hex[:12]
        filename = pet_id + ".jpg"
        dest = Path(current_config("UPLOAD_FOLDER")) / filename
        dest.write_bytes(clean_bytes)
        try:
            scored = get_appeal_predictor().predict_image(Image.open(io.BytesIO(clean_bytes)).convert("RGB"))
            appeal = float(scored["appeal"])
            band, tip = scored["appeal_band"], scored["photo_tip"]
        except Exception as e:
            # A safe, transparent fallback keeps the demo usable; the health
            # endpoint flags a missing model so the operator can repair it.
            appeal, band, tip = 50.0, "Awaiting model", "Our photo model is warming up — please try again shortly."
        base = {
            "id": pet_id, "name": name, "species": species, "is_own": True,
            "photo": "/media/uploads/" + filename, "appeal": round(appeal, 1),
            "appeal_band": band, "photo_tip": tip, "description": desc or "A beloved pet with a story worth sharing.",
            "breed": "Your pet", "age_label": "Beloved companion", "sex": "", "stay_risk": 0.5,
            "campaign_title": "A Pawtrait for " + name,
            "style": "sunbeam",
        }
        pet = personalise_pet(base, desc, vibe)
        payload = json.dumps(pet, ensure_ascii=False)
        db.execute(
            "INSERT INTO uploads(id,user_id,path,sha256,payload,created_at) VALUES(?,?,?,?,?,?)",
            (pet_id, g.uid, filename, digest, payload, time.time()),
        )
        db.commit()
        session["made_pawtrait"] = True
        award_once_today(g.uid, "pawtrait_create", 10, f"create:{g.uid}:{pet_id}", {"pet_id": pet_id})
        flash(f"Your Pawtrait is ready! Photo appeal: {round(appeal)} / 100.", "success")
        return redirect(url_for("studio", pet_id=pet_id))

    @app.post("/donate")
    def donate():
        if request.form.get("website"):
            abort(400, description="The form could not be verified.")
        if time.time() < float(session.get("action_ready_at", 0)):
            flash("Almost there — give it half a second and press the button again.", "error")
            return redirect(request.referrer or url_for("index"))
        try:
            amount = int(request.form.get("amount", "0"))
        except ValueError:
            abort(400)
        if amount not in ALLOWED_ASKS:
            abort(400, description="That gift amount is not allowed in the demo.")
        pet_id = str(request.form.get("pet_id", ""))
        pet = get_pet(pet_id)
        if not pet:
            abort(404)
        token = str(request.form.get("client_token", ""))[:64]
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", token):
            token = uuid.uuid4().hex
        db = get_db()
        existing = db.execute("SELECT id FROM donations WHERE client_token=?", (token,)).fetchone()
        if existing:
            return redirect(url_for("receipt", donation_id=existing["id"]))
        spent = db.execute(
            "SELECT COALESCE(SUM(amount_rm + match_amount_rm),0) FROM donations WHERE user_id=? AND status='simulated'",
            (g.uid,),
        ).fetchone()[0]
        if int(spent) + amount > DEMO_SESSION_CAP_RM:
            flash("Demo guard: this session has reached RM500 in simulated gifts. Thank you!", "info")
            return redirect(url_for("index"))
        sponsor = get_sponsor()
        match = 0
        sponsor_name = None
        if sponsor:
            match = min(amount, int(sponsor["per_gift_cap_rm"]), int(sponsor["remaining_rm"]))
            sponsor_name = sponsor["name"] if match > 0 else None
        rid = "r_" + uuid.uuid4().hex[:14]
        name = clean_text(request.form.get("display_name", ""), 32)
        if name:
            db.execute("UPDATE users SET display_name=? WHERE id=?", (name, g.uid))
        db.execute(
            "INSERT INTO donations(id,user_id,pet_id,kind,amount_rm,match_amount_rm,sponsor,status,client_token,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (rid, g.uid, pet_id, "gift", amount, match, sponsor_name, "simulated", token, time.time()),
        )
        db.commit()
        award(g.uid, "gift", amount * 2, f"gift:{rid}", {"pet_id": pet_id, "amount": amount})
        flash("Your simulated gift has been recorded. Thank you for turning a cute moment into care!", "success")
        return redirect(url_for("receipt", donation_id=rid))

    @app.post("/premium")
    def premium():
        if request.form.get("website"):
            abort(400, description="The form could not be verified.")
        if time.time() < float(session.get("action_ready_at", 0)):
            flash("Almost there — give it half a second and press the button again.", "error")
            return redirect(request.referrer or url_for("index"))
        pet_id = str(request.form.get("pet_id", ""))
        if not get_pet(pet_id):
            abort(404)
        db = get_db()
        existing = db.execute(
            "SELECT id FROM donations WHERE user_id=? AND pet_id=? AND kind='premium' AND status='simulated' ORDER BY created_at DESC LIMIT 1",
            (g.uid, pet_id),
        ).fetchone()
        if existing:
            return redirect(url_for("receipt", donation_id=existing["id"]))
        spent = db.execute(
            "SELECT COALESCE(SUM(amount_rm + match_amount_rm),0) FROM donations WHERE user_id=? AND status='simulated'",
            (g.uid,),
        ).fetchone()[0]
        if int(spent) + PREMIUM_PRICE_RM > DEMO_SESSION_CAP_RM:
            flash("Demo guard: this session has reached RM500 in simulated gifts. Thank you!", "info")
            return redirect(url_for("index"))
        token = "pp_" + uuid.uuid4().hex[:20]
        rid = "r_" + uuid.uuid4().hex[:14]
        db.execute(
            "INSERT INTO donations(id,user_id,pet_id,kind,amount_rm,match_amount_rm,sponsor,status,client_token,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (rid, g.uid, pet_id, "premium", PREMIUM_PRICE_RM, 0, None, "simulated", token, time.time()),
        )
        db.commit()
        award(g.uid, "premium", PREMIUM_PRICE_RM * 2, f"premium:{rid}", {"pet_id": pet_id})
        flash("Pawtrait Plus unlocked — simulated purchase, no real charge. Your 4K download is ready.", "success")
        return redirect(url_for("receipt", donation_id=rid))

    @app.get("/receipt/<donation_id>")
    def receipt(donation_id):
        d = get_db().execute("SELECT * FROM donations WHERE id=?", (donation_id,)).fetchone()
        if not d or d["user_id"] != g.uid:
            abort(404)
        pet = get_pet(d["pet_id"]) or {"name": "PawFund pool", "photo": "", "species": "dog", "id": d["pet_id"]}
        pack = user_pack()
        return render_template(
            "receipt.html", active="studio", d=dict(d), pet=pet, pack=pack,
            meals=meal_count(d["amount_rm"] + d["match_amount_rm"]), premium_price=PREMIUM_PRICE_RM,
        )

    @app.get("/radar")
    def radar():
        pets = list(load_demo_pets())
        species = request.args.get("species", "all")
        if species in ("dog", "cat"):
            pets = [p for p in pets if p.get("species") == species]
        sort = request.args.get("sort", "need")
        if sort == "appeal":
            pets.sort(key=lambda p: -float(p.get("appeal", 0)))
        else:
            pets.sort(key=lambda p: -float(p.get("stay_risk", 0)))
        return render_template(
            "radar.html", active="radar", pets=pets, species=species, sort=sort,
            qwk=(_json(MODELS / "adoption_spec.json", {}).get("qwk_nested_threshold")),
        )

    @app.get("/packs")
    def packs():
        db = get_db()
        my_pack = user_pack()
        my_points = user_points(g.uid)
        board = leaderboard(20)
        all_packs = db.execute("SELECT * FROM packs ORDER BY name").fetchall()
        my_rank = None
        if my_pack:
            for i, row in enumerate(board, 1):
                if row["id"] == my_pack["id"]:
                    my_rank = i
                    break
        events = db.execute(
            "SELECT kind,points,created_at FROM events WHERE user_id=? ORDER BY created_at DESC LIMIT 8", (g.uid,)
        ).fetchall()
        return render_template(
            "packs.html", active="packs", board=board, my_pack=my_pack, my_points=my_points,
            my_rank=my_rank, all_packs=all_packs, events=events, pack=my_pack, me=dict(user()),
            featured=(load_demo_pets()[0] if load_demo_pets() else None),
        )

    @app.post("/packs/join")
    def join_pack():
        code = str(request.form.get("code", "")).strip().upper()[:16]
        db = get_db()
        pk = db.execute("SELECT * FROM packs WHERE code=?", (code,)).fetchone()
        if not pk:
            flash("We couldn't find that pack code. Check the four letters and try again.", "error")
            return redirect(url_for("packs"))
        db.execute("DELETE FROM pack_members WHERE user_id=?", (g.uid,))
        db.execute("INSERT OR IGNORE INTO pack_members(pack_id,user_id,joined_at) VALUES(?,?,?)", (pk["id"], g.uid, time.time()))
        # Any points earned earlier today now count for the new pack; no double count.
        db.execute("UPDATE events SET pack_id=? WHERE user_id=? AND pack_id IS NULL", (pk["id"], g.uid))
        db.commit()
        award_once_today(g.uid, "join_pack", 5, f"join:{g.uid}:{pk['id']}", {"pack": pk["code"]})
        flash(f"You're in! Welcome to {pk['name']} — +5 Paws for showing up.", "success")
        return redirect(url_for("packs"))

    @app.post("/packs/create")
    def create_pack():
        name = clean_text(request.form.get("name", ""), 26)
        if len(name) < 3 or not re.fullmatch(r"[A-Za-z0-9 '\-&]+", name):
            flash("Pack names need 3–26 letters, numbers, spaces, - or & only.", "error")
            return redirect(url_for("packs"))
        code = re.sub(r"[^A-Z0-9]", "", name.upper())[:8] or "PACK"
        db = get_db()
        base = code
        i = 2
        while db.execute("SELECT 1 FROM packs WHERE code=?", (code,)).fetchone():
            code = f"{base[:6]}{i}"
            i += 1
        cur = db.execute(
            "INSERT INTO packs(code,name,emblem,base_points,created_at) VALUES(?,?,?,?,?)",
            (code, name, "🐾", 0, time.time()),
        )
        pk_id = cur.lastrowid
        db.execute("DELETE FROM pack_members WHERE user_id=?", (g.uid,))
        db.execute("INSERT INTO pack_members(pack_id,user_id,joined_at) VALUES(?,?,?)", (pk_id, g.uid, time.time()))
        db.execute("UPDATE events SET pack_id=? WHERE user_id=? AND pack_id IS NULL", (pk_id, g.uid))
        db.commit()
        award_once_today(g.uid, "join_pack", 5, f"join:{g.uid}:{pk_id}", {"pack": code})
        flash(f"{name} is live! Share code {code} with your people.", "success")
        return redirect(url_for("packs"))

    @app.post("/api/event")
    def api_event():
        rate_limit("event", 40, 60)
        data = request.get_json(silent=True) or {}
        kind = str(data.get("kind", ""))
        if kind == "share":
            today = date.today().isoformat()
            cnt = get_db().execute(
                "SELECT COUNT(*) FROM events WHERE user_id=? AND kind='share' AND dedupe_key LIKE ?",
                (g.uid, f"share:{g.uid}:{today}:%"),
            ).fetchone()[0]
            if cnt >= 3:
                return jsonify({"ok": True, "points": 0, "reason": "daily share cap reached (3)"})
            awarded = award(g.uid, "share", 5, f"share:{g.uid}:{today}:{uuid.uuid4().hex[:8]}")
            return jsonify({"ok": True, "points": 5 if awarded else 0, "total": user_points(g.uid)})
        return jsonify({"ok": False, "error": "unknown event"}), 400

    @app.post("/api/allocate")
    def api_allocate():
        rate_limit("allocate", 120, 60)
        data = request.get_json(silent=True) or {}
        try:
            budget = int(data.get("budget", 500))
        except (ValueError, TypeError):
            budget = 500
        budget = max(0, min(5000, budget))
        campaigns = _json(APP_DIR / "data" / "campaigns.json", [])
        return jsonify(allocate_budget(budget, campaigns))

    @app.get("/allocator")
    def allocator():
        campaigns = _json(APP_DIR / "data" / "campaigns.json", [])
        budget = request.args.get("budget", 500, type=int)
        budget = max(0, min(5000, budget))
        result = allocate_budget(budget, campaigns)
        return render_template("allocator.html", active="allocator", campaigns=campaigns, result=result,
                               budget=budget, sponsor=get_sponsor())

    @app.get("/about")
    def about():
        adoption_m = _json(REPORTS / "adoption_metrics.json", {})
        appeal_m = _json(REPORTS / "appeal_metrics.json", {})
        giving_m = _json(REPORTS / "giving_metrics.json", {})
        adoption_rows = adoption_m.get("metrics", [])
        a_best = max(adoption_rows, key=lambda m: m.get("qwk_nested_threshold", -1), default={})
        p_rows = appeal_m.get("metrics", [])
        p_best = next((m for m in p_rows if m.get("model") == "upload_blend"), {})
        g_pol = giving_m.get("policy_summary", {})
        return render_template(
            "about.html", active="about",
            adoption=_json(MODELS / "adoption_spec.json", {}),
            adoption_m=adoption_m, a_best=a_best,
            appeal=appeal_m, p_best=p_best, p_rows=p_rows,
            giving=giving_m, g_pol=g_pol,
        )

    @app.get("/healthz")
    def healthz():
        ok = True
        detail = {}
        try:
            get_ask_policy()
            detail["giving_model"] = "loaded"
        except Exception as e:
            ok = False
            detail["giving_model"] = str(e)[:200]
        try:
            get_appeal_predictor()
            detail["appeal_model"] = "loaded"
        except Exception as e:
            ok = False
            detail["appeal_model"] = str(e)[:200]
        try:
            get_db().execute("SELECT 1").fetchone()
            detail["database"] = "ok"
        except Exception as e:
            ok = False
            detail["database"] = str(e)[:200]
        return jsonify({"ok": ok, "service": "pawfund-demo", "demo_mode": current_config("DEMO_MODE"), "detail": detail}), (200 if ok else 503)

    @app.get("/media/uploads/<path:filename>")
    def uploaded_media(filename):
        return send_from_directory(current_config("UPLOAD_FOLDER"), filename)

    @app.errorhandler(400)
    def err400(e):
        return render_template("error.html", code=400, title="That didn't look right",
                               message=getattr(e, "description", "Please go back and try again.")), 400

    @app.errorhandler(404)
    def err404(e):
        return render_template("error.html", code=404, title="This trail went cold",
                               message="We couldn't find that page or pet. Head back home and try another path."), 404

    @app.errorhandler(429)
    def err429(e):
        return render_template("error.html", code=429, title="Paws for a second",
                               message=getattr(e, "description", "You're going a little fast. Please pause and try again.")), 429

    @app.errorhandler(RequestEntityTooLarge)
    def err413(e):
        return render_template("error.html", code=413, title="That photo is a little too big",
                               message="Please upload a JPEG, PNG or WebP under 8 MB."), 413

    @app.errorhandler(500)
    def err500(e):
        return render_template("error.html", code=500, title="Something slipped",
                               message="Our fault — not your pet's. Please try again in a moment."), 500

    return app


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("PAWFUND_HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    port = int(os.environ.get("PAWFUND_PORT") or os.environ.get("PORT") or "5000")
    if os.environ.get("PAWFUND_USE_WAITRESS", "1") == "1":
        try:
            from waitress import serve
            print(f"PawFund running at http://{host}:{port}")
            serve(app, host=host, port=port, threads=4)
        except ImportError:
            app.run(host=host, port=port, debug=False)
    else:
        app.run(host=host, port=port, debug=False)
