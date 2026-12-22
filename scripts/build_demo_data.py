"""Score the adoption profiles and build the small demo dataset for the app.

Only a handful of historical starter profiles are copied into the public app;
the source archive and full feature tables stay in data/ (not in the repo zip).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.isotonic import IsotonicRegression

from pawfund.appeal import AppealPredictor
from pawfund.image_features import STAT_NAMES
from pawfund.paths import ADOPTION, APP, MODELS, PROCESSED, REPORTS
from pawfund.personality import clean_text, traits_from_text


def short_description(text: str, limit: int = 320) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    idx = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    if idx > 100:
        return cut[: idx + 1]
    return cut.rsplit(" ", 1)[0].rstrip(",;:") + "…"


def age_label(months: int) -> str:
    months = int(max(0, months))
    if months < 12:
        return f"{max(1, months)} month{'s' if months != 1 else ''}"
    years = months / 12
    if abs(years - round(years)) < 0.08:
        return f"{int(round(years))} year{'s' if round(years) != 1 else ''}"
    return f"{years:.1f} years"


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or "pal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true", help="write candidate table and print shortlist")
    args = ap.parse_args()
    app_data = APP / "data"
    demo_dir = APP / "static" / "demo" / "pets"
    app_data.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED / "adoption_features.csv.gz")
    stats = pd.read_csv(PROCESSED / "stats_adoption.csv.gz")
    Z = np.load(PROCESSED / "embeddings_adoption.npy")
    oof = pd.read_csv(REPORTS / "adoption_oof.csv.gz")
    spec = json.loads((MODELS / "adoption_spec.json").read_text(encoding="utf-8"))
    assert len(df) == len(stats) == len(Z) == len(oof)
    assert (df["PetID"].values == oof["PetID"].values).all()
    iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(
        oof["blend"].values, (oof["AdoptionSpeed"].values >= 3).astype(float)
    )
    stay_risk = iso.predict(oof["blend"].values)
    has_photo = df["PhotoAmt"].fillna(0).to_numpy() > 0
    my_imgs = np.array([(ADOPTION / "train_images" / f"{p}-1.jpg").exists() for p in df["PetID"].values])
    # Rows without an image get NaN appeal; they will never be selected for
    # the demo (and avoid feeding NaNs into the PCA scaler).
    valid = has_photo & my_imgs
    appeal = np.full(len(df), np.nan, dtype=float)
    appeal[valid] = AppealPredictor().score_batch(Z[valid], stats.to_numpy()[valid])
    df["appeal"] = np.round(appeal, 1)
    df["stay_risk"] = np.round(stay_risk, 4)
    df["oof_blend"] = oof["blend"].values
    breed = pd.read_csv(ADOPTION / "breed_labels.csv")
    bmap = dict(zip(breed["BreedID"], breed["BreedName"]))
    df["breed_name"] = df["Breed1"].map(bmap).fillna("Mixed breed")
    df["breed2_name"] = df["Breed2"].map(bmap).fillna("")
    df["species"] = df["Type"].map({1: "dog", 2: "cat"})
    df["sex_label"] = df["Gender"].map({1: "Male", 2: "Female", 3: "Mixed"}).fillna("Unknown")
    df["age_text"] = df["Age"].map(age_label)
    df["name_clean"] = df["Name"].fillna("").astype(str).str.strip()
    df.to_csv(REPORTS / "adoption_scored.csv.gz", index=False)
    if args.analyze:
        cols = ["PetID", "name_clean", "species", "Breed1", "breed_name", "Age", "sex_label",
                "appeal", "stay_risk", "PhotoAmt", "Fee", "oof_blend", "AdoptionSpeed"]
        cand = df.loc[my_imgs & (df["PhotoAmt"] > 0)].copy()
        cand = cand[cand["name_clean"].str.len().between(3, 12)]
        cand = cand[~cand["name_clean"].str.lower().str.contains("no name|litter|puppy|kitten|baby|test", na=False)]
        cand = cand[cand["Description"].str.len().between(120, 750)]
        cand[cols].sort_values("appeal", ascending=False).to_csv(REPORTS / "demo_candidates_all.csv", index=False)
        print("saved", REPORTS / "demo_candidates_all.csv", "candidates", len(cand))
        for sp in ("dog", "cat"):
            for lo, hi, label in ((0.08, 0.38, "lower_risk"), (0.38, 0.62, "mid_risk"), (0.62, 0.96, "high_risk")):
                m = (cand["species"] == sp) & cand["stay_risk"].between(lo, hi) & cand["appeal"].between(57, 95)
                rows = cand.loc[m].sort_values("appeal", ascending=False).head(10)
                print("\n==", sp, label, len(rows), "==")
                print(rows[cols].to_string(index=False))
    # If the human-reviewed selection exists, build demo files from it.
    sel_path = app_data / "demo_selection.json"
    if not sel_path.exists():
        print("No demo_selection.json yet; run --analyze, pick source IDs, then re-run.")
        return
    selection = json.loads(sel_path.read_text(encoding="utf-8"))
    pets = []
    used_ids = set()
    used_names = set()
    for item in selection["pets"]:
        src = str(item["source_pet_id"])
        r = df.loc[df["PetID"] == src].iloc[0]
        name = item.get("display_name") or r["name_clean"] or "Rescue pal"
        # Avoid awkward ALL CAPS names in display copy.
        if name.isupper():
            name = name.title()
        pid = item.get("id") or slugify(name)
        base_id = pid
        n = 2
        while pid in used_ids:
            pid = f"{base_id}-{n}"; n += 1
        if name.lower() in used_names:
            name = f"{name} {n}"
        used_ids.add(pid); used_names.add(name.lower())
        species = r["species"]
        breed1 = r["breed_name"]
        breed2 = r["breed2_name"]
        breed_show = breed1 if (not breed2 or breed2 == breed1) else f"{breed1} × {breed2}"
        desc = clean_text(item.get("description", ""), 360) or short_description(r["Description"], 300)
        pers = traits_from_text(str(desc), species, vibe=item.get("vibe"), max_traits=3)
        photo_rel = f"demo/pets/{pid}.jpg"
        dest = APP / "static" / photo_rel
        src_img = ADOPTION / "train_images" / f"{src}-1.jpg"
        with Image.open(src_img) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            im.save(dest, format="JPEG", quality=88, optimize=True)
        title = item.get("campaign_title") or f"{name}’s next chapter starts here."
        pet = {
            "id": pid, "name": name, "species": species, "breed": breed_show,
            "age_months": int(r["Age"]), "age_label": r["age_text"], "sex": r["sex_label"],
            "fee_rm": int(r["Fee"]), "description": desc,
            "photo": photo_rel, "source_pet_id": src,
            "appeal": float(r["appeal"]), "stay_risk": float(r["stay_risk"]),
            "oof_blend": float(r["oof_blend"]), "historical_adoption_speed": int(r["AdoptionSpeed"]),
            "campaign_title": title, "source": "PetFinder.my Adoption Prediction starter dataset",
            **pers,
        }
        pet["appeal_band"] = AppealPredictor.describe(pet["appeal"])["appeal_band"]
        pet["photo_tip"] = item.get("photo_tip") or {
            "Show-stopper": "Ready for the spotlight: lead with this photo and share the card far and wide.",
            "Eye-catcher": "A strong, clear photo. A close face crop could lift it even further.",
            "Solid snap": "Try a bright, face-on close-up with the eyes in sharp focus.",
            "Room to glow": "Soft daylight, a closer crop and fewer distractions can help.",
        }.get(pet["appeal_band"], AppealPredictor.describe(pet["appeal"])["photo_tip"])
        pets.append(pet)
    out = {
        "generated_by": "scripts/build_demo_data.py",
        "note": "Limited historical starter-data profiles used only to demonstrate PawFund in the hackathon. Not live PetFinder.my listings.",
        "num_scored_adoption_profiles": int(len(df)),
        "pets": pets,
    }
    (app_data / "demo_pets.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # Credits file next to the copied images.
    lines = ["# Demo photo credits", "", "These limited images come from the PetFinder.my Adoption Prediction starter dataset",
             "and are used only to demonstrate PawFund for the AI Fur Good hackathon. They are not live listings.",
             "Display names, short descriptions and the illustrative campaign details were edited for the demo",
             "(including removing contact details); source PetIDs preserve traceability.", ""]
    for p in pets:
        lines.append(f"- `{p['id']}.jpg` — source PetID `{p['source_pet_id']}` — demo display name “{p['name']}”.")
    (demo_dir / "CREDITS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Campaigns for Smart Pool; derived from demo pets plus explicit illustrative fields.
    camp_cfg = selection.get("campaigns") or []
    campaigns = []
    for c in camp_cfg:
        pet = next((p for p in pets if p["id"] == c["pet_id"]), None) or pets[0]
        urgency = float(c.get("urgency", 0.65))
        priority = 0.62 * pet["stay_risk"] + 0.23 * (1 - pet["appeal"] / 100.0) + 0.15 * urgency
        priority = round(float(np.clip(priority, 0.42, 0.95)), 2)
        campaigns.append({
            "id": c.get("id", pet["id"]), "name": c.get("name", f"A fresh start for {pet['name']}"),
            "icon": c.get("icon", "🐾"), "pet_name": pet["name"], "pet_id": pet["id"],
            "need_rm": int(c.get("need_rm", 450)), "timeframe": c.get("timeframe", "this week"),
            "urgency": urgency, "priority": priority,
            "blurb": c.get("blurb", f"Food, a safe place and a little patience for {pet['name']} until the right family comes along."),
            "why": c.get("why") or f"RescueTriage wait-risk {int(round(pet['stay_risk']*100))}% + photo appeal {int(round(pet['appeal']))}/100 + campaign urgency {int(round(urgency*100))}%.",
        })
    if campaigns:
        (app_data / "campaigns.json").write_text(json.dumps(campaigns, ensure_ascii=False, indent=2), encoding="utf-8")
    # Small digest for landing copy.
    am = json.loads((REPORTS / "adoption_metrics.json").read_text(encoding="utf-8"))
    pm = json.loads((REPORTS / "appeal_metrics.json").read_text(encoding="utf-8"))
    arows = am.get("metrics", [])
    pbest = next((m for m in pm.get("metrics", []) if m.get("model") == "upload_blend"), {})
    best_a = max(arows, key=lambda m: m.get("qwk_nested_threshold", -1)) if arows else {}
    digest = {"qwk": best_a.get("qwk_nested_threshold"), "appeal_rmse": pbest.get("rmse")}
    (REPORTS / "making_metrics_for_site.json").write_text(json.dumps(digest, indent=2), encoding="utf-8")
    print("built", len(pets), "demo pets and", len(campaigns), "campaigns")


if __name__ == "__main__":
    main()
