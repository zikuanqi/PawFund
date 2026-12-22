"""Build compact, reproducible feature tables from the starter CSVs.

Only public starter-dataset inputs are used.  This script does not read the
competition test targets (there are none); the labelled 2019 profiles are used
for model development.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from pawfund.paths import ADOPTION, PAWPULARITY, PROCESSED


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    desc = df["Description"].fillna("").astype(str)
    words = desc.str.findall(r"[A-Za-z]+")
    df["desc_len"] = desc.str.len()
    df["desc_words"] = words.str.len()
    df["desc_unique_words"] = words.map(lambda x: len(set(w.lower() for w in x)))
    df["desc_unique_ratio"] = df["desc_unique_words"] / df["desc_words"].clip(lower=1)
    df["desc_sentences"] = desc.str.count(r"[.!?]+").clip(lower=1)
    df["desc_avg_word_len"] = words.map(lambda x: np.mean([len(w) for w in x]) if x else 0)
    df["desc_exclam"] = desc.str.count("!")
    df["desc_question"] = desc.str.count(r"\?")
    df["desc_digits"] = desc.str.count(r"\d")
    for kw in ["vaccinated", "healthy", "playful", "friendly", "litter", "rescue", "adopt"]:
        df[f"kw_{kw}"] = desc.str.lower().str.count(kw)
    nm = df["Name"].fillna("").astype(str)
    df["has_name"] = (~nm.str.lower().isin(["", "no name yet", "noname", "nonameyet"])).astype(int)
    df["name_len"] = nm.str.len()
    return df


def add_sentiment_features(df: pd.DataFrame, folder: Path) -> pd.DataFrame:
    rows = []
    for pid in df["PetID"]:
        path = folder / f"{pid}.json"
        rec = {
            "sent_score": np.nan,
            "sent_magnitude": np.nan,
            "sent_n_sentences": np.nan,
            "sent_pos_frac": np.nan,
            "sent_neg_frac": np.nan,
            "sent_n_entities": np.nan,
            "sent_mean_sentence_mag": np.nan,
            "sent_max_entity_salience": np.nan,
        }
        if path.exists():
            try:
                x = json.loads(path.read_text(encoding="utf-8"))
                doc = x.get("documentSentiment") or {}
                sents = x.get("sentences") or []
                ents = x.get("entities") or []
                scores = [(s.get("sentiment") or {}).get("score", 0) for s in sents]
                mags = [(s.get("sentiment") or {}).get("magnitude", 0) for s in sents]
                rec.update(
                    sent_score=float(doc.get("score", 0)),
                    sent_magnitude=float(doc.get("magnitude", 0)),
                    sent_n_sentences=float(len(sents)),
                    sent_pos_frac=float(np.mean([s > 0.1 for s in scores])) if scores else 0.0,
                    sent_neg_frac=float(np.mean([s < -0.1 for s in scores])) if scores else 0.0,
                    sent_n_entities=float(len(ents)),
                    sent_mean_sentence_mag=float(np.mean(mags)) if mags else 0.0,
                    sent_max_entity_salience=float(max([e.get("salience", 0) for e in ents], default=0)),
                )
            except Exception:
                # Malformed or truncated metadata is treated as missing.
                pass
        rows.append(rec)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    adopt = pd.read_csv(ADOPTION / "train" / "train.csv")
    adopt = add_text_features(adopt)
    adopt = add_sentiment_features(adopt, ADOPTION / "train_sentiment")

    # Fold-independent frequency/count features (inputs only, no target).
    adopt["rescuer_count"] = adopt.groupby("RescuerID")["PetID"].transform("count")
    adopt["breed1_count"] = adopt.groupby("Breed1")["PetID"].transform("count")
    adopt["state_count"] = adopt.groupby("State")["PetID"].transform("count")
    adopt["photo_per_pet"] = adopt["PhotoAmt"] / adopt["Quantity"].clip(lower=1)
    adopt["video_per_photo"] = adopt["VideoAmt"] / adopt["PhotoAmt"].clip(lower=1)
    adopt["is_free"] = (adopt["Fee"] == 0).astype(int)
    adopt["log_fee"] = np.log1p(adopt["Fee"])
    adopt["log_age"] = np.log1p(adopt["Age"])
    adopt["age_bucket"] = pd.cut(
        adopt["Age"], bins=[-1, 2, 11, 35, 1000], labels=["baby", "young", "adult", "senior"]
    ).astype(str)
    adopt["breed2_present"] = (adopt["Breed2"] > 0).astype(int)
    adopt["color_count"] = (adopt[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    adopt["has_med_issue"] = (adopt["Health"] != 1).astype(int)
    adopt["fully_vaccinated"] = (adopt["Vaccinated"] == 3).astype(int)
    adopt["is_sterilized"] = (adopt["Sterilized"] == 3).astype(int)
    adopt.to_csv(PROCESSED / "adoption_features.csv.gz", index=False)
    print("adoption features", adopt.shape)

    paw = pd.read_csv(PAWPULARITY / "train.csv")
    flags = [
        "Subject Focus",
        "Eyes",
        "Face",
        "Near",
        "Action",
        "Accessory",
        "Group",
        "Collage",
        "Human",
        "Occlusion",
        "Info",
        "Blur",
    ]
    paw.columns = [c.replace(" ", "_") for c in paw.columns]
    flags = [c.replace(" ", "_") for c in flags]
    paw["flag_sum"] = paw[flags].sum(axis=1)
    paw["flag_quality"] = paw[["Subject_Focus", "Eyes", "Face", "Blur"]].sum(axis=1)
    paw["flag_clutter"] = paw[["Group", "Collage", "Human", "Occlusion", "Info", "Accessory"]].sum(axis=1)
    paw.to_csv(PROCESSED / "pawpularity_features.csv.gz", index=False)
    print("pawpularity features", paw.shape)


if __name__ == "__main__":
    main()
