"""Transparent, zero-cost pawsonality copy (templates, not an LLM)."""

from __future__ import annotations

import hashlib
import re

KEYWORDS = [
    ("Playful spark", ["playful", "energetic", "active", "zoomies", "loves to play", "balls", "fetches", "fun"]),
    ("Gentle soul", ["calm", "quiet", "gentle", "relaxed", "shy", "soft", "sweet", "serene"]),
    ("Cuddle bug", ["cuddle", "affectionate", "loving", "lap", "manja", "friendly", "kisses", "purr"]),
    ("Curious mind", ["curious", "smart", "clever", "explore", "investigate", "nose", "watch"]),
    ("Loyal heart", ["loyal", "protective", "brave", "guard", "follows", "shadow"]),
    ("Chatterbox", ["talkative", "vocal", "meow", "barks", "sings", "chirps"]),
    ("Independent spirit", ["independent", "solo", "on their own", "dignified"]),
    ("Social butterfly", ["good with", "kids", "children", "other cats", "other dogs", "everyone", "social"]),
]
SPECIES_DEFAULT = {
    "dog": ["Loyal heart", "Playful spark", "Cuddle bug"],
    "cat": ["Curious mind", "Gentle soul", "Cuddle bug"],
    "other": ["Gentle soul", "Curious mind", "Loyal heart"],
}
VIBE_TRAIT = {
    "sunbeam": "Playful spark",
    "cuddle": "Cuddle bug",
    "gentle": "Gentle soul",
    "explorer": "Curious mind",
}
ARCHETYPES = {
    "Playful spark": "The Sunshine Scout",
    "Gentle soul": "The Cozy Philosopher",
    "Cuddle bug": "The Professional Lap Warmer",
    "Curious mind": "The Little Explorer",
    "Loyal heart": "The Brave Sidekick",
    "Chatterbox": "The Tiny Town Crier",
    "Independent spirit": "The Dignified Drifter",
    "Social butterfly": "The Friend of Everyone",
}


def traits_from_text(description: str, species: str = "dog", vibe: str | None = None,
                     max_traits: int = 3) -> dict:
    text = (description or "").lower()
    scores = []
    for trait, words in KEYWORDS:
        count = sum(text.count(w) for w in words)
        scores.append((count, trait))
    traits = []
    if vibe in VIBE_TRAIT:
        traits.append(VIBE_TRAIT[vibe])
    for count, trait in sorted(scores, key=lambda x: (-x[0], x[1])):
        if count > 0 and trait not in traits:
            traits.append(trait)
    for trait in SPECIES_DEFAULT.get(species, SPECIES_DEFAULT["other"]):
        if trait not in traits:
            traits.append(trait)
        if len(traits) >= max_traits:
            break
    traits = traits[:max_traits]
    # Stable, non-semantic serial number for the collectible card.
    h = int(hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:6], 16)
    serial = f"PF-{h % 9000 + 1000}"
    return {
        "traits": traits,
        "archetype": ARCHETYPES.get(traits[0], "The One and Only"),
        "tagline": f"{traits[0]} with a little {traits[1].split()[0].lower()} energy.",
        "serial": serial,
    }


def clean_text(value: str, max_len: int = 80) -> str:
    value = re.sub(r"\s+", " ", value or "").strip()
    return value[:max_len]
