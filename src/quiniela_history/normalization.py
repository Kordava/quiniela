"""Team-name normalization and home-and-away similarity scoring."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

ALIASES = {
    "ath madrid": "atletico madrid",
    "at madrid": "atletico madrid",
    "atl madrid": "atletico madrid",
    "atletico de madrid": "atletico madrid",
    "ath bilbao": "athletic club",
    "athletic bilbao": "athletic club",
    "ath club": "athletic club",
    "la coruna": "deportivo la coruna",
    "deportivo": "deportivo la coruna",
    "sociedad": "real sociedad",
    "r sociedad": "real sociedad",
    "betis": "real betis",
    "valladolid": "real valladolid",
    "oviedo": "real oviedo",
    "r oviedo": "real oviedo",
    "espanol": "espanyol",
    "espanyol barcelona": "espanyol",
    "racing": "racing santander",
    "racing ferrol": "ferrol",
    "r ferrol": "ferrol",
    "racing de santander": "racing santander",
    "racing s": "racing santander",
    "santander": "racing santander",
    "sp gijon": "sporting",
    "sporting gijon": "sporting",
    "zaragoza": "real zaragoza",
    "r zaragoza": "real zaragoza",
    "sociedad b": "real sociedad b",
    "r sociedad b": "real sociedad b",
    "c leonesa": "cultural leonesa",
    "cultural l": "cultural leonesa",
    "r madrid": "real madrid",
    "r valladolid": "real valladolid",
    "r vallecano": "rayo vallecano",
    "vallecano": "rayo vallecano",
    "malaga cf": "malaga",
    "cadiz cf": "cadiz",
    "cordoba cf": "cordoba",
    "elche cf": "elche",
    "alaves": "deportivo alaves",
    "d alaves": "deportivo alaves",
    "las palmas ud": "las palmas",
    "levante ud": "levante",
    "villarreal cf": "villarreal",
    "rcd mallorca": "mallorca",
    "celta de vigo": "celta",
    "rc celta": "celta",
    "rayo": "rayo vallecano",
    "cultural leonesa": "cultural leonesa",
}


def normalize_team(value: str) -> str:
    """Standardize a team name and resolve known aliases."""
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.casefold().replace("&", " and ")
    value = re.sub(r"\b(fc|cf|cd|sd|ud|rcd|rc|club de futbol)\b", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return ALIASES.get(value, value)


def pair_similarity(home_a: str, away_a: str, home_b: str, away_b: str) -> float:
    """Average the name similarity of the home and away teams."""
    home = SequenceMatcher(None, normalize_team(home_a), normalize_team(home_b)).ratio()
    away = SequenceMatcher(None, normalize_team(away_a), normalize_team(away_b)).ratio()
    return (home + away) / 2
