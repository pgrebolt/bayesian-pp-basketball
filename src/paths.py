"""Where everything is: all paths are relative to the repository folder, so the code runs from anywhere."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# SkillCorner data, copied by the user (see data/README.md)
DATA = ROOT / "data"
MATCHES = DATA / "matches"
AGGREGATES = DATA / "aggregates"
ALIASES = DATA / "player_id_aliases.csv"

# Outputs: fitted models and tables (models/), figures (results/)
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
