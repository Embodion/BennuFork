from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pg_pour"
DATA = ROOT / "pg_pour_data"
REPO = ROOT / "RoboDojo"
TASKS = ("pour_liquid_into_cup", "pour_liquid_into_cup_random")


def initialize():
    for part in ("reports", "runs", "manifests", "snapshots", "references"):
        (DATA / part).mkdir(parents=True, exist_ok=True)
