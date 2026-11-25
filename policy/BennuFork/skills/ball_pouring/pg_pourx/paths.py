from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pg_pourx"
DATA = ROOT / "pg_pourx_data"
REPO = ROOT / "RoboDojo"
TASKS = ("pour_by_language", "pour_balls_into_vase")


def initialize():
    for part in ("reports", "runs"):
        (DATA / part).mkdir(parents=True, exist_ok=True)
