from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pg_screwx"
DATA = ROOT / "pg_screwx_data"
REPO = ROOT / "RoboDojo"
TASKS = ("fasten_screws",)


def initialize():
    for part in ("reports", "runs"):
        (DATA / part).mkdir(parents=True, exist_ok=True)
