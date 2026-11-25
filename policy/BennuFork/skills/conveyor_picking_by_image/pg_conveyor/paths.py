from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pg_conveyor"
DATA = ROOT / "pg_conveyor_data"
REPO = ROOT / "RoboDojo"
TASKS = ("pick_from_conveyor_by_image",)


def initialize():
    for part in ("reports", "runs", "manifests", "snapshots", "references", "models"):
        (DATA / part).mkdir(parents=True, exist_ok=True)
