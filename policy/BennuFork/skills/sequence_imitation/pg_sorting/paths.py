from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pg_sorting"
DATA = ROOT / "pg_sorting_data"
REPO = ROOT / "RoboDojo"
TASKS = ("imitate_sorting_sequence",)


def initialize():
    for part in ("reports", "runs", "manifests", "snapshots", "references", "models"):
        (DATA / part).mkdir(parents=True, exist_ok=True)
