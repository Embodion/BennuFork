from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pg_fold"
DATA = ROOT / "pg_fold_data"
REPO = ROOT / "RoboDojo"
TASKS = ("fold_clothes", "fold_clothes_random")
SEALED_SEEDS = (2,)


def initialize():
    for part in ("reports", "runs", "manifests", "snapshots", "references", "models", "templates"):
        (DATA / part).mkdir(parents=True, exist_ok=True)
