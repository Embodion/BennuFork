from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pg_ersi"
DATA = ROOT / "pg_ersi_data"
REPO = ROOT / "RoboDojo"


def initialize():
    for part in ("reports", "runs", "manifests"):
        (DATA / part).mkdir(parents=True, exist_ok=True)
