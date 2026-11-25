from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pg_agent"
DATA = ROOT / "pg_agent_data"
REPO = ROOT / "RoboDojo"


def initialize():
    for part in ("reports", "runs", "perception", "api"):
        (DATA / part).mkdir(parents=True, exist_ok=True)
