from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pg_wgx"
DATA = ROOT / "pg_wgx_data"
REPO = ROOT / "RoboDojo"
TASKS = ("play_Xylophone", "swap_blocks", "push_T", "push_T_random")


def initialize():
    for part in ("reports", "runs"):
        (DATA / part).mkdir(parents=True, exist_ok=True)
