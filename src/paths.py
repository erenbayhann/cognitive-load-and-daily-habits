"""Central file locations, so every module reads and writes the same places."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"            # personal exports, gitignored
INTERIM = DATA / "interim"    # parsed per-source tables, gitignored
PROCESSED = DATA / "processed"  # merged daily table, gitignored (data stays local)

RAW_CHATGPT = RAW / "chatgpt"
RAW_TIKTOK = RAW / "tiktok" / "user_data_tiktok.json"
RAW_HEALTH = RAW / "apple_health" / "apple_health_export" / "export.xml"
RAW_STARBUCKS = RAW / "starbucks" / "Starbucks-veri.xlsx"
RAW_SPOTIFY = RAW / "spotify" / "Spotify Extended Streaming History"

CALENDAR = DATA / "calendar.csv"  # hand-written academic calendar, committed
FIGURES = ROOT / "figures"

TIMEZONE = "Europe/Istanbul"


def ensure_dirs() -> None:
    """Create the output folders that git does not track."""
    for d in (INTERIM, PROCESSED, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
