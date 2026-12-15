from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA = BASE_DIR / "data"
RAW_PRODUCTS_CSV = DATA / "raw" / "randewoo_raw.csv.gz"
DB_PATH = DATA / "randewoo.db"
CLEAN = DATA / "processed" / "randewoo_clean.csv"
SAMPLE = DATA / "processed" / "perfume.csv"
REPORTS = BASE_DIR / "reports"
FIGURES = REPORTS / "figures"
BASE_URL = "https://randewoo.ru"
REQUEST_TIMEOUT = 15
MIN_DELAY_SEC = 1.5
MAX_DELAY_SEC = 3.5
