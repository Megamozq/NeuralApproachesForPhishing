"""Download the public 'Phishing Site URLs' dataset (549,346 labelled URLs; Kaggle origin).

The CSV is mirrored in a public GitHub repo; the original Kaggle page is
https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls . No scanning of live
websites is performed - only the static offline CSV is used.
"""
import sys
import urllib.request
from pathlib import Path

# Public mirror of the Kaggle CSV (static file, nothing is scanned live)
URL = "https://raw.githubusercontent.com/gawns/Phising-Sites-URL-CSV-Data-Science/main/phishing_site_urls.csv"


def ensure_dataset(dest: Path) -> Path:
    """Download the CSV to `dest` unless a complete copy (> 10 MB) is already there."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 10_000_000:
        return dest  # cached copy found, skip the download
    dest.parent.mkdir(parents=True, exist_ok=True)  # create data/ if missing
    print(f"Downloading {URL} -> {dest}")
    urllib.request.urlretrieve(URL, dest)  # plain HTTPS download of the static CSV
    return dest


if __name__ == "__main__":
    # usage: python src/download.py [destination.csv]
    ensure_dataset(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/phishing_site_urls.csv"))
