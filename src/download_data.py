"""Step 1: download the Quora Question Pairs file into data/raw/.

Run from the repo root:
    python src/download_data.py

Uses only the Python standard library. If the file is already there,
it does nothing, so running it twice is safe.
"""

import shutil
from pathlib import Path
from urllib.request import Request, urlopen

# Official Quora release: ~404k question pairs, one per line, tab-separated
URL = "https://qim.fs.quoracdn.net/quora_duplicate_questions.tsv"
OUT = Path("data/raw/quora_duplicate_questions.tsv")


def main():
    if OUT.exists(): #if we already have the file, then stop
        print(f"Already downloaded: {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)  # create data/raw/ if missing
    print(f"Downloading {URL} ...")
    # in case the server refuses the default header (anti-bot filter),
    # so we send a generic browser-like one Mozilla/5.0.
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    tmp = OUT.with_suffix(".part")  # unfinished download goes here first
    with urlopen(request) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f)  # stream to disk in pieces
    tmp.rename(OUT)  # only a complete file gets the real name
    print(f"Saved to {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
