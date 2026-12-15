"""step 1: download the quora question pairs tsv into data/raw/.

run from the repo root: python src/download_data.py
stdlib only; idempotent (skips if the file already exists).
"""

import shutil
from urllib.request import Request, urlopen

from paths import RAW_TSV

# official quora release: ~404k pairs, tab-separated
URL = "https://qim.fs.quoracdn.net/quora_duplicate_questions.tsv"


def main():
    if RAW_TSV.exists():  # if we already have the file, then stop
        print(f"Already downloaded: {RAW_TSV} ({RAW_TSV.stat().st_size / 1e6:.1f} MB)")
        return

    RAW_TSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    # in case the server refuses the default header (anti-bot filter),
    # so we send a generic browser-like one Mozilla/5.0.
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    # write to .part and rename when complete: an interrupted download never
    # sits under the real name, so the exists() check above stays reliable
    tmp = RAW_TSV.with_suffix(".part")
    with urlopen(request) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f)  # streamed in chunks, constant memory
    tmp.rename(RAW_TSV)
    print(f"Saved to {RAW_TSV} ({RAW_TSV.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
