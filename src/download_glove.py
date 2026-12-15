"""step 7: download glove 6b (400k lowercase words, wikipedia + gigaword) into data/glove/.

the zip holds 50 / 100 / 200 / 300-d files; later steps read
glove.6B.300d.txt straight from the zip, so it is never unpacked.

run from the repo root: python src/download_glove.py
stdlib only; idempotent (skips if the zip already exists).
"""

import zipfile
from urllib.request import Request, urlopen

from paths import GLOVE_ZIP

# official stanfordnlp copy on hugging face; nlp.stanford.edu timed out (2026-12-15)
URL = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"
CHUNK = 1 << 20  # 1 MiB per read
REPORT_EVERY = 100e6  # print progress every ~100 MB


def main():
    if GLOVE_ZIP.exists():
        print(f"Already downloaded: {GLOVE_ZIP} ({GLOVE_ZIP.stat().st_size / 1e6:.0f} MB)")
        return

    GLOVE_ZIP.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    tmp = GLOVE_ZIP.with_suffix(".part")  # same .part + rename pattern as step 1
    done, next_report = 0, REPORT_EVERY
    with urlopen(request) as response, open(tmp, "wb") as f:
        total = int(response.headers.get("Content-Length", 0))  # 0 if the server does not say
        while chunk := response.read(CHUNK):  # streamed: ~1 MiB in memory at a time
            f.write(chunk)
            done += len(chunk)
            if done >= next_report:
                print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB")
                next_report += REPORT_EVERY
    if total and done != total:  # connection dropped early: keep the .part, never rename
        raise IOError(f"incomplete download: {done:,} of {total:,} bytes")
    tmp.rename(GLOVE_ZIP)
    print(f"Saved to {GLOVE_ZIP} ({done / 1e6:.0f} MB)")

    with zipfile.ZipFile(GLOVE_ZIP) as z:  # a broken zip fails here, not three steps later
        print("Files in zip:", ", ".join(z.namelist()))


if __name__ == "__main__":
    main()
