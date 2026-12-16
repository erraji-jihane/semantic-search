"""report/REPORT.md -> report/report.html -> report/REPORT.pdf (edge headless print).

run from the repo root: python report/build_pdf.py [REPORT_detailed]  (default: REPORT)
"""

import subprocess
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
EDGE = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")

CSS = """
@page { size: A4; margin: 14mm 15mm 14mm 15mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 9.4pt; line-height: 1.32; color: #191919; }
h1 { font-size: 15pt; margin: 0 0 2px 0; }
h2 { font-size: 11pt; margin: 10px 0 3px 0; border-bottom: 1px solid #ccc; }
h3 { font-size: 9.8pt; margin: 7px 0 2px 0; }
p, ul, ol { margin: 3px 0; }
ul, ol { padding-left: 16px; }
li { margin: 1px 0; }
table { border-collapse: collapse; margin: 4px 0; font-size: 8.4pt; }
th, td { border-bottom: 1px solid #ddd; padding: 1.5px 6px; text-align: left; }
th { border-bottom: 1.5px solid #888; }
td:not(:first-child), th:not(:first-child) { text-align: right; }
img { display: block; margin: 4px auto; }
.fig { width: 100%; }
.half { width: 49%; display: inline-block; vertical-align: top; }
.right { float: right; width: 44%; margin: 2px 0 4px 10px; }
.cap { font-size: 8.2pt; color: #555; margin: 0 0 6px 0; }
code { font-size: 8.4pt; }
pre { font-size: 7.8pt; background: #f5f5f5; padding: 4px 6px; margin: 3px 0; white-space: pre-wrap; }
.sub { color: #555; font-size: 9pt; margin-bottom: 6px; }
"""


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "REPORT"  # md file in report/, without .md
    text = (HERE / f"{name}.md").read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html"])
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    out_html = HERE / "report.html"
    out_html.write_text(html, encoding="utf-8")
    pdf = HERE / f"{name}.pdf"
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out_html.as_uri()], check=True, capture_output=True, timeout=120)
    print(f"saved {pdf} ({pdf.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
