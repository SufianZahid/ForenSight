"""Build the ForenSight literature sheet and download the paper PDFs.

Run from the project root:
    python tools/build_literature.py

What it does:
  1. Fetches title, authors and arXiv date for every paper in paper_list.py
     from the arXiv API (one request).
  2. Downloads each PDF into papers/ (skips files already there).
  3. Writes docs/literature_review.xlsx with three sheets:
     Papers, Comparison (us vs prior work) and Datasets.

Needs: openpyxl (pip install openpyxl) and curl (built into Windows 10+).
"""

import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from paper_list import PAPERS

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "papers"
SHEET_PATH = ROOT / "docs" / "literature_review.xlsx"

ARXIV_API = "https://export.arxiv.org/api/query?max_results=100&id_list="
ATOM = "{http://www.w3.org/2005/Atom}"
USER_AGENT = "ForenSight-literature-script/1.0"


def http_get(url):
    """Download a URL with curl (ships with Windows 10+ and uses the system
    certificate store; Python's own SSL fails on some Windows installs)."""
    result = subprocess.run(
        ["curl", "-sS", "-L", "--fail", "-A", USER_AGENT, "--max-time", "120", url],
        capture_output=True, check=True,
    )
    return result.stdout


def fetch_metadata(arxiv_ids):
    """Return {arxiv_id: {"title", "authors", "arxiv_date"}} from the arXiv API."""
    xml_bytes = http_get(ARXIV_API + ",".join(arxiv_ids))
    root = ET.fromstring(xml_bytes)
    metadata = {}
    for entry in root.findall(ATOM + "entry"):
        # The entry id looks like http://arxiv.org/abs/2302.10174v3
        full_id = entry.find(ATOM + "id").text.rsplit("/", 1)[-1]
        arxiv_id = full_id.split("v")[0]
        title = " ".join(entry.find(ATOM + "title").text.split())
        authors = [a.find(ATOM + "name").text for a in entry.findall(ATOM + "author")]
        metadata[arxiv_id] = {
            "title": title,
            "authors": ", ".join(authors),
            "arxiv_date": entry.find(ATOM + "published").text[:10],
        }
    return metadata


def safe_filename(text, max_len=70):
    keep = "".join(c if c.isalnum() or c in " -" else "" for c in text)
    return "_".join(keep.split())[:max_len]


def download_pdf(arxiv_id, title):
    """Download one PDF into papers/. Returns the file name."""
    path = PAPER_DIR / f"{arxiv_id}_{safe_filename(title)}.pdf"
    if not path.exists():
        path.write_bytes(http_get(f"https://arxiv.org/pdf/{arxiv_id}"))
        time.sleep(3)  # be polite to arXiv
    return path.name


def write_sheet(workbook, name, headers, rows, widths):
    sheet = workbook.create_sheet(name)
    sheet.append(headers)
    for row in rows:
        sheet.append(row)
    header_fill = PatternFill("solid", fgColor="1F3864")
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for column_letter, width in zip("ABCDEFGHIJKLMN", widths):
        sheet.column_dimensions[column_letter].width = width
    sheet.freeze_panes = "B2"


def paper_rows(metadata, pdf_names):
    rows = []
    for number, paper in enumerate(PAPERS, start=1):
        meta = metadata[paper["arxiv"]]
        rows.append([
            number, meta["title"], meta["authors"], paper["year"], paper["venue"],
            paper["category"], paper["method"], paper["findings"], paper["relevance"],
            f"https://arxiv.org/abs/{paper['arxiv']}", pdf_names.get(paper["arxiv"], "not downloaded"),
        ])
    return rows


COMPARISON_ROWS = [
    ["Core question",
     "Cozzolino 2024 and Wang 2020 already show augmentation makes detectors robust to JPEG.",
     "Clean-trained vs compression-augmented CLIP head.",
     "Not new on its own.",
     "Ask a sharper question: does SIMULATED compression training transfer to REAL platform "
     "re-uploads (TrueFake / RRDataset)?"],
    ["Format / size bias",
     "'Fake or JPEG?' (2024) and B-Free (2025): real=JPEG, fake=PNG lets detectors cheat.",
     "Real from COCO/ImageNet (JPEG), fakes from SD/GAN (PNG); not addressed.",
     "Weaker: results could be a JPEG shortcut.",
     "Format- and size-match all images before training; report a bias check."],
    ["Degradation model",
     "Most papers use single JPEG levels; NTIRE 2026 winners used multi-stage chains.",
     "Graded JPEG, resizing, multi-pass re-encoding.",
     "On par with recent practice.",
     "Add a realistic chain (resize -> JPEG -> re-encode n times) and a held-out "
     "quality range to test unseen levels."],
    ["Real-world evaluation",
     "TrueFake, RRDataset, AIGIBench test on real shared images; detectors drop.",
     "Simulated degradation only.",
     "Weaker.",
     "Add a small real social-media test set (public TrueFake/RRDataset subset)."],
    ["Feature design",
     "RINE (2024) shows intermediate CLIP layers beat last-layer UnivFD.",
     "Last-layer CLIP head (UnivFD style).",
     "Weaker but cheap to fix.",
     "Compare last-layer vs multi-layer CLIP features under compression."],
    ["Baselines",
     "Papers compare many detectors.",
     "UnivFD pretrained + Models A/B (+ optional CNN).",
     "Adequate for a course project; thin for a paper.",
     "Add 1-2 public pretrained detectors (e.g. RINE, NPR) if time allows."],
    ["Reproducibility",
     "Many papers release code; few release seeds and degraded test sets.",
     "Seeds, checkpoints, versions logged.",
     "Good.",
     "Release the degradation script and test-set manifests."],
]

DATASET_ROWS = [
    ["CNNDetection (Wang 2020)", "ProGAN train set (20 LSUN classes); test: ProGAN, StyleGAN, "
     "BigGAN, CycleGAN, StarGAN, GauGAN, ...", "Large (~70 GB train)",
     "GAN fakes + matching real images", "https://github.com/PeterWang512/CNNDetection"],
    ["UnivFD diffusion test set (Ojha 2023)", "LDM, Glide, Guided, DALL-E fakes + LAION real",
     "Medium", "Unseen-generator test set", "https://github.com/WisconsinAIVision/UniversalFakeDetect"],
    ["GenImage", "8 generators incl. SD v1.4/v1.5, Midjourney, BigGAN; ImageNet classes",
     "Very large (1M+)", "Stable Diffusion fakes; use a subset",
     "https://github.com/GenImage-Dataset/GenImage"],
    ["TrueFake", "Real + fake images, subset shared on Facebook, X, Telegram",
     "Large (~600k)", "Real social-media test set", "https://arxiv.org/abs/2504.20658"],
    ["RRDataset", "Images after 2-6 rounds of sharing on 8 platforms + re-digitisation",
     "~20k+", "Real multi-pass re-upload test set", "https://zenodo.org/records/14963880"],
    ["MS COCO", "Real everyday photos (JPEG)", "Large", "Real images",
     "https://cocodataset.org"],
    ["ImageNet", "Real object photos (JPEG); research-only licence", "Very large",
     "Real images (matches GenImage classes)", "https://image-net.org"],
]


def main():
    PAPER_DIR.mkdir(exist_ok=True)
    SHEET_PATH.parent.mkdir(exist_ok=True)

    ids = [paper["arxiv"] for paper in PAPERS]
    print(f"Fetching metadata for {len(ids)} papers from arXiv...")
    metadata = fetch_metadata(ids)
    missing = [i for i in ids if i not in metadata]
    if missing:
        raise SystemExit(f"arXiv returned no metadata for: {missing}")

    pdf_names = {}
    for arxiv_id in ids:
        try:
            pdf_names[arxiv_id] = download_pdf(arxiv_id, metadata[arxiv_id]["title"])
            print(f"  ok  {arxiv_id}  {metadata[arxiv_id]['title'][:70]}")
        except Exception as error:  # keep going if one download fails
            print(f"  FAIL {arxiv_id}: {error}")

    workbook = Workbook()
    workbook.remove(workbook.active)
    write_sheet(workbook, "Papers",
                ["#", "Title", "Authors", "Year", "Venue", "Category", "Method",
                 "Key findings", "Relevance to ForenSight", "Link", "Local PDF (papers/)"],
                paper_rows(metadata, pdf_names),
                [4, 45, 35, 7, 18, 13, 45, 50, 50, 32, 40])
    write_sheet(workbook, "Comparison",
                ["Aspect", "Prior work", "ForenSight (as proposed)", "Are we better?",
                 "Proposed improvement"],
                COMPARISON_ROWS, [20, 50, 40, 25, 55])
    write_sheet(workbook, "Datasets",
                ["Dataset", "Contents", "Size", "Use in ForenSight", "Link (check licence)"],
                DATASET_ROWS, [30, 55, 18, 35, 50])
    workbook.save(SHEET_PATH)
    print(f"Wrote {SHEET_PATH.relative_to(ROOT)} ({len(PAPERS)} papers)")


if __name__ == "__main__":
    main()
