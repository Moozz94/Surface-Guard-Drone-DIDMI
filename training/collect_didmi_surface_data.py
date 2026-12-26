"""Collect commercial-compatible ground-surface images for DIDMI Surface Guard via Wikimedia Commons API.

Uses only Python stdlib + Pillow. Writes <OUTPUT_DIR>/<CLASS>/001.jpg, manifest.csv,
ATTRIBUTION.md, README.md, and optionally packages a verified zip archive.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image

API_URL = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "DIDMI-SurfaceGuard-Dataset/0.1 (https://github.com/Moozz94/DIDMI-001)"}

CLASSES: dict[str, list[str]] = {
    "SAFE_LAND": ["Aerial_photographs_of_fields", "Aerial_photographs_of_parks"],
    "WATER": ["Aerial_photographs_of_lakes", "Aerial_photographs_of_rivers"],
    "GLASS_GLARE": ["Skylights_from_outside", "Pyramid_rooflights", "Glass_facades"],
    "MUD_SWAMP": ["Aerial_photographs_of_wetlands", "Mudflats", "Mud_banks"],
    "SINKHOLE": ["Sinkholes", "Mining_sinkholes", "Pit_craters", "Blue_holes"],
    "SOLID_BRANCH": ["Branches", "Bark_(botany)"],
    "LOOSE_CANOPY": ["Aerial_photographs_of_forests", "Tree_canopies"],
}

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
SKIP_NAME_RE = re.compile(
    r"(diagram|map|logo|icon|drawing|illustration|patent|blueprint|chart|stamp|"
    r"flag|coat[_ ]of[_ ]arms|poster|plaque|engraving|painting|sketch|schematic|"
    r"cross[_ -]?section|graph|table|seal|coin|emblem|banner|book|page|herbarium|"
    r"sign\b|plaque|statue|portrait|selfie)",
    re.IGNORECASE,
)
STRIP_HTML_RE = re.compile(r"<[^>]+>")


def classify_license(raw: str, permissive_only: bool) -> str | None:
    """Return normalized license tier string if commercial-compatible, else None."""
    lic = raw.strip()
    low = lic.lower()
    if not lic or any(bad in low for bad in ("nc", "nd", "non-commercial", "noncommercial", "no derivatives", "gfdl", "fal", "fair use")):
        return None
    if low.startswith("cc0") or "public domain" in low or low in {"pd", "pdm", "cc-zero"} or low.startswith("pd-"):
        return "permissive"
    if re.match(r"^cc[- ]by([- ]\d|\s|$)", low):
        return "permissive"
    if re.match(r"^cc[- ]by[- ]sa([- ]\d|\s|$)", low):
        return None if permissive_only else "share-alike"
    return None


def clean_text(val: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(STRIP_HTML_RE.sub(" ", val or ""))).strip()


def fetch_bytes(url: str, timeout: int = 25, retries: int = 2) -> bytes:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < retries:
                time.sleep(1.0)
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}")


def list_category_candidates(cat: str, limit: int = 50) -> list[dict]:
    params = urllib.parse.urlencode({
        "action": "query",
        "generator": "categorymembers",
        "gcmtitle": f"Category:{cat}",
        "gcmtype": "file",
        "gcmlimit": min(limit, 50),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 640,
        "format": "json",
    })
    data = json.loads(fetch_bytes(f"{API_URL}?{params}").decode("utf-8"))
    pages = list(data.get("query", {}).get("pages", {}).values())
    pages.sort(key=lambda p: p.get("title", ""))
    return pages


def collect_class(
    label: str,
    categories: list[str],
    out_dir: Path,
    per_class: int,
    min_side: int,
    max_side: int,
    permissive_only: bool,
    seen_hashes: set[str],
    seen_titles: set[str],
) -> list[dict]:
    folder = out_dir / label
    folder.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for cat in categories:
        if len(rows) >= per_class:
            break
        try:
            pages = list_category_candidates(cat, limit=50)
        except Exception as exc:
            print(f"[{label}] Category {cat} failed: {exc}")
            continue

        for page in pages:
            if len(rows) >= per_class:
                break
            title = page.get("title", "")
            if not title or title in seen_titles or SKIP_NAME_RE.search(title):
                continue
            ii_list = page.get("imageinfo") or []
            if not ii_list:
                continue
            ii = ii_list[0]
            if ii.get("mime") not in ALLOWED_MIMES:
                continue
            orig_w, orig_h = int(ii.get("width", 0)), int(ii.get("height", 0))
            if min(orig_w, orig_h) < min_side:
                continue
            # Avoid extreme banners/panoramas that distort resize crops
            if max(orig_w, orig_h) / max(1, min(orig_w, orig_h)) > 3.0:
                continue

            ext = ii.get("extmetadata") or {}
            lic_name = clean_text((ext.get("LicenseShortName") or {}).get("value", ""))
            lic_tier = classify_license(lic_name, permissive_only)
            if not lic_tier:
                continue

            dl_url = ii.get("thumburl") or ii.get("url")
            if not dl_url:
                continue
            try:
                raw = fetch_bytes(dl_url)
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    continue
                with Image.open(BytesIO(raw)) as im:
                    im = im.convert("RGB")
                    if min(im.size) < min_side:
                        continue
                    im.thumbnail((max_side, max_side))
                    w, h = im.size
                    idx = len(rows) + 1
                    out_path = folder / f"{idx:03d}.jpg"
                    im.save(out_path, "JPEG", quality=90)
                seen_hashes.add(digest)
                seen_titles.add(title)
                author = clean_text((ext.get("Artist") or {}).get("value", "")) or "Unknown"
                lic_url = clean_text((ext.get("LicenseUrl") or {}).get("value", ""))
                source_page = ii.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                rows.append({
                    "class": label,
                    "local_path": f"{label}/{idx:03d}.jpg",
                    "title": title,
                    "license": lic_name,
                    "license_tier": lic_tier,
                    "license_url": lic_url,
                    "author": author[:120],
                    "width": w,
                    "height": h,
                    "orig_width": orig_w,
                    "orig_height": orig_h,
                    "category": cat,
                    "source_page": source_page,
                    "download_url": dl_url,
                    "sha256": digest,
                })
                time.sleep(0.1)
            except Exception:
                continue

    print(f"[{label}] Saved {len(rows)}/{per_class} images -> {folder}")
    return rows


def write_docs(out_dir: Path, rows: list[dict], per_class: int) -> None:
    counts: dict[str, int] = {}
    lic_tiers: dict[str, int] = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
        lic_tiers[r["license_tier"]] = lic_tiers.get(r["license_tier"], 0) + 1

    readme = f"""# DIDMI Surface Guard — Starter Image Dataset

Real-world starter dataset ({len(rows)} images across {len(CLASSES)} classes, target {per_class}/class)
collected from Wikimedia Commons using **explicit machine-verified commercial-compatible licenses**
(`CC0`, `Public domain`, `CC BY`, and `CC BY-SA` — no `NC`, `ND`, `FAL`, or watermarked stock previews).

> **Safety & Quality Warning:** This starter set is for **pipeline prototyping, CPU baseline testing,
> and manual curation**. Inspect each class folder and remove any off-angle or ambiguous shots before
> training. Do **not** deploy a model trained solely on this small RGB set for autonomous flight safety.
> Combine with **FloodNet** (`CDLA-Permissive`), **TartanAir V2** (`CC BY 4.0`), **UAVScenes** (`CC BY 4.0`),
> and synthetic RGB+Depth data from simulation before hardware testing.

## Class Counts

"""
    for label in CLASSES:
        readme += f"- `{label}`: {counts.get(label, 0)} images\n"

    readme += f"""
## License Tiers (`manifest.csv` -> `license_tier`)

- `permissive` (`CC0`, `Public domain`, `CC BY`): {lic_tiers.get('permissive', 0)} images
- `share-alike` (`CC BY-SA`): {lic_tiers.get('share-alike', 0)} images (commercial use allowed with attribution; derivative dataset redistribution requires CC BY-SA)

If your legal policy excludes `CC BY-SA` entirely, filter `manifest.csv` where `license_tier == "permissive"` or re-run the collector with `--permissive-only`.

## Files

- `<CLASS>/001.jpg ...` — RGB JPEGs resized so max side <= 640 px
- `manifest.csv` — provenance, SHA-256, license, author, source page, dimensions
- `ATTRIBUTION.md` — per-file attribution list for CC BY / CC BY-SA compliance
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    attr_lines = [
        "# Attribution & License Ledger",
        "",
        "All images come from Wikimedia Commons under the license listed below. Keep this file with the dataset.",
        "",
        "| File | Class | License | Author | Source |",
        "|------|-------|---------|--------|--------|",
    ]
    for r in rows:
        author = r["author"].replace("|", "/")
        attr_lines.append(f"| `{r['local_path']}` | `{r['class']}` | {r['license']} | {author} | {r['source_page']} |")
    (out_dir / "ATTRIBUTION.md").write_text("\n".join(attr_lines) + "\n", encoding="utf-8")


def package_zip(out_dir: Path, zip_path: Path, expected_imgs: int) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(out_dir).as_posix())
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip entry: {bad}"
        jpgs = [n for n in zf.namelist() if n.endswith(".jpg")]
        assert len(jpgs) == expected_imgs, f"Expected {expected_imgs} JPEGs in zip, got {len(jpgs)}"
    print(f"ZIP VERIFIED: {zip_path} ({zip_path.stat().st_size / (1024 * 1024):.2f} MB, {len(jpgs)} images)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect DIDMI Surface Guard images from Wikimedia Commons.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/didmi_surface_dataset"))
    parser.add_argument("--zip-path", type=Path, default=Path("data/raw/didmi-surface-guard-dataset.zip"))
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--min-side", type=int, default=200)
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--permissive-only", action="store_true", help="Exclude CC BY-SA; allow only CC0/PD/CC BY.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    seen_hashes: set[str] = set()
    seen_titles: set[str] = set()

    for label, cats in CLASSES.items():
        all_rows.extend(
            collect_class(
                label=label,
                categories=cats,
                out_dir=args.output_dir,
                per_class=args.per_class,
                min_side=args.min_side,
                max_side=args.max_side,
                permissive_only=args.permissive_only,
                seen_hashes=seen_hashes,
                seen_titles=seen_titles,
            )
        )

    assert all_rows, "No images downloaded."
    manifest_path = args.output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    write_docs(args.output_dir, all_rows, args.per_class)
    if args.zip_path:
        package_zip(args.output_dir, args.zip_path, expected_imgs=len(all_rows))
    print(f"Done. Total={len(all_rows)} images | Manifest={manifest_path}")


if __name__ == "__main__":
    main()
