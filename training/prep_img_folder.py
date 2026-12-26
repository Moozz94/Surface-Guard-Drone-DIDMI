"""
Prep script for unlabeled multi-object UAV/synthetic frames (e.g. data/raw/IMG/).
Converts RGBA PNGs to RGB, assigns leak-free sequence split groups, writes img_manifest.csv,
and optionally slices non-overlapping RGB tiles for sorting/labeling.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from PIL import Image


def seq_group(name: str) -> str:
    if name.lower().endswith(".png"):
        return "img_synth_nadir_png"
    if name.startswith("frame_2_"):
        return "img_uav_seq2"
    if name.startswith("frame_3_"):
        return "img_uav_seq3"
    return "img_uav_seq1"


def main() -> None:
    ap = argparse.ArgumentParser(description="Index and optionally tile data/raw/IMG/")
    ap.add_argument("--src-dir", required=True, type=Path, help="Folder of PNG/JPG frames")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output folder for manifest/tiles")
    ap.add_argument("--tile-size", type=int, default=384, help="Square tile size in pixels")
    ap.add_argument("--save-tiles", action="store_true", help="Write cropped RGB JPG tiles")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(args.src_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        grp = seq_group(p.name)
        with Image.open(p) as im:
            orig_mode = im.mode
            rgb = im.convert("RGB")
            w, h = rgb.size
            n_tiles = 0
            if args.save_tiles:
                grp_out = args.out_dir / grp
                grp_out.mkdir(parents=True, exist_ok=True)
                for y in range(0, h - args.tile_size + 1, args.tile_size):
                    for x in range(0, w - args.tile_size + 1, args.tile_size):
                        rgb.crop((x, y, x + args.tile_size, y + args.tile_size)).save(
                            grp_out / f"{p.stem}_x{x}_y{y}.jpg", quality=92
                        )
                        n_tiles += 1
        rows.append([p.name, grp, orig_mode, w, h, n_tiles])

    manifest_path = args.out_dir / "img_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "split_group", "orig_mode", "width", "height", "tiles_written"])
        wr.writerows(rows)
    print(f"Indexed {len(rows)} files -> {manifest_path} (save_tiles={args.save_tiles})")


if __name__ == "__main__":
    main()
