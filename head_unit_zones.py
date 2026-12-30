"""
Head-Unit Manual No-Fly Zone (NFZ) & No-Land Zone (NLZ) Manager CLI.
Usage examples:
  python head_unit_zones.py add-nfz --name tower_1 --x 20 --y 0 --radius 3.0 --reason "Radio tower"
  python head_unit_zones.py add-nlz --name roof_pad --x 5 --y 0 --radius 2.5 --reason "Private helipad"
  python head_unit_zones.py list
  python head_unit_zones.py remove --name tower_1
"""
from __future__ import annotations

import argparse
from pathlib import Path

from offline_map_prior import OfflineMapPrior

DEFAULT_ZONES_FILE = Path("runs/head_manual_zones.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="DIDMI Head-Unit Manual NFZ/NLZ Manager")
    parser.add_argument("--file", type=Path, default=DEFAULT_ZONES_FILE, help="Path to manual zones JSONL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_nfz = sub.add_parser("add-nfz", help="Add or update a manual NO_FLY_ZONE")
    p_nfz.add_argument("--name", required=True)
    p_nfz.add_argument("--x", type=float, required=True)
    p_nfz.add_argument("--y", type=float, required=True)
    p_nfz.add_argument("--radius", type=float, required=True)
    p_nfz.add_argument("--min-alt", type=float, default=0.0)
    p_nfz.add_argument("--max-alt", type=float, default=999.0)
    p_nfz.add_argument("--reason", default="Head-unit manual NFZ")

    p_nlz = sub.add_parser("add-nlz", help="Add or update a manual NO_LAND_ZONE")
    p_nlz.add_argument("--name", required=True)
    p_nlz.add_argument("--x", type=float, required=True)
    p_nlz.add_argument("--y", type=float, required=True)
    p_nlz.add_argument("--radius", type=float, required=True)
    p_nlz.add_argument("--reason", default="Head-unit manual NLZ")

    p_rm = sub.add_parser("remove", help="Remove a manual zone by name")
    p_rm.add_argument("--name", required=True)

    sub.add_parser("list", help="List all manual NFZ/NLZ zones")

    args = parser.parse_args()
    mp = OfflineMapPrior()
    mp.load_manual_zones_jsonl(args.file)

    if args.cmd == "add-nfz":
        z = mp.add_no_fly_zone(args.name, (args.x, args.y), args.radius, args.min_alt, args.max_alt, args.reason)
        mp.save_manual_zones_jsonl(args.file)
        print(f"ADDED {z.kind}: {z.name} @ {z.center_xy} r={z.radius_m}m alt=[{z.min_alt_m},{z.max_alt_m}]m -> {args.file}")
    elif args.cmd == "add-nlz":
        z = mp.add_no_land_zone(args.name, (args.x, args.y), args.radius, args.reason)
        mp.save_manual_zones_jsonl(args.file)
        print(f"ADDED {z.kind}: {z.name} @ {z.center_xy} r={z.radius_m}m -> {args.file}")
    elif args.cmd == "remove":
        removed = mp.remove_manual_zone(args.name)
        mp.save_manual_zones_jsonl(args.file)
        print(f"REMOVED '{args.name}': {removed} -> {args.file}")
    elif args.cmd == "list":
        zones = mp.list_manual_zones()
        if not zones:
            print(f"No manual zones in {args.file}")
        for z in zones:
            print(f"- [{z.kind}] {z.name}: center={z.center_xy}, r={z.radius_m}m, alt=[{z.min_alt_m},{z.max_alt_m}]m ({z.reason})")


if __name__ == "__main__":
    main()
