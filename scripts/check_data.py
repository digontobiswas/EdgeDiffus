"""Report which nuPlan pieces, caches and teacher files are already on disk.

Standard library only, so it runs with the system python3 on the login node:

    source setup/env.sh && python3 scripts/check_data.py [--json status.json]

Looks in NUPLAN_DATA_ROOT / NUPLAN_MAPS_ROOT and, for data shared by others,
in every directory listed in NUPLAN_SEARCH_PATHS (colon separated). Prints a
table and writes the list of missing archives that setup/download_nuplan.sh
will fetch (nothing already present is downloaded again).
"""

import argparse
import glob
import json
import os
import sys

MAP_CITIES = ["sg-one-north", "us-ma-boston", "us-nv-las-vegas-strip", "us-pa-pittsburgh-hazelwood"]

# archive name -> (destination relative to NUPLAN_DATA_ROOT, minimum .db count to call it present)
# Minimum counts are deliberately loose: they only decide "present vs missing".
ARCHIVES = {
    "nuplan-v1.1_mini.zip": ("nuplan-v1.1/splits/mini", 50),
    "nuplan-v1.1_val.zip": ("nuplan-v1.1/trainval", None),
    "nuplan-v1.1_test.zip": ("nuplan-v1.1/test", 50),
    "nuplan-v1.1_train_boston.zip": ("nuplan-v1.1/trainval", None),
    "nuplan-v1.1_train_pittsburgh.zip": ("nuplan-v1.1/trainval", None),
    "nuplan-v1.1_train_singapore.zip": ("nuplan-v1.1/trainval", None),
}
for i in range(1, 7):
    ARCHIVES[f"nuplan-v1.1_train_vegas_{i}.zip"] = ("nuplan-v1.1/trainval", None)

# Log-name prefixes are dates, not cities, so train archives sharing trainval/ are
# tracked with marker files written by download_nuplan.sh after a successful unzip.
MARKER_DIR = ".edgediffus_markers"


def count_db(path: str) -> int:
    return len(glob.glob(os.path.join(path, "*.db"))) if os.path.isdir(path) else 0


def maps_ok(root: str) -> bool:
    if not os.path.isfile(os.path.join(root, "nuplan-maps-v1.0.json")):
        return False
    return all(glob.glob(os.path.join(root, city, "*", "map.gpkg")) for city in MAP_CITIES)


def find_existing(data_root: str, rel: str, search: list) -> str:
    for base in [data_root] + search:
        cand = os.path.join(base, rel)
        if count_db(cand) > 0:
            return cand
    return ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", default=None, help="write the status as JSON here")
    p.add_argument("--want", default=os.environ.get("NUPLAN_WANT", ""),
                   help="comma-separated archives you need (default: NUPLAN_WANT from env.sh)")
    args = p.parse_args()

    data_root = os.environ.get("NUPLAN_DATA_ROOT")
    maps_root = os.environ.get("NUPLAN_MAPS_ROOT")
    if not data_root or not maps_root:
        sys.exit("NUPLAN_DATA_ROOT / NUPLAN_MAPS_ROOT not set: run `source setup/env.sh` first")
    search = [s for s in os.environ.get("NUPLAN_SEARCH_PATHS", "").split(":") if s]
    want = [w.strip() for w in args.want.split(",") if w.strip()] or list(ARCHIVES)

    status = {"maps": {}, "archives": {}, "caches": {}, "teacher": {}, "missing": []}
    print(f"NUPLAN_DATA_ROOT = {data_root}\nNUPLAN_MAPS_ROOT = {maps_root}")
    if search:
        print(f"also searching: {search}")

    maps_found = next((m for m in [maps_root] + [os.path.join(s, "maps") for s in search] if maps_ok(m)), "")
    status["maps"] = {"present": bool(maps_found), "path": maps_found}
    print(f"\n{'maps':40s} {'present at ' + maps_found if maps_found else 'MISSING'}")
    if not maps_found:
        status["missing"].append("nuplan-maps-v1.1.zip")

    markers = os.path.join(data_root, MARKER_DIR)
    for name in want:
        rel, min_db = ARCHIVES[name]
        marker = os.path.isfile(os.path.join(markers, name + ".done"))
        where = find_existing(data_root, rel, search)
        n = count_db(where) if where else 0
        dl = os.path.join(data_root, "_downloads")
        busy = os.path.exists(os.path.join(dl, name)) or os.path.exists(os.path.join(dl, "extract_" + name[:-4]))
        if min_db is not None:           # an archive still being fetched or unpacked is not "present"
            present = marker or (n >= min_db and not busy)
        else:
            present = marker
        status["archives"][name] = {"present": present, "path": where, "db_files_in_dir": n, "marker": marker}
        note = f"present ({n} .db in {where})" if present else (
            f"not confirmed ({n} .db in {where or rel}; no marker)" if n else "MISSING")
        print(f"{name:40s} {note}")
        if not present:
            status["missing"].append(name)

    cache = os.environ.get("EDGEDIFFUS_CACHE", "")
    for split in ("train", "val14", "test14-hard", "mini"):
        d = os.path.join(cache, split)
        n = len(glob.glob(os.path.join(d, "*.npz"))) if os.path.isdir(d) else 0
        listed = os.path.isfile(os.path.join(d, "list.json"))
        status["caches"][split] = {"npz": n, "list": listed}
        print(f"{'cache/' + split:40s} {n} .npz{' + list.json' if listed else ''}")

    tdir = os.environ.get("TEACHER_DIR", "")
    for f in ("args.json", "model.pth"):
        ok = os.path.isfile(os.path.join(tdir, f))
        status["teacher"][f] = ok
        print(f"{'teacher/' + f:40s} {'present' if ok else 'MISSING'}")

    print("\nto download: " + (", ".join(status["missing"]) if status["missing"] else "nothing"))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(status, fh, indent=2)


if __name__ == "__main__":
    main()
