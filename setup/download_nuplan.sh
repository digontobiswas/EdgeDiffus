#!/bin/bash
# Fetch only the nuPlan archives that are missing (see scripts/check_data.py).
# Login node only (compute nodes have no internet). Long: run it detached, e.g.
#   nohup bash setup/download_nuplan.sh > $EDGEDIFFUS_WORK/download.log 2>&1 &
#
# Options
#   --dry-run          list what would be downloaded, with sizes, and stop
#   --mark ARCHIVE     record ARCHIVE as already extracted (no download), e.g.
#                      when the .db files were copied in from elsewhere
#   KEEP_ZIPS=1        keep the .zip files after extraction (default: delete)
#
# Layout produced (what nuplan-devkit and the teacher's scripts expect):
#   $NUPLAN_MAPS_ROOT/{nuplan-maps-v1.0.json, <city>/<version>/map.gpkg}
#   $NUPLAN_DATA_ROOT/nuplan-v1.1/splits/mini/*.db
#   $NUPLAN_DATA_ROOT/nuplan-v1.1/trainval/*.db   (train cities + val)
#   $NUPLAN_DATA_ROOT/nuplan-v1.1/test/*.db
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

URL="https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1"
DL="$NUPLAN_DATA_ROOT/_downloads"
MARKERS="$NUPLAN_DATA_ROOT/.edgediffus_markers"
mkdir -p "$DL" "$MARKERS" "$NUPLAN_MAPS_ROOT"

dest_for() {
    case "$1" in
        nuplan-maps-v1.1.zip) echo "$NUPLAN_MAPS_ROOT" ;;
        nuplan-v1.1_mini.zip) echo "$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/mini" ;;
        nuplan-v1.1_test.zip) echo "$NUPLAN_DATA_ROOT/nuplan-v1.1/test" ;;
        *) echo "$NUPLAN_DATA_ROOT/nuplan-v1.1/trainval" ;;
    esac
}

if [ "${1:-}" = "--mark" ]; then
    touch "$MARKERS/$2.done"
    echo "marked $2 as present"
    exit 0
fi

python3 "$EDGEDIFFUS_HOME/scripts/check_data.py" --json "$DL/status.json"
MISSING=$(python3 -c "import json;print(' '.join(json.load(open('$DL/status.json'))['missing']))")
if [ -z "$MISSING" ]; then
    echo "nothing to download"
    exit 0
fi

echo
echo "archive sizes:"
for a in $MISSING; do
    size=$(curl -sI "$URL/$a" | awk 'tolower($1)=="content-length:"{printf "%.1f GB", $2/1e9}')
    echo "  $a  ${size:-unknown}"
done
df -h "$NUPLAN_DATA_ROOT" | tail -1 | awk '{print "free on this filesystem: " $4}'
command -v myquota >/dev/null && myquota || true
[ "${1:-}" = "--dry-run" ] && exit 0

for a in $MISSING; do
    dest=$(dest_for "$a")
    echo
    echo "== $a -> $dest"
    wget -c --progress=dot:giga -O "$DL/$a" "$URL/$a"
    tmp="$DL/extract_${a%.zip}"
    rm -rf "$tmp" && mkdir -p "$tmp" "$dest"
    # -DD: files get the date they arrived here, not the archive's 2021 dates, so a
    # scratch purge that goes by file age does not see them as years old.
    unzip -q -o -DD "$DL/$a" -d "$tmp"
    if [ "$a" = "nuplan-maps-v1.1.zip" ]; then
        json=$(find "$tmp" -name 'nuplan-maps-v1.0.json' | head -1)
        [ -n "$json" ] || { echo "maps json not found in $a"; exit 1; }
        cp -rn "$(dirname "$json")"/. "$dest"/
    else
        n=$(find "$tmp" -name '*.db' | wc -l)
        [ "$n" -gt 0 ] || { echo "no .db files in $a"; exit 1; }
        find "$tmp" -name '*.db' -exec mv -n {} "$dest"/ \;
        echo "moved $n .db files"
    fi
    rm -rf "$tmp"
    touch "$MARKERS/$a.done"
    [ "${KEEP_ZIPS:-0}" = "1" ] || rm -f "$DL/$a"
done
echo
python3 "$EDGEDIFFUS_HOME/scripts/check_data.py"
