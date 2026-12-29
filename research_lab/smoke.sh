#!/bin/sh
set -eu
cd "$(dirname "$0")"
python_bin=${1:-python3}
tmp=$(mktemp -d)
"$python_bin" -m unittest discover
for market in KR US UPBIT; do
    "$python_bin" test_walkforward.py "$tmp/$market.json" "$market"
    "$python_bin" walkforward.py "$tmp/$market.json" "$tmp/$market-report.json"
    "$python_bin" walkforward.py "$tmp/$market.json" "$tmp/$market-labels.json" --labels
    echo "$market synthetic smoke passed"
done
echo "Synthetic output only: $tmp"
