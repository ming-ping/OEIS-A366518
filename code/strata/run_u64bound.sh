#!/bin/sh
# Evaluate the u64 fallback bound over all 6212^2 pairs (a,b) as ten chunks.
# Prints the global maximum; the recorded value is 28850448302080000 = 2.885e16.
set -e
cd "$(dirname "$0")"
tmp=$(mktemp)
for i in 0 1 2 3 4 5 6 7 8 9; do ./u64bound "$i" 10 >> "$tmp" & done
wait
sort -nr "$tmp" | head -1
rm -f "$tmp"
