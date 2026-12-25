#!/bin/bash
# waitall.sh tagsfile pattern : wait (cap 90 min) until all tags matching the pattern have a done file
end=$(( $(date +%s) + 5400 ))
tags=$(awk -v p="$2" '$3 ~ p {print $3}' "$1")
while [ $(date +%s) -lt $end ]; do
  all=1
  for t in $tags; do
    ssh -n -o BatchMode=yes scc "test -f ~/pimc-runs/ci/done/$t" 2>/dev/null || { all=0; break; }
  done
  [ $all = 1 ] && { echo ALLDONE; exit 0; }
  sleep 60
done
echo TIMEOUT
