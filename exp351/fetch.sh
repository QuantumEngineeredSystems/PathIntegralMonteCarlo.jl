#!/bin/bash
# fetch.sh tagsfile : copy the logs of finished jobs listed in the tags file (third column = tag)
dir=$(dirname "$0")/logs; mkdir -p $dir
while read -r a b tag rest; do
  [ -z "$tag" ] && continue
  if [ ! -s $dir/${tag%%_12*}.log ] || ! grep -q "^seed" $dir/${tag%%_12*}.log; then
    if ssh -n -o BatchMode=yes scc "test -f ~/pimc-runs/ci/done/$tag"; then
      ssh -n -o BatchMode=yes scc "cat ~/pimc-runs/ci/logs/$tag.log" > $dir/${tag%%_12*}.log
    fi
  fi
done < "$1"
