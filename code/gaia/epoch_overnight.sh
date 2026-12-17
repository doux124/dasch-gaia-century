#!/bin/zsh
set -u
PY=(~/venvs/r1-gaia/bin/python -I)
G=${0:A:h}
T=~/r1-gaia-data/dasch/targets
LOG=~/r1-gaia-data/gaia_dr4/logs/epoch_overnight_$(date +%Y-%m-%d_%H%M).log
caffeinate -i -w $$ &
say() { print -r -- "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $LOG; }
for tier in a1 a2; do
  list=$T/tier_${tier}_2026-12-02.csv
  waited=0
  while [[ ! -f $list ]]; do
    (( waited >= 120 )) && { say "gave up waiting for $list"; continue 2; }
    sleep 300; (( waited++ ))
  done
  for try in 1 2 3 4 5 6 7 8; do
    say "tier $tier: try $try"
    $PY $G/fetch_epoch_photometry.py $list --run tier_${tier}_2026-12-02_b500 --batch 500 >> $LOG 2>&1 && { say "tier $tier: done"; break; }
    say "tier $tier: failed; waiting 15 min"; sleep 900
  done
done
say "finished"
