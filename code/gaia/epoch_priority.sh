#!/bin/zsh
set -u
PY=(~/venvs/r1-gaia/bin/python -I)
G=${0:A:h}
LIST=~/r1-gaia-data/dasch/targets/epoch_priority_2026-12-07.csv
LOG=~/r1-gaia-data/gaia_dr4/logs/epoch_priority_$(date +%Y-%m-%d_%H%M).log
caffeinate -i -w $$ &
say() { print -r -- "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $LOG; }
for try in 1 2 3 4 5 6 7 8 9 10; do
  say "try $try"
  $PY $G/fetch_epoch_photometry.py $LIST --run epoch_priority_2026-12-07_b5 --batch 5 --workers 2 >> $LOG 2>&1 && { say "done"; exit 0; }
  if tail -5 $LOG | grep -q SessionExpired; then say "login expired: run gaia_login.py, then restart"; exit 1; fi
  say "failed; waiting 15 min"; sleep 900
done
say "gave up after 10 tries"
