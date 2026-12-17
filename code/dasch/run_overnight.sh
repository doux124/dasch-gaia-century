#!/bin/zsh

set -u
PY=~/venvs/r1-gaia/bin/python
HERE=${0:A:h}
LOGDIR=~/r1-gaia-data/dasch/logs
mkdir -p $LOGDIR
LOG=$LOGDIR/overnight_$(date +%Y-%m-%d_%H%M).log
caffeinate -i -w $$ &

say() { print -r -- "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $LOG; }
net_up() { [[ $(curl -s -m 20 -o /dev/null -w '%{http_code}' https://api.starglass.cfa.harvard.edu/public/) != 000 ]]; }
wait_net() {
  net_up && return
  say "network down (Mac asleep?); waiting for it"
  until net_up; do sleep 120; done
  say "network back"
}

for list in "$@"; do
  name=${list:t:r}
  waited=0
  while [[ ! -f $list ]]; do
    (( waited >= 72 )) && { say "gave up waiting for $list"; continue 2; }
    (( waited == 0 )) && say "waiting for $list to be built"
    sleep 300; (( waited++ ))
  done
  for pass in {1..30}; do
    run=${name}_p$pass
    [[ -f ~/r1-gaia-data/dasch/status/$run.csv ]] && { say "skip $run: status file exists"; continue; }
    wait_net
    say "start $run"
    out=$($PY -I $HERE/fetch_queue.py $list --run $run --workers 2 2>&1 | tee -a $LOG | tail -1)
    say "end $run: $out"
    if [[ $out == *"fetching 0 with"* || ( $out == finished:* && $out == *" 0 errors"* && $out != *STOPPED* ) ]]; then
      break
    fi
    if [[ $out == *STOPPED* ]]; then
      if net_up; then say "DASCH failing; waiting 30 min before pass $((pass + 1))"; sleep 1800; fi
    fi
  done
done
say "all lists done"
