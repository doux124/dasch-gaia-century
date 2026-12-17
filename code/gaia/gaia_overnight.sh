#!/bin/zsh

set -u
PY=(~/venvs/r1-gaia/bin/python -I)
G=${0:A:h}
D=~/r1-gaia-data/gaia_dr4
T=~/r1-gaia-data/dasch/targets
TAG=2026-12-02
mkdir -p $D/logs
LOG=$D/logs/gaia_overnight_$(date +%Y-%m-%d_%H%M).log
caffeinate -i -w $$ &
say() { print -r -- "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $LOG; }

step() {
  local name=$1 out=$2; shift 2
  [[ -f $out ]] && { say "$name: already done"; return 0; }
  for try in 1 2 3 4 5 6 7 8; do
    say "$name: try $try"
    "$@" >> $LOG 2>&1 && [[ -f $out ]] && { say "$name: done"; return 0; }
    say "$name: failed; waiting 15 min"
    sleep 900
  done
  say "$name: gave up"; return 1
}

tier_a2() {
  step "A2 pull" $D/tier_a2_stats_$TAG.parquet $PY $G/pull_sliced.py $G/tier_a2_single_dip.sql --out tier_a2_stats_$TAG --level 0 --max-level 3 || return 1
  step "A2 cut" $D/tier_a2_sel_$TAG.parquet $PY $G/tier_a2_select.py $D/tier_a2_stats_$TAG.parquet --out tier_a2_sel_$TAG --cap 20000 || return 1
  step "A2 positions" $D/tier_a2_pos_$TAG.parquet $PY $G/positions_by_id.py $D/tier_a2_sel_$TAG.parquet --out tier_a2_pos_$TAG --batch 3000 || return 1
  step "A2 list" $T/tier_a2_$TAG.csv $PY $G/make_dasch_targets.py $D/tier_a2_sel_$TAG.parquet $T/tier_a2_$TAG.csv --tier A2 --gmag median_mag_g_fov --positions $D/tier_a2_pos_$TAG.parquet
}

tier_b() {
  step "B pull" $D/tier_b_stats_$TAG.parquet $PY $G/run_adql.py $G/tier_b_lpv.sql --out tier_b_stats_$TAG --param lo=0 --param hi=7000000000000000000 || return 1
  step "B cut" $D/tier_b_sel_$TAG.parquet $PY $G/tier_b_select.py $D/tier_b_stats_$TAG.parquet --out tier_b_sel_$TAG --amp 0.2 || return 1
  step "B positions" $D/tier_b_pos_$TAG.parquet $PY $G/positions_by_id.py $D/tier_b_sel_$TAG.parquet --out tier_b_pos_$TAG --batch 3000 || return 1
  step "B list" $T/tier_b_$TAG.csv $PY $G/make_dasch_targets.py $D/tier_b_sel_$TAG.parquet $T/tier_b_$TAG.csv --tier B --gmag model_g_mean_mag --positions $D/tier_b_pos_$TAG.parquet
}

say "start"
tier_b || say "Tier B stopped early"
tier_a2 || say "Tier A2 stopped early"
say "finished"
