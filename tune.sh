#!/usr/bin/env bash
# Hyper-parameter tuning. All runs of one algorithm get the same budget (REINFORCE 1M,
# A2C 2M agent steps) so they are comparable; the best setting is then trained with a
# 5M-step cap (on-policy methods need more samples than DQN's 2M cap).
#   bash tune.sh reinforce      # Member A
#   bash tune.sh a2c            # Member B
# Re-running after a disconnect resumes each unfinished run (finished runs are skipped).
set -e
WHAT=${1:-all}
OUT=${OUT:-runs}
B=1000000

run () {   # skip runs that already finished
  local script=$1 name=$2; shift 2
  if [[ -f $OUT/$name/model.pt ]]; then echo "skip $name (done)"; return; fi
  python $script --out $OUT --name $name --max-steps $B "$@"
}

if [[ $WHAT == reinforce || $WHAT == all ]]; then
  run reinforce.py rf_base                          # Adam 1e-4 (= DQN), batch 8 games, normalised returns
  run reinforce.py rf_lr5e-4     --lr 5e-4
  run reinforce.py rf_reset      --reset-on-point 1  # return restarts at every point
  run reinforce.py rf_entropy    --entropy-coef 0.01
  run reinforce.py rf_nonorm     --normalize-returns 0   # no baseline -> higher variance
fi

if [[ $WHAT == a2c || $WHAT == all ]]; then
  B=2000000   # A2C barely leaves -19 in 1M steps, so it gets 2M per tuning run
  run a2c.py a2c_base                                # 16 envs, 5 steps, RMSprop 7e-4, ent 0.01
  run a2c.py a2c_lr2.5e-4        --lr 2.5e-4
  run a2c.py a2c_nsteps20        --n-steps 20
  run a2c.py a2c_ent0            --entropy-coef 0
  run a2c.py a2c_envs8           --n-envs 8
fi