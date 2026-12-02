#!/bin/bash
# Locked CIFAR-100 run (user, 2026-12-02 "好的 继续"): the 11-knob CIFAR-100 setting exactly as before (rounding fixed),
# fresh seeds 46-53 never used to choose anything, and two fairer GP baselines next to the user's protocol:
#   gp10          GP-hedge, n_initial 10 = budget (all grid points; the protocol used so far)
#   gp5           GP-hedge, n_initial 5 (5 grid points, then 5 GP steps)
#   gp_warm       GP-hedge warm-started at the textbook ResNet-18 recipe (default, 4 grid points, 5 GP steps)
#   luna_informed gpt-6-luna with prompts/cifar100_arch_informed.txt
# 2 processes per arm (seeds 46-49, 50-53), 2 per GPU on GPUs 0-3.
#   bash cifar_bo/hd/run_locked_c100.sh
set -eu
cd /home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OBJ=cifar100_arch EPOCHS=10
export ROOT=/home/jli199/boptim_scratch/cifar100_arch_locked_1202
while read -r arm seeds gpu; do
  ARM=$arm SEEDS="${seeds//_/ }" GPU=$gpu bash cifar_bo/hd/launch_hd.sh
  sleep 2
done <<'EOF'
gp10 46_47_48_49 0
luna_informed 46_47_48_49 0
gp10 50_51_52_53 1
luna_informed 50_51_52_53 1
gp5 46_47_48_49 2
gp_warm 46_47_48_49 2
gp5 50_51_52_53 3
gp_warm 50_51_52_53 3
EOF
