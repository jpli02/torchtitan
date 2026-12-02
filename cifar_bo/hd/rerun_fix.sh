#!/bin/bash
# Rerun, with the rounding fix of commit 3e588b63, the two arms whose evaluations the old decode changed (GP-hedge: 19 of 40
# per setting; gpt-6-luna on the shipped prompt: 1-4 of 40, which changes everything after them) in the three 11-knob
# settings, same seeds 42-45. The unaffected arms (luna_informed, random) were copied into the same *_fix roots.
#   bash cifar_bo/hd/rerun_fix.sh
set -eu
cd /home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=/home/jli199/boptim_scratch
while read -r obj epochs root arm seeds gpu; do
  OBJ=$obj EPOCHS=$epochs ROOT=$S/$root ARM=$arm SEEDS="${seeds//_/ }" GPU=$gpu bash cifar_bo/hd/launch_hd.sh
  sleep 2
done <<'EOF'
cifar_arch 10 cifar_arch_1125_fix gp10 42_43 0
cifar_arch 10 cifar_arch_1125_fix gp10 44_45 0
cifar100_arch 10 cifar100_arch_1126_fix gp10 42_43 0
cifar100_arch 10 cifar100_arch_1126_fix gp10 44_45 1
cifar_arch 8 cifar_arch_8ep_1130_fix gp10 42_43 1
cifar_arch 8 cifar_arch_8ep_1130_fix gp10 44_45 1
cifar_arch 10 cifar_arch_1125_fix luna_default 42_43 2
cifar_arch 10 cifar_arch_1125_fix luna_default 44_45 2
cifar100_arch 10 cifar100_arch_1126_fix luna_default 42_43 2
cifar100_arch 10 cifar100_arch_1126_fix luna_default 44_45 3
cifar_arch 8 cifar_arch_8ep_1130_fix luna_default 42_43 3
cifar_arch 8 cifar_arch_8ep_1130_fix luna_default 44_45 3
EOF
