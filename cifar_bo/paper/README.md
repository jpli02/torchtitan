# Paper figures

`make_figures.py` draws every figure from the data on disk (run with the `dataprep` environment, which has matplotlib):

    /home/jli199/boptim_scratch/envs/dataprep/bin/python cifar_bo/paper/make_figures.py

Outputs go to `figures/`: a PDF (vector, for LaTeX) and a PNG (preview) per figure, and the plotted numbers as CSV.
The data are the staged Hugging Face exports after the GLM-5.4 regeneration of 2026-12-28/29, the locked CIFAR-100
comparison (`reports/cifar_progress_1205/data/runs.csv`, setting `c100L`) and the ablation table
(`cifar_bo/results/ablation_c100_runs.csv`). Widths follow ICML: 6.75 in (text) and 3.25 in (column).

## Draft captions

**`dataset_diversity` (Method).** Composition of the optimizer-trajectory dataset. The inner ring shows the task
families and the outer ring the 19 tasks, each sized by the number of LLM optimizer runs (10 evaluations each). There are
300 LLM runs (3,000 optimizer steps) by six LLM optimizers over 34 task–network settings with 15 network types, plus 33
GP-hedge runs. CIFAR-100 contributes 17 seeds per LLM; every other setting has one run per LLM.
`dataset_diversity_by_setting` is the same figure with slices sized by settings instead of runs.

**`exp2_task_bars` (Experiment 2).** Best validation score found within 10 evaluations, per task. Where a task has
several networks, the score is averaged over them; for perplexity this is the exponential of the mean loss. The outlined
bar is the best optimizer; ↓ marks metrics where lower is better. Y axes are truncated to show differences. Every setting
has one run per optimizer. CIFAR-100 is the mean of 8 seeds (46–53) on the locked 11-knob setting; GLUE and SuperGLUE
scores are on the official development sets.

**`appendix_heatmap` (Appendix).** Best score for every setting and optimizer. Colour encodes the absolute value within
each metric:
- accuracy on a fixed 50–100 % scale;
- MCC and Pearson on their own scales;
- perplexity on a logarithmic scale;
- darker is always better.

**`ablation_c100` (Experiment: ablation).** Ablation on the locked CIFAR-100 setting (11 knobs, seeds 46–53). Bars
show mean best accuracy after 10 evaluations ± s.e.m. over 8 seeds.
- Knowledge off: the prompt omits the task description, the knob meanings and the instruction to use prior knowledge;
  all else is identical.
- Reasoning off: the provider's reasoning is disabled; gpt-6-luna uses reasoning_effort "none".

The JSON reply keeps its analysis and plan fields in every condition. For Kimi, 6 of 160 calls in the reasoning-off
cells still returned 320–670 reasoning tokens, because one host ignored the setting. The dashed line is GP-hedge.
