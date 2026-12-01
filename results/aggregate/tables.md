# Aggregated results

## ResNet-56 / CIFAR-10 — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 30 | 50 | 70 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 89.5 [70] | 79.6 [50] | 59.4 [30] | 1 | ours |

## Cost (wall-clock seconds, mean ± std over runs)

### resnet56|cifar10

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 18.94 | 1 |
| causal:budget | 1518.10 ± 2629.43 | 3 |
| causal:eval | 17.65 ± 0.15 | 3 |
| causal:recal | 17.30 ± 0.16 | 3 |
| causal:repair | 0.09 ± 0.03 | 3 |
| causal:select | 0.00 ± 0.00 | 3 |
| fingerprints | 16.52 | 1 |
| scores_causal | 26.50 | 1 |
| sensitivity_profile | 4508.86 | 1 |

