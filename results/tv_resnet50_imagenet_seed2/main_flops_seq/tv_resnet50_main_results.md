# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 52.7 / 58.2 [56] | 29.6 / 32.0 [46] | 13.0 / 14.1 [37] |
| Causal + LSQ + budget (s=0.3) | 38.4 / 41.7 [56] | 22.7 / 24.5 [46] | 10.9 / 11.6 [37] |
| Causal + LSQ | 52.7 / 58.2 [56] | 35.6 / 38.8 [46] | 21.6 / 23.2 [37] |
| Causal + budget | 40.6 / 44.0 [56] | 19.3 / 20.8 [46] | 10.5 / 11.2 [37] |
| Causal (fold) | 51.5 / 56.9 [56] | 33.9 / 36.9 [46] | 20.4 / 21.8 [37] |
| Top-score + LSQ (uniform) | 55.2 / 61.4 [56] | 41.0 / 44.7 [46] | 27.0 / 29.0 [37] |
| k-means + LSQ | 48.3 / 53.3 [56] | 32.3 / 35.1 [46] | 20.4 / 22.0 [37] |
| Random + LSQ | 51.6 / 56.8 [56] | 32.9 / 35.6 [46] | 19.3 / 20.7 [37] |
