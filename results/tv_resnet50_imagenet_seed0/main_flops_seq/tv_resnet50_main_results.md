# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 47.4 / 51.9 [56] | 31.9 / 34.7 [46] | 14.7 / 15.8 [37] |
| Causal + LSQ + budget (s=0.3) | 40.0 / 43.5 [56] | 20.6 / 22.1 [46] | 10.5 / 11.2 [37] |
| Causal + LSQ | 52.4 / 58.1 [56] | 35.4 / 38.7 [46] | 21.5 / 23.2 [37] |
| Causal + budget | 44.4 / 48.7 [56] | 17.7 / 18.9 [46] | 9.7 / 10.4 [37] |
| Causal (fold) | 51.1 / 56.6 [56] | 34.1 / 37.1 [46] | 20.1 / 21.7 [37] |
| Top-score + LSQ (uniform) | 55.6 / 62.1 [56] | 41.8 / 45.8 [46] | 27.6 / 30.1 [37] |
| k-means + LSQ | 48.7 / 53.9 [56] | 33.0 / 35.9 [46] | 21.2 / 22.8 [37] |
| Random + LSQ | 50.3 / 55.6 [56] | 33.3 / 36.2 [46] | 19.1 / 20.7 [37] |
