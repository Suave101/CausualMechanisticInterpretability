# ResNet-56 / CIFAR-10, seed 1 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) + KD20 | 88.0 / 90.2 [70] ft 93.1 | 82.7 / 84.1 [50] ft 91.3 | 60.5 / 61.4 [30] ft 87.8 |
| Taylor-FO + LSQ (budget) + KD20 | 87.2 / 89.4 [70] ft 93.1 | 81.2 / 82.6 [50] ft 91.0 | 55.8 / 56.6 [30] ft 89.2 |
| CHIP + LSQ (budget) + KD20 | 87.4 / 89.4 [70] ft 93.0 | 82.1 / 83.2 [50] ft 91.3 | 61.4 / 62.1 [30] ft 88.8 |
| L1-norm + LSQ (budget) + KD20 | 86.4 / 88.4 [70] ft 92.7 | 80.2 / 81.6 [50] ft 91.9 | 55.4 / 56.4 [30] ft 89.3 |
| ID (QR) + LSQ (budget) + KD20 | 85.8 / 87.6 [70] ft 92.8 | 78.0 / 79.2 [50] ft 91.8 | 55.5 / 56.1 [30] ft 89.5 |
