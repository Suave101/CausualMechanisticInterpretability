# ResNet-56 / CIFAR-10, seed 0 (teacher acc 93.48%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) + KD20 | 89.0 / 91.6 [70] ft 93.1 | 81.7 / 83.3 [50] ft 92.1 | 63.9 / 64.8 [30] ft 90.4 |
| Taylor-FO + LSQ (budget) + KD20 | 89.0 / 91.3 [70] ft 92.9 | 80.2 / 81.7 [50] ft 92.3 | 55.8 / 56.4 [30] ft 89.5 |
| CHIP + LSQ (budget) + KD20 | 88.9 / 91.2 [70] ft 93.2 | 79.5 / 80.8 [50] ft 92.2 | 56.8 / 57.7 [30] ft 90.6 |
| L1-norm + LSQ (budget) + KD20 | 89.0 / 91.1 [70] ft 92.8 | 78.2 / 79.3 [50] ft 92.4 | 55.5 / 56.4 [30] ft 88.6 |
| ID (QR) + LSQ (budget) + KD20 | 87.8 / 89.7 [70] ft 93.1 | 76.4 / 77.8 [50] ft 92.4 | 46.9 / 47.5 [30] ft 90.4 |
