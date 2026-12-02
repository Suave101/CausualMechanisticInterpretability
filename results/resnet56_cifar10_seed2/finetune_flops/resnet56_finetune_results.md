# ResNet-56 / CIFAR-10, seed 2 (teacher acc 93.58%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) + KD20 | 89.9 / 92.4 [70] ft 93.1 | 83.0 / 84.6 [50] ft 91.7 | 65.3 / 66.0 [30] ft 90.1 |
| Taylor-FO + LSQ (budget) + KD20 | 89.4 / 91.9 [70] ft 93.2 | 81.6 / 83.2 [50] ft 92.5 | 65.4 / 66.3 [30] ft 90.9 |
| CHIP + LSQ (budget) + KD20 | 88.6 / 91.1 [70] ft 93.2 | 79.8 / 81.1 [50] ft 92.0 | 59.8 / 60.3 [30] ft 90.8 |
| L1-norm + LSQ (budget) + KD20 | 89.0 / 91.5 [70] ft 92.9 | 82.6 / 83.8 [50] ft 92.5 | 59.6 / 60.3 [30] ft 90.6 |
| ID (QR) + LSQ (budget) + KD20 | 87.0 / 89.2 [70] ft 93.1 | 77.7 / 79.3 [50] ft 92.2 | 57.9 / 58.8 [30] ft 90.8 |
