
### CIFAR, no seq refit

| setting | teacher | target | old `main_flops` | fixA `main_flops_fixA` | fixB `main_flops_fixB` | pbn `main_flops_pbn` | pbn−old | pbn−fixA | fixA−old |
|---|---|---|---|---|---|---|---|---|---|
| resnet56/cifar10 | 93.63 | 30 | 88.98 ± 0.95 | 89.62 ± 0.77 | — | 90.09 ± 0.99 | +1.11 | +0.48 | +0.64 |
| resnet56/cifar10 | 93.63 | 50 | 82.47 ± 0.70 | 83.95 ± 1.70 | — | 83.76 ± 2.02 | +1.28 | -0.19 | +1.48 |
| resnet56/cifar10 | 93.63 | 70 | 63.26 ± 2.47 | 60.12 ± 3.58 | — | 60.28 ± 8.50 | -2.98 | +0.16 | -3.14 |
| resnet56/cifar100 | 71.00 | 30 | 57.85 ± 3.72 | 60.36 ± 1.63 | — | 57.99 ± 1.54 | +0.14 | -2.37 | +2.51 |
| resnet56/cifar100 | 71.00 | 50 | 40.64 ± 5.82 | 44.78 ± 3.62 | — | 39.68 ± 3.65 | -0.96 | -5.10 | +4.14 |
| resnet56/cifar100 | 71.00 | 70 | 14.29 ± 1.34 | 11.38 ± 1.07 | — | 12.37 ± 3.15 | -1.92 | +0.99 | -2.91 |
| vgg16/cifar10 | 93.28 | 30 | 91.64 ± 0.45 | 91.80 ± 0.30 | — | 92.15 ± 0.14 | +0.51 | +0.35 | +0.16 |
| vgg16/cifar10 | 93.28 | 50 | 90.94 ± 0.25 | 90.80 ± 0.60 | — | 91.23 ± 0.28 | +0.29 | +0.43 | -0.14 |
| vgg16/cifar10 | 93.28 | 70 | 87.00 ± 0.30 | 87.01 ± 0.58 | — | 87.34 ± 0.58 | +0.34 | +0.32 | +0.01 |
| vgg16/cifar100 | 72.72 | 30 | 66.28 ± 0.22 | 66.58 ± 0.16 | — | 66.47 ± 0.57 | +0.18 | -0.11 | +0.30 |
| vgg16/cifar100 | 72.72 | 50 | 61.88 ± 0.89 | 62.27 ± 0.69 | — | 61.27 ± 0.90 | -0.62 | -1.00 | +0.39 |
| vgg16/cifar100 | 72.72 | 70 | 50.64 ± 1.02 | 50.64 ± 1.02 | — | 48.83 ± 2.91 | -1.81 | -1.81 | +0.00 |
| resnet18/cifar10 | 94.86 | 30 | 93.10 ± 0.09 | 93.18 ± 0.33 | — | 92.71 ± 0.21 | -0.39 | -0.47 | +0.08 |
| resnet18/cifar10 | 94.86 | 50 | 90.97 ± 1.26 | 91.41 ± 0.64 | — | 90.23 ± 1.38 | -0.74 | -1.18 | +0.44 |
| resnet18/cifar10 | 94.86 | 70 | 87.17 ± 0.75 | 85.56 ± 0.60 | — | 87.70 ± 0.25 | +0.53 | +2.14 | -1.61 |

### CIFAR, with seq refit

| setting | teacher | target | old `main_flops_seq` | fixA `main_flops_seq_fixA` | fixB `main_flops_seq_fixB` | pbn `main_flops_seq_pbn` | pbn−old | pbn−fixA | fixA−old |
|---|---|---|---|---|---|---|---|---|---|
| resnet56/cifar10 | 93.63 | 30 | 92.30 ± 0.16 | 92.42 ± 0.23 | — | 92.98 ± 0.10 | +0.68 | +0.56 | +0.12 |
| resnet56/cifar10 | 93.63 | 50 | 90.11 ± 0.24 | 90.10 ± 0.60 | — | 90.49 ± 0.62 | +0.38 | +0.38 | -0.00 |
| resnet56/cifar10 | 93.63 | 70 | 84.73 ± 0.20 | 80.82 ± 0.54 | — | 83.44 ± 3.18 | -1.29 | +2.62 | -3.91 |
| resnet56/cifar100 | 71.00 | 30 | 68.42 ± 0.23 | 68.28 ± 0.31 | — | 68.49 ± 0.59 | +0.07 | +0.21 | -0.14 |
| resnet56/cifar100 | 71.00 | 50 | 62.85 ± 0.52 | 61.69 ± 0.81 | — | 62.88 ± 0.32 | +0.02 | +1.18 | -1.16 |
| resnet56/cifar100 | 71.00 | 70 | 44.06 ± 1.37 | 38.52 ± 0.26 | — | 41.67 ± 2.37 | -2.39 | +3.15 | -5.54 |
| vgg16/cifar10 | 93.28 | 30 | 92.89 ± 0.03 | 92.95 ± 0.10 | — | 93.26 ± 0.12 | +0.37 | +0.31 | +0.06 |
| vgg16/cifar10 | 93.28 | 50 | 92.51 ± 0.18 | 92.45 ± 0.05 | — | 92.69 ± 0.10 | +0.19 | +0.24 | -0.05 |
| vgg16/cifar10 | 93.28 | 70 | 90.50 ± 0.19 | 90.15 ± 0.19 | — | 90.76 ± 0.64 | +0.26 | +0.61 | -0.35 |
| vgg16/cifar100 | 72.72 | 30 | 70.55 ± 0.43 | 70.77 ± 0.26 | — | 70.78 ± 0.31 | +0.23 | +0.01 | +0.22 |
| vgg16/cifar100 | 72.72 | 50 | 66.76 ± 0.44 | 67.18 ± 0.26 | — | 66.70 ± 0.33 | -0.06 | -0.47 | +0.41 |
| vgg16/cifar100 | 72.72 | 70 | 52.98 ± 0.70 | 52.98 ± 0.70 | — | 53.00 ± 2.72 | +0.01 | +0.01 | +0.00 |
| resnet18/cifar10 | 94.86 | 30 | 94.56 ± 0.05 | 94.39 ± 0.07 | — | 94.61 ± 0.19 | +0.06 | +0.22 | -0.17 |
| resnet18/cifar10 | 94.86 | 50 | 93.49 ± 0.51 | 93.50 ± 0.24 | — | 93.25 ± 0.29 | -0.24 | -0.25 | +0.01 |
| resnet18/cifar10 | 94.86 | 70 | 91.61 ± 0.22 | 90.14 ± 0.29 | — | 91.62 ± 0.10 | +0.01 | +1.48 | -1.47 |

### ResNet-50 / ImageNet, no seq refit

| target | old `main_flops` | fixA `main_flops_fixA` | fixB `main_flops_fixB` | fixC (DP) `main_flops_fixC` | pbn `main_flops_pbn` | pbn−old | pbn−fixA |
|---|---|---|---|---|---|---|---|
| 44 | 48.54 ± 0.30 | 64.58 ± 0.33 | 64.21 ± 0.50 | 64.79 ± 0.17 | 66.21 ± 0.33 | +17.66 | +1.63 |
| 54 | 25.83 ± 3.09 | 52.25 ± 1.39 | 51.29 ± 1.34 | 52.13 ± 0.79 | 53.25 ± 0.44 | +27.42 | +0.99 |
| 63 | 6.92 ± 0.97 | 32.45 ± 0.71 | 31.74 ± 0.49 | 30.48 ± 0.39 | 32.16 ± 0.30 | +25.23 | -0.29 |
teacher: 76.15 ± 0.00

### ResNet-50 / ImageNet, with seq refit

| target | old `main_flops_seq` | fixA `main_flops_seq_fixA` | fixB `main_flops_seq_fixB` | fixC (DP) `main_flops_seq_fixC` | pbn `main_flops_seq_pbn` | pbn−old | pbn−fixA |
|---|---|---|---|---|---|---|---|
| 44 | 50.75 ± 2.90 | 64.48 ± 0.85 | 64.59 ± 0.55 | 64.30 ± 0.32 | 66.54 ± 0.24 | +15.80 | +2.06 |
| 54 | 30.45 ± 1.28 | 51.10 ± 0.63 | 50.68 ± 0.65 | 50.89 ± 0.08 | 52.18 ± 0.21 | +21.73 | +1.08 |
| 63 | 14.01 ± 0.85 | 31.10 ± 0.76 | 32.19 ± 0.90 | 31.95 ± 0.04 | 31.64 ± 0.66 | +17.63 | +0.53 |
teacher: 76.15 ± 0.00

### deit_s / ImageNet, mlp budget, no seq refit

| target | old `vit_mlp` | fixA `vit_mlp_fixA` | fixB `vit_mlp_fixB` | pbn `vit_mlp_pbn` | pbn_min03 `vit_mlp_pbn_min03` |
|---|---|---|---|---|---|
| 20 | 78.63 ± 0.01 | 78.60 ± 0.07 | 78.60 ± 0.07 | 78.52 ± 0.07 | 78.52 ± 0.07 |
| 30 | 76.01 ± 0.18 | 76.09 ± 0.10 | 76.01 ± 0.18 | 75.95 ± 0.15 | 75.97 ± 0.17 |
| 40 | 69.88 ± 0.46 | 70.75 ± 0.37 | 70.03 ± 0.41 | 70.34 ± 0.38 | 70.62 ± 0.36 |
| 50 | 59.28 ± 2.48 | 66.03 ± 1.68 | 59.28 ± 2.48 | 59.25 ± 1.25 | 65.59 ± 1.46 |
| 60 | 51.28 ± 4.74 | 59.50 ± 1.11 | 52.55 ± 3.56 | 50.63 ± 2.89 | 59.60 ± 0.83 |
teacher: 79.83 ± 0.00

### deit_s / ImageNet, mlp budget, with seq refit

| target | old `vit_mlp_seq` | pbn `vit_mlp_seq_pbn` | pbn_min03 `vit_mlp_seq_pbn_min03` |
|---|---|---|---|
| 20 | 78.40 ± 0.12 | 78.37 ± 0.10 | 78.37 ± 0.10 |
| 30 | 73.77 ± 0.42 | 73.64 ± 0.19 | 73.74 ± 0.26 |
| 40 | 57.79 ± 2.48 | 59.89 ± 0.90 | 61.63 ± 0.82 |
| 50 | 34.13 ± 5.93 | 33.66 ± 5.26 | 51.91 ± 2.12 |
| 60 | 23.14 ± 7.54 | 21.38 ± 4.90 | 46.30 ± 2.16 |
teacher: 79.83 ± 0.00

### deit_b / ImageNet, mlp budget, no seq refit

| target | old `vit_mlp` | fixA `vit_mlp_fixA` | fixB `vit_mlp_fixB` | pbn `vit_mlp_pbn` | pbn_min03 `vit_mlp_pbn_min03` |
|---|---|---|---|---|---|
| 20 | 81.74 ± 0.07 | 81.74 ± 0.07 | 81.74 ± 0.07 | 81.76 ± 0.02 | 81.76 ± 0.02 |
| 30 | 81.43 ± 0.08 | 81.40 ± 0.06 | 81.43 ± 0.08 | 81.42 ± 0.01 | 81.41 ± 0.06 |
| 40 | 80.04 ± 0.04 | 79.86 ± 0.10 | 80.04 ± 0.04 | 80.07 ± 0.06 | 79.90 ± 0.11 |
| 50 | 76.19 ± 0.31 | 76.20 ± 0.08 | 76.19 ± 0.31 | 75.94 ± 0.31 | 76.18 ± 0.09 |
| 60 | 63.61 ± 1.73 | 72.30 ± 0.21 | 63.61 ± 1.73 | 60.86 ± 2.69 | 72.24 ± 0.17 |
teacher: 81.80 ± 0.00

### deit_b / ImageNet, mlp budget, with seq refit

| target | old `vit_mlp_seq` | pbn `vit_mlp_seq_pbn` | pbn_min03 `vit_mlp_seq_pbn_min03` |
|---|---|---|---|
| 20 | 81.83 ± 0.03 | 81.84 ± 0.02 | 81.84 ± 0.02 |
| 30 | 81.60 ± 0.02 | 81.62 ± 0.12 | 81.59 ± 0.08 |
| 40 | 80.39 ± 0.07 | 80.43 ± 0.02 | 80.29 ± 0.01 |
| 50 | 76.48 ± 0.32 | 76.14 ± 0.46 | 76.22 ± 0.13 |
| 60 | 62.50 ± 1.68 | 60.34 ± 2.67 | 71.08 ± 0.18 |
teacher: 81.80 ± 0.00

### profile_diag

| setting | seed-file | teacher_vs_ref_kl | teacher_acc | ref_acc | recal_images | kl_images |
|---|---|---|---|---|---|---|
| resnet56/cifar10 | resnet56_cifar10_seed0 | 0.1153 | 0.9375 | 0.9141 | 320 | 512 |
| resnet56/cifar10 | resnet56_cifar10_seed1 | 0.173 | 0.9297 | 0.9043 | 320 | 512 |
| resnet56/cifar10 | resnet56_cifar10_seed2 | 0.1261 | 0.9414 | 0.9180 | 320 | 512 |
| resnet56/cifar100 | resnet56_cifar100_seed0 | 0.5922 | 0.7324 | 0.6406 | 320 | 512 |
| resnet56/cifar100 | resnet56_cifar100_seed1 | 0.4752 | 0.7383 | 0.6582 | 320 | 512 |
| resnet56/cifar100 | resnet56_cifar100_seed2 | 0.459 | 0.7148 | 0.6719 | 320 | 512 |
| vgg16/cifar10 | vgg16_cifar10_seed0 | 0.1279 | 0.9473 | 0.9121 | 320 | 512 |
| vgg16/cifar10 | vgg16_cifar10_seed1 | 0.1076 | 0.9453 | 0.9141 | 320 | 512 |
| vgg16/cifar10 | vgg16_cifar10_seed2 | 0.07526 | 0.9453 | 0.9316 | 320 | 512 |
| vgg16/cifar100 | vgg16_cifar100_seed0 | 0.3425 | 0.7285 | 0.6875 | 320 | 512 |
| vgg16/cifar100 | vgg16_cifar100_seed1 | 0.3452 | 0.7520 | 0.7109 | 320 | 512 |
| vgg16/cifar100 | vgg16_cifar100_seed2 | 0.3412 | 0.7129 | 0.6816 | 320 | 512 |
| resnet18/cifar10 | resnet18_cifar10_seed0 | 0.1546 | 0.9434 | 0.9062 | 320 | 512 |
| resnet18/cifar10 | resnet18_cifar10_seed1 | 0.1057 | 0.9395 | 0.9082 | 320 | 512 |
| resnet18/cifar10 | resnet18_cifar10_seed2 | 0.1152 | 0.9434 | 0.9102 | 320 | 512 |
| tv_resnet50/imagenet | tv_resnet50_imagenet_seed0 | 0.02193 | 0.8594 | 0.8535 | 1280 | 512 |
| tv_resnet50/imagenet | tv_resnet50_imagenet_seed1 | 0.02142 | 0.8613 | 0.8672 | 1280 | 512 |
| tv_resnet50/imagenet | tv_resnet50_imagenet_seed2 | 0.0212 | 0.8574 | 0.8711 | 1280 | 512 |
| deit_s/imagenet | deit_s_imagenet_seed0 | 0 | 0.9062 | 0.9062 | 1280 | 512 |
| deit_s/imagenet | deit_s_imagenet_seed1 | 0 | 0.8887 | 0.8887 | 1280 | 512 |
| deit_s/imagenet | deit_s_imagenet_seed2 | 0 | 0.9238 | 0.9238 | 1280 | 512 |
| deit_b/imagenet | deit_b_imagenet_seed0 | 0 | 0.9629 | 0.9629 | 1280 | 512 |
| deit_b/imagenet | deit_b_imagenet_seed1 | 0 | 0.9531 | 0.9531 | 1280 | 512 |
| deit_b/imagenet | deit_b_imagenet_seed2 | 0 | 0.9629 | 0.9629 | 1280 | 512 |

### profile determinism

- resnet56/cifar10 main_flops_pbn vs main_flops_seq_pbn: ['identical', 'identical', 'identical']
- resnet56/cifar100 main_flops_pbn vs main_flops_seq_pbn: ['identical', 'identical', 'identical']
- vgg16/cifar10 main_flops_pbn vs main_flops_seq_pbn: ['identical', 'identical', 'identical']
- vgg16/cifar100 main_flops_pbn vs main_flops_seq_pbn: ['identical', 'identical', 'identical']
- resnet18/cifar10 main_flops_pbn vs main_flops_seq_pbn: ['identical', 'identical', 'identical']
- tv_resnet50/imagenet main_flops_pbn vs main_flops_seq_pbn: ['identical', 'identical', 'identical']
- deit_s/imagenet vit_mlp_pbn vs vit_mlp_seq_pbn: ['identical', 'identical', 'identical']
- deit_s/imagenet vit_mlp_pbn vs vit_mlp_pbn_min03: ['identical', 'identical', 'identical']
- deit_s/imagenet vit_mlp_pbn vs vit_mlp_seq_pbn_min03: ['identical', 'identical', 'identical']
- deit_b/imagenet vit_mlp_pbn vs vit_mlp_seq_pbn: ['identical', 'identical', 'identical']
- deit_b/imagenet vit_mlp_pbn vs vit_mlp_pbn_min03: ['identical', 'identical', 'identical']
- deit_b/imagenet vit_mlp_pbn vs vit_mlp_seq_pbn_min03: ['identical', 'identical', 'identical']
