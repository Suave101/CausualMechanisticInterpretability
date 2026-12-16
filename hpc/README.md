# Running the experiments on AI.Panther (Slurm)

Everything heavy runs as Slurm **job arrays**: one array task per line of a plan file in `hpc/plans/`.
`hpc/submit_all.sh` submits the phases and chains them with `--dependency=afterok`. You submit; nothing in
this repository talks to the cluster by itself. Cluster facts come from FIT's KB (see
`coordinator/cmi/aipanther_hpc.md`); items marked UNCONFIRMED must be checked first.

| Phase | Plan file | Tasks | What it runs | Est. time per task (1x A100-40GB) |
|---|---|---|---|---|
| `teachers` | `plans/teachers.txt` | 15 | ResNet-56 / VGG-16-BN on CIFAR-10 and CIFAR-100, ResNet-18 on CIFAR-10, seeds 0-2, 200 epochs | 0.5-1.5 h |
| `main` | `plans/main.txt` | 24 | our method + controls, FLOPs budgets 30/50/70% (with latency); paper units-budget tables on CIFAR-10 | 0.3-1 h |
| `baselines` | `plans/baselines.txt` | 15 | 13 selection criteria x {uniform, our budget} x {LSQ, no repair}, FLOPs budgets | 0.5-1.5 h |
| `ablations` | `plans/ablations.txt` | 6 | one-factor ablations (w, s, samples, ridge, BN, fold, objective, DP allocator) | 2-4 h |
| `finetune` | `plans/finetune.txt` | 6 | 20-epoch KD fine-tune of ours + Taylor/CHIP/L1/ID | 1-2 h |
| `imagenet` | `plans/imagenet.txt` | 7 | torchvision ResNet-50 (3 calibration seeds; main + baselines with LSQ) and ResNet-18, zero-shot, 50k val | 4-12 h (I/O-bound on shards) |
| `seqimagenet` | `plans/seqimagenet.txt` | 7 | opt-in: the `imagenet` runs with the sequential LSQ refit (profiles reused via `--sens_from`; waits for `imagenet`) | 2-12 h (UNMEASURED; 50k-image eval per pruned model) |
| `seqimagenet_fix` | `plans/seqimagenet_fix.txt` | 18 | opt-in: ResNet-50 sensitivity-budget rows with the profile-conditioning fix (`--budget_floor auto [--budget_min_keep 0.3] [--allocator dp]`), without/with seq refit; see `explore_results/R50_BUDGET.md` | 1-2 h per task (UNMEASURED) |
| `cifarfix` | `plans/cifarfix.txt` | 60 | opt-in: CIFAR main budget rows + budgeted baselines selectors with fixA (`--budget_floor auto --budget_min_keep 0.3`), without/with seq refit | 2-15 min per task (from comparable runs) |
| `r50fixsel` | `plans/r50fixsel.txt` | 8 | opt-in: ResNet-50 budgeted baselines selectors + ResNet-18 main budget rows with fixA, without/with seq refit | R50 ~0.9 h / ~1.4 h (seq); R18 ~0.2-0.4 h |
| `vitfix` | `plans/vitfix.txt` | 96 | opt-in: DeiT-T/S/B + ViT-B/16 sensitivity-budget rows with the allocator fix (fixA/fixB) and the sequential refit on 8192 images with/without the head refit; see `explore_results/VIT_BUDGET_SEQ.md` | 0.3-2 h per task (UNMEASURED) |
| `mlp` | `plans/mlp.txt` | 2 | UCI-digits MLP-3/MLP-5, 5 seeds each, all suites | < 15 min |

These times are estimates from CPU smoke runs and published model costs; they were not measured on the
cluster. The `TIME_<phase>` values in `hpc/config.sh` leave headroom. Always set `--time`: the GPU
partitions default to 1 day, with a 7-day maximum.

## 0. Check the login node first

```bash
cd ~/suave101/CausualMechanisticInterpretability
git fetch && git checkout exp-dev              # or whichever branch/commit you want to run
dos2unix hpc/*.sh hpc/*.sbatch 2>/dev/null     # only if the files were edited on Windows (CRLF breaks sbatch)
sinfo -o "%P %G %l %L %D %c %m"                # partitions, GRES names, time limits, CPUs, memory
sinfo -N -l -p gpu2                            # per-node CPUs/memory (confirmed: 48 CPUs, 257000 MB, 4 GPUs)
scontrol show partition gpu2
scontrol show config | grep -i -E 'MaxArraySize|MaxJobCount|Preempt|JobRequeue'   # requeue allowed?
sacctmgr show assoc user=$USER format=Account,Partition,QOS,MaxJobs,MaxSubmit,MaxTRES
echo $AIP_DATASETS; ls $AIP_DATASETS
module help datasets/cifar-10; module help datasets/cifar-100       # variable names ($CIFAR10_ROOT / $CIFAR100_ROOT?)
(module load datasets/cifar-10 && ls ${CIFAR10_ROOT:-$CIFAR10_DATA})  # must contain cifar-10-batches-py/
(module load datasets/cifar-100 && ls ${CIFAR100_ROOT:-$CIFAR100_DATA}) # must contain cifar-100-python/
ls -la $AIP_DATASETS/imagenet-1k 2>&1 | head   # "Permission denied" = access not granted yet (see ImageNet below)
df -h ~ ; du -sh ~ ; mkdir -p /shared/scratch/$USER/cmi
which uv || ls ~/.local/bin/uv
uv sync                                        # builds .venv (torch 2.6+cu124, scipy, sklearn from uv.lock)
.venv/bin/python -c "import torch, scipy, sklearn, torchvision; print(torch.__version__)"
hpc/prefetch_weights.sh                        # torchvision ResNet-18/50 IMAGENET1K_V1 -> $TORCH_HOME on scratch
srun -p gpu2 --gres=gpu:1 --time=00:05:00 --mem=2G bash -lc 'hostname; nvidia-smi -L; \
  curl -sS -o /dev/null -w "internet %{http_code}\n" https://download.pytorch.org/ || true'
```

Then edit **`hpc/config.sh`**. Every setting is a variable at the top:

* **Slurm:** `PARTITION` (gpu2 = A100-PCIe, 48 CPUs/257 GB per node; gpu1 = A100-SXM4, 96 CPUs/515 GB; also h200 and h200_mig; a list such as `gpu2,gpu1` uses both A100 pools and drops the gres type), `GPU_TYPE` (gres type, e.g. `A100-PCI-40GB`; `""` = any), `ACCOUNT` and `QOS` (not needed: account `default`, QOS `normal`), `MAIL` (default adoyle2025@my.fit.edu), `NODELIST`, `MAX_PARALLEL` (default 8; your association has no job limits).
* **Requeue:** `USE_REQUEUE` (1 adds `--requeue --signal=B:USR1@300`; the cluster has `JobRequeue=1` and no preemption).
* **Scratch:** `SCRATCH` (default `/shared/scratch/$USER/cmi`: no backup, purged 60 days after last modification). It holds `TORCH_HOME`, `CMI_CACHE_DIR` (causal and baseline scores, ImageNet shard indexes) and `UV_CACHE_DIR`.
* **Datasets:** `DATASET_MODULES`, and the ImageNet variables below.
* **Python:** `PY` (default `$PROJECT_DIR/.venv/bin/python`, called directly, with `UV_OFFLINE=1`).
* **Resources:** `TIME_/MEM_/CPUS_<phase>`. The defaults are 12 CPUs and 60G per 1-GPU task, so four tasks share a gpu2 node. `run_array.sbatch` rewrites each plan line's `--num_workers` to CPUs - 1.

Teacher checkpoints (`checkpoints/v2/`, about 1-100 MB each) and `results/` are small and stay in the project
directory in home.

## ImageNet-1k: probe, (repack), smoke, submit

The dataset is at `/shared/datasets/imagenet-1k` (`module load datasets/imagenet-1k`). Access is gated:

1. Read `/shared/datasets/terms/imagenet-1k.txt`.
2. Submit the FIT ticket agreeing to the terms (template in KB-24244). The user has to do this.

The data is staged as **archives / tar shards** and must **not** be extracted onto `/shared`. Its exact layout
was unknown when these scripts were written, so the scripts detect it and stop with instructions instead of
guessing. The exact sequence, all from the login node in the project directory:

```bash
git pull                                   # this branch
hpc/prefetch_weights.sh                    # torchvision ResNet-18/50 weights -> $TORCH_HOME (once)
hpc/imagenet_run.sh                        # 1. probe the layout, 2. print the smoke command; stops with
                                           #    instructions if the layout needs a repack or is unsupported
# only if it says "repack" (original ILSVRC tars, .tar.gz archives, class-sorted or unlabeled shards):
sbatch hpc/imagenet_repack.sbatch <the exact arguments the probe printed>   # CPU job on `long`, minutes
tail -f logs/cmi_inrepack_<jobid>.out      # train/val counts; on success it writes hpc/imagenet_layout.env
hpc/imagenet_run.sh                        # again: now "layout: wds"
hpc/imagenet_smoke.sh                      # srun on one gpu2 GPU (< 1 h): val count, labels, pretrained top-1,
                                           # and the suite on real data (tv_resnet18 --smoke --imagenet_calib 64)
hpc/imagenet_run.sh --submit --dry-run     # inspect the two sbatch lines
hpc/imagenet_run.sh --submit               # submits --phase imagenet --phase seqimagenet
```

What each piece does:

* **`hpc/imagenet_probe.sh [--write] [--root DIR] [--count_val]`** (read-only; `src/utils/imagenet_layout.py`,
  standard library only): loads the module and prints the variables it sets and `module help`, the README,
  the tree to depth 3 with per-directory file counts/sizes, the first 20 members of the first train and val
  archive (and of the first per-class tar inside an original ILSVRC train tar), whether label members
  (`.cls/.txt/.json`) or wnid paths exist, label/devkit and synset files, and the verdict. Exit code 0 means the
  layout is usable as is: it prints `IMAGENET_FORMAT` / `IMAGENET_TRAIN_PATTERN` / `IMAGENET_VAL_PATTERN`, and
  `--write` stores them in `hpc/imagenet_layout.env`. Exit code 3 means a repack is needed: it prints the exact
  `sbatch hpc/imagenet_repack.sbatch ...` line. Exit code 4 means unsupported (for example parquet), and 2 means
  no access or a missing root.
* **`hpc/imagenet_layout.env`** (git-ignored): `hpc/config.sh` sources it when present. It only fills
  variables that are still unset, so an explicit `export IMAGENET_FORMAT=...` still wins. When the file is
  absent, nothing changes. Delete it to reconfigure. `run_array.sbatch` keeps this `IMAGENET_ROOT` even if
  the dataset module exports its own.
* **`hpc/imagenet_repack.sbatch`** (`src/utils/imagenet_repack.py`): streams the original ILSVRC tars into
  WebDataset shards (`<key>.jpg` with the original bytes, plus `<key>.cls` with the torchvision class index =
  the position of the wnid in the sorted 1000 wnids) under `/shared/scratch/$USER/imagenet_wds/{train,val}`.
  It extracts nothing. It handles three sources:
  * `ILSVRC2012_img_train.tar`, a tar of per-class tars, read by offset.
  * A flat val tar, labelled from the devkit `ILSVRC2012_devkit_t12.tar.gz`, `LOC_val_solution.csv`, or an
    `<image> <wnid|index>` text file.
  * Compressed / HF-style `train_images_*.tar.gz`, streamed once through a staging tar that is deleted afterwards.

  `--train_subset 16384 --seed 0` repacks only a seeded subset: the images with the smallest
  `sha1("seed:name")`, which is the same subset for any source format. The suite only needs this,
  because its calibration subset (4096 images per suite seed) is drawn by `wds_datasets` from a pool of
  4 x 4096 images taken from train shards in seeded order. The repacker mixes classes across shards for
  that reason. `--train_subset 0` repacks all 1,281,167 images (hours, ~140 GB of scratch).

  The job is resumable: resubmit the same command. It prints the counts (val must be 50,000 = 1000 x 50) and
  writes `hpc/imagenet_layout.env` only when val is right. Scratch is purged 60 days after last
  modification, so rerun it if the shards disappear.
* **`hpc/imagenet_smoke.sh [--print]`**: one `srun -p gpu2 --gres=gpu:1 --cpus-per-task=12 --mem=60G -t 01:00:00`.
  It runs two things:
  * `experiments/imagenet_check.py` checks 50,000 val images, labels 0..999 with 50 per class, a
    class-diverse calibration subset, and pretrained top-1 within ±0.5 of 69.758% (ResNet-18) and 76.130%
    (ResNet-50). Near-chance accuracy means a wrong class order. The result goes to `results/imagenet_check.json`.
  * The suite smoke: `tv_resnet18 --smoke --imagenet_calib 64`, output on scratch.
* **`hpc/imagenet_run.sh [--submit [--dry-run] [--force]]`**: probe, then smoke status, then submit. It
  refuses `--submit` unless `results/imagenet_check.json` is a passing full-val check of the configured root.

Layouts the loader (`src/utils/imagenet_data.py`) reads directly:

* **`IMAGENET_FORMAT=folder`**: an ImageFolder tree `<root>/train/<wnid>/*.JPEG` and `<root>/val/<wnid>/*.JPEG`.
* **`IMAGENET_FORMAT=wds`**: WebDataset-style tar shards. Each sample is `<key>.jpg` plus a label in `<key>.cls`, `<key>.txt` or `<key>.json` (`"label"`). If there is no label member, a WordNet id (`nXXXXXXXX`) in the member path is mapped through `LOC_synset_mapping.txt` (sorted wnids = torchvision class order). Shard globs are relative to `IMAGENET_ROOT`.

Only the train shards needed for the seeded calibration subset are indexed (headers only, cached in
`$CMI_CACHE_DIR/imagenet_index`); validation uses all shards and warns unless it finds 50,000 images.
`IMAGENET_STAGE` stays empty on gpu2 (no node-local disk; `/localscratch` exists only on h200/h200_mig).

`seqimagenet` (opt-in, 7 tasks) repeats the `imagenet` runs with the sequential LSQ refit (`--seq_refit all
--seq_target stream --seq_bn none --seq_ridge 1e-3 --seq_samples 2048`). Its out_dirs are `*_flops_seq`, and
`--sens_from` points at the matching `imagenet` suite.json. `DEPENDS_seqimagenet="imagenet"` makes it
wait (`afterok`) when the two are submitted together. `src/utils/seqlsq.py` handles the torchvision Bottleneck
(conv1/conv2/conv3; the stream target uses the downsample or identity shortcut) and the `fc` head. This is
unit-tested on a random tv_resnet50 (`tests/test_seqlsq_tv.py`).

`seqimagenet_fix` (opt-in, 18 tasks) re-runs only the three sensitivity-budget rows of the ResNet-50 main suite
(`--main_configs ours s03 budget`) with the allocator fix of `explore_results/R50_BUDGET.md`: fixA =
`--budget_floor auto --budget_min_keep 0.3` (recommended), fixB = `--budget_floor auto`, fixC = fixA with
`--allocator dp`; each without and with the sequential refit. Out_dirs `main_flops[_seq]_fix{A,B,C}`; profiles
reused from `main_flops/suite.json`. Compare with the uniform rows of `main_flops` / `main_flops_seq`:
`hpc/submit_all.sh --phase seqimagenet_fix`.

`vitfix` (opt-in, 96 tasks) applies the same allocator fix to the transformer budget rows (`--vit_configs ours
actvar_sens dvbp_sens`; out_dirs `vit_{mlp,flops}_fixA` / `_fixB`) and tests the refit diagnosis of
`explore_results/VIT_BUDGET_SEQ.md` (`vit_{metric}_seq8k_fixA`: `--seq_samples 8192 --seq_offload`;
`vit_{metric}_seq8knohead_fixA`: additionally `--seq_head keep`; both also run the global `actvar_lsq` control).
Profiles reused from `vit_{metric}/suite.json`: `hpc/submit_all.sh --phase vitfix`.

`cifarfix` (opt-in, 60 tasks) and `r50fixsel` (opt-in, 8 tasks) carry fixA to every other sensitivity-budget row.
`cifarfix`: CIFAR-10 ResNet-56/VGG-16/ResNet-18 and CIFAR-100 ResNet-56/VGG-16, seeds 0-2, FLOPs 30/50/70; per
run the main budget rows (`--main_configs ours s03 budget`, out_dirs `main_flops[_seq]_fixA`, profiles from
`main_flops`) and the budgeted baselines selectors (`--budgets sens`, out_dirs `baselines_flops[_seq]_fixA`,
profiles from `baselines_flops`; the seq line uses `--repairs lsq` as `seqbaselines`). `r50fixsel`: ResNet-50
seeds 0-2 baselines `--budgets sens --repairs lsq` (± seq, `baselines_flops[_seq]_fixA`) and ResNet-18 seed 0 main
budget rows (± seq, `main_flops[_seq]_fixA`). The aggregator names the rows `<config>[ + seq] [floor+min0.3]`:
`hpc/submit_all.sh --phase cifarfix --phase r50fixsel`.

**Winter campaign** (`explore_results/CAMPAIGN_WINTER.md`, opt-in): `cifarfloor`, `rules_pbn`,
`pbn_recal_variants` (+ `_seq`), `orderdep`, `profilefix_clean_{cifar,imagenet}`, `stream_ablation`,
`minkeep_sweep_{cifar,imagenet}`, `r18_imagenet` (+ `_rules`), `latency_{kept,h200,a100}` and
`seeds_extra_{r50,r50_dep,teachers,cifar,cifar_dep}`. Each phase has its own
partition (`PARTITION_<phase>`: ImageNet on `h200`, CIFAR on `gpu1`/`gpu2`), throttle (`MAXPAR_<phase>`) and ImageNet
staging (`STAGE_<phase>`; `localscratch` on h200, one directory per task, removed at the end). The gres type comes from
`GRES_TYPE_<partition>` (gpu2: `A100-PCI-40GB`; gpu1/h200: empty = any GPU of the partition, because their type names
are unconfirmed). Before submitting, `python hpc/check_plans.py <phases>` checks that every line parses, out_dirs are
unique and new, and where each `--sens_from` comes from; afterwards `python hpc/check_plans.py --status <phases>` lists
missing outputs. `--profile_recal_data {eval,train}` / `--profile_recal_images N` (suite) change only the BN
re-estimation set of the unified profiler; `--joint_kl_images N` adds `kl_vs_teacher` (joint pruned-model KL vs the
teacher on N calibration images) to every row; defaults are unchanged. `experiments/latency_bench.py` times sliced
models against their teacher from a `--dump_kept` file.

**`profilefix_clean_*` must run from a clean, tagged commit** (review item E4a): push, then on the cluster
`git pull --ff-only && git status --porcelain` (must print nothing outside `results/`/`logs/`),
`git tag campaign-w1 && git push origin campaign-w1`, and submit. With `REQUIRE_CLEAN_<phase>=1` (set for both
phases in `config.sh`) `submit_all.sh` refuses to submit and every array task exits with code 3 before running if a
tracked file outside `results/` and `logs/` differs from HEAD; the log header records `git describe`.

Synthetic ImageNet smoke on a GPU node (random weights, fake 224x224 data; no access needed):

```bash
srun -p gpu2 --gres=gpu:1 --cpus-per-task=12 --mem=32G -t 00:30:00 --pty bash -l
.venv/bin/python experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --random_teacher \
    --synthetic_data --smoke --budget_metric flops --targets 50 --out_dir /tmp/$USER/smoke_in
```

## 1. Submit

```bash
hpc/submit_all.sh --dry-run                    # prints every sbatch command; submits nothing
hpc/submit_all.sh                              # everything: suites wait for the teachers (afterok)
```

Order and dependencies:

* `teachers` runs first.
* `main`, `baselines`, `ablations` and `finetune` wait for the whole `teachers` array (`afterok`).
* `imagenet` and `mlp` need no teachers and start immediately. Submit `imagenet` only after the layout is configured (use `hpc/imagenet_run.sh`, see the ImageNet section).

With `MAX_PARALLEL=8`, at most 8 tasks of each phase run at once. Arrays must stay under `MaxArraySize=1001`; `submit_all.sh` checks this.

```bash
hpc/submit_all.sh --phase teachers
hpc/submit_all.sh --phase main --phase baselines --after <teachers_jobid>   # wait for an earlier submission
hpc/submit_all.sh --phase imagenet --lines 1-3                             # array range syntax
```

If teachers already exist (e.g. copied from the local machine into `checkpoints/v2/`), teacher tasks exit
immediately. `--skip_existing` treats a teacher as finished when its checkpoint and `.log.json` exist and no
`.resume.pt` is pending.

## 2. Monitor

```bash
squeue -u $USER -o "%.18i %.12j %.8T %.10M %.6D %R"
sacct -j <jobid> --format=JobID,JobName%20,State,Elapsed,ExitCode,MaxRSS
tail -f logs/cmi_main_<jobid>_<task>.out
```

Each log (`logs/%x_%A_%a.out`, stdout and stderr together) starts with:

* host and git commit (and the number of dirty files)
* plan line and the exact command
* the dataset and cache variables
* `nvidia-smi` output

## 3. Time limits and requeue

With `USE_REQUEUE=1`, jobs are submitted with `--requeue --signal=B:USR1@300`. Whether AI.Panther honours
these is confirmed for requeue (`JobRequeue=1`); `--signal` delivery is first seen in a real time-limit hit. Five minutes before the time limit, `run_array.sbatch` forwards USR1 to the Python
process and runs `scontrol requeue` on the task.

* **Teacher training** saves `checkpoints/v2/<model>_<dataset>_seed<N>.pth.resume.pt` after every epoch. It contains the model, optimizer, LR scheduler, epoch and RNG states. On USR1 the trainer stops at the next batch and continues after the requeue. A resumed run gives the same weights as an uninterrupted one (`tests/test_teacher_resume.py`).
* **Suites** write `suite.json` after every result row and skip finished rows on restart. Scores and sensitivity profiles are cached.

If requeue is not available, resubmit the failed lines with `--phase <p> --lines <ids>`. They resume the same way.

## 4. After the runs

```bash
.venv/bin/python experiments/aggregate_results.py --roots results --out results/aggregate
# -> results/aggregate/{tables.md, tables.tex, summary.json, acc_vs_flops_*.png/pdf, selection_*.png/pdf}
```

## Files

| File | Purpose |
|---|---|
| `config.sh` | Cluster settings; the only file to edit. |
| `run_array.sbatch` | Generic array task: runs plan line `$SLURM_ARRAY_TASK_ID` via `$PY`. Loads the dataset modules, logs, and handles the USR1 trap and requeue. |
| `submit_all.sh` | Submission with phases, `afterok` dependencies, `--dry-run`, `--phase`, `--after`, `--lines`. |
| `prefetch_weights.sh` | Downloads the torchvision weights into `$TORCH_HOME`; run on the login node. `--check` only verifies. |
| `make_plans.py` | Regenerates `plans/*.txt` and the local queue `experiments/jobs_plan_local.tsv`. |
| `check_plans.py` | Validates plan files (parse, unique/new out_dirs, `--sens_from` sources); `--status` lists missing outputs. |
| `plans/<phase>.txt` | One argument line per task. No comments or blank lines: line N = array task N. |

## Checked on the cluster (2026-12-01)

* Partitions, GRES names, CPUs and memory (`sinfo`); account `default`, QOS `normal`, no MaxJobs/MaxSubmit/MaxTRES (`sacctmgr`).
* `JobRequeue=1`, `PreemptMode=OFF`, `MaxArraySize=1001` (`scontrol show config`).
* `$AIP_DATASETS=/shared/datasets` with `cifar-10/cifar-10-batches-py`; `datasets/cifar-100` sets `CIFAR100_ROOT` (and `CIFAR100_DATA` = its `cifar-100-python/` subdir, which the loader also accepts).
* Compute nodes reach the internet (PyPI 200 from gpu2). Jobs still use the prebuilt `.venv` offline.

## Still unconfirmed

* The ImageNet shard layout and label format, and whether access has been granted.
* Whether `--signal=B:USR1@300` reaches the batch shell before the time limit, and whether mail is delivered.
