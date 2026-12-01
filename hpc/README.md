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

## ImageNet-1k: confirm layout first

The dataset is at `/shared/datasets/imagenet-1k` (`module load datasets/imagenet-1k`). Access is gated:

1. Read `/shared/datasets/terms/imagenet-1k.txt`.
2. Submit the FIT ticket agreeing to the terms (template in KB-24244). The user has to do this.

The data is staged as **archives / tar shards** and must **not** be extracted onto `/shared`. Its exact layout
is unknown until access is granted. Once you have access:

```bash
cat /shared/datasets/imagenet-1k/README
find /shared/datasets/imagenet-1k -maxdepth 2 | head -30
tar tf "$(ls /shared/datasets/imagenet-1k/**/*.tar 2>/dev/null | head -1)" | head -10   # member names
```

The loader (`src/utils/imagenet_data.py`) reads two layouts without extracting anything:

* **`IMAGENET_FORMAT=folder`**: an ImageFolder tree `<root>/train/<wnid>/*.JPEG` and `<root>/val/<wnid>/*.JPEG`.
* **`IMAGENET_FORMAT=wds`**: WebDataset-style tar shards. Each sample is `<key>.jpg` plus a label in `<key>.cls`, `<key>.txt` or `<key>.json` (`"label"`). If there is no label member, a WordNet id (`nXXXXXXXX`) in the member path is mapped through `LOC_synset_mapping.txt` (sorted wnids = torchvision class order). Set `IMAGENET_TRAIN_PATTERN` / `IMAGENET_VAL_PATTERN` to the shard globs relative to `IMAGENET_ROOT`, e.g. `train/*.tar` and `val/*.tar`.
* **Default `auto`:** picks `folder` when `train/` and `val/` contain class directories, otherwise `wds`.
* **Original ILSVRC tars** (a train tar of per-class tars, and a flat val tar with a separate label file) are **not** supported directly. Repack them into shards on scratch first, or extend `index_shard`.

Only the train shards needed for the seeded calibration subset (4096 images by default) are indexed. The
index reads only tar headers and is cached in `$CMI_CACHE_DIR/imagenet_index`. Validation uses all shards and
the job warns unless it finds 50,000 images. Optionally, `IMAGENET_STAGE=tmpdir` or `localscratch` copies the
shards a job reads to node-local storage first. `/localscratch` exists only on the h200/h200_mig nodes; on
gpu2, leave it empty to read from `/shared`.

ImageNet smoke test on a GPU node before submitting (random weights, fake 224x224 data; no access needed):

```bash
srun -p gpu2 --gres=gpu:1 --cpus-per-task=12 --mem=32G -t 00:30:00 --pty bash -l
.venv/bin/python experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --random_teacher \
    --synthetic_data --smoke --budget_metric flops --targets 50 --out_dir /tmp/$USER/smoke_in
# with access: check the real reader on 64 images
.venv/bin/python experiments/experiment_restructuring_suite.py --model tv_resnet18 --dataset imagenet --smoke \
    --budget_metric flops --targets 50 --imagenet_calib 64 --out_dir /tmp/$USER/smoke_in_real
```

## 1. Submit

```bash
hpc/submit_all.sh --dry-run                    # prints every sbatch command; submits nothing
hpc/submit_all.sh                              # everything: suites wait for the teachers (afterok)
```

Order and dependencies:

* `teachers` runs first.
* `main`, `baselines`, `ablations` and `finetune` wait for the whole `teachers` array (`afterok`).
* `imagenet` and `mlp` need no teachers and start immediately. Submit `imagenet` only after the layout is configured.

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
| `plans/<phase>.txt` | One argument line per task. No comments or blank lines: line N = array task N. |

## Checked on the cluster (2026-12-01)

* Partitions, GRES names, CPUs and memory (`sinfo`); account `default`, QOS `normal`, no MaxJobs/MaxSubmit/MaxTRES (`sacctmgr`).
* `JobRequeue=1`, `PreemptMode=OFF`, `MaxArraySize=1001` (`scontrol show config`).
* `$AIP_DATASETS=/shared/datasets` with `cifar-10/cifar-10-batches-py`; `datasets/cifar-100` sets `CIFAR100_ROOT` (and `CIFAR100_DATA` = its `cifar-100-python/` subdir, which the loader also accepts).
* Compute nodes reach the internet (PyPI 200 from gpu2). Jobs still use the prebuilt `.venv` offline.

## Still unconfirmed

* The ImageNet shard layout and label format, and whether access has been granted.
* Whether `--signal=B:USR1@300` reaches the batch shell before the time limit, and whether mail is delivered.
