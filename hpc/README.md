# Running the experiments on AI.Panther (Slurm)

Everything heavy runs as Slurm **job arrays**: one array task per line of a plan file in `hpc/plans/`.
`hpc/submit_all.sh` submits the phases and chains them with `--dependency=afterok`. You submit; nothing in
this repository talks to the cluster by itself.

| Phase | Plan file | Tasks | What it runs | Est. time per task (1x A100-40GB) |
|---|---|---|---|---|
| `teachers` | `plans/teachers.txt` | 15 | ResNet-56 / VGG-16-BN on CIFAR-10 and CIFAR-100, ResNet-18 on CIFAR-10, seeds 0-2, 200 epochs | 0.5-1.5 h |
| `main` | `plans/main.txt` | 24 | our method + controls, FLOPs budgets 30/50/70% (with latency); paper units-budget tables on CIFAR-10 | 0.3-1 h |
| `baselines` | `plans/baselines.txt` | 15 | 13 selection criteria x {uniform, our budget} x {LSQ, no repair}, FLOPs budgets | 0.5-1.5 h |
| `ablations` | `plans/ablations.txt` | 6 | one-factor ablations (w, s, samples, ridge, BN, fold, objective, DP allocator) | 2-4 h |
| `finetune` | `plans/finetune.txt` | 6 | 20-epoch KD fine-tune of ours + Taylor/CHIP/L1/ID | 1-2 h |
| `imagenet` | `plans/imagenet.txt` | 7 | torchvision ResNet-50 (3 calibration seeds; main + baselines with LSQ) and ResNet-18, zero-shot, 50k val | 4-12 h |
| `mlp` | `plans/mlp.txt` | 2 | UCI-digits MLP-3/MLP-5, 5 seeds each, all suites | < 15 min |

The times are estimates from the CPU smoke runs and published model costs, not measurements on the cluster.
`TIME_<phase>` in `hpc/config.sh` leaves headroom, and a task that hits its limit is requeued and resumes
(see below).

## 0. Check the login node first

```bash
cd /home1/adoyle2025/suave101/CausualMechanisticInterpretability
git fetch && git checkout exp-dev            # or whichever branch/commit you want to run
sinfo -p gpu2 -N -o "%N %G %t %C"           # partition up? gpu07 shows gpu:4 (A100-PCIE-40GB)?
sacctmgr -nP show assoc user=$USER format=account,qos   # set ACCOUNT / QOS in hpc/config.sh if required
ls $AIP_DATASETS                            # expect /shared/datasets
ls $AIP_DATASETS/cifar-10                   # must contain cifar-10-batches-py/ (else set CIFAR10_ROOT)
ls $AIP_DATASETS/cifar-100 2>/dev/null      # cifar-100-python/? if absent, see "CIFAR-100" below
ls $AIP_DATASETS/imagenet                   # need train/ and val/ with 1000 class folders each
ls $AIP_DATASETS/imagenet/val | head -3     # class folders (n01440764 ...), not 50k loose JPEGs
module avail 2>&1 | grep -i -E "cuda|python" # only needed if you set MODULES in config.sh
uv sync                                     # .venv with torch 2.6+cu124, scipy, sklearn (pyproject.toml / uv.lock)
uv run python -c "import torch, scipy, sklearn; print(torch.__version__, torch.cuda.is_available())"
```

Then edit **`hpc/config.sh`** (all settings are variables at its top): `PARTITION` (default `gpu2`),
`ACCOUNT`, `QOS`, `MAIL`, `NODELIST` (e.g. `gpu07`), `MAX_PARALLEL`, dataset roots (`CIFAR10_ROOT`,
`CIFAR100_ROOT`, `IMAGENET_ROOT`; the ImageNet path still has to be confirmed), `MODULES`, `PY`,
and `TIME_/MEM_/CPUS_<phase>`.

Compute nodes may not have internet access, so fetch what the jobs would otherwise download, on the login node:

```bash
# torchvision ImageNet weights -> ~/.cache/torch/hub/checkpoints (resnet18-f37072fd.pth, resnet50-0676ba61.pth)
uv run python -c "import torchvision.models as m; m.resnet50(weights='IMAGENET1K_V1'); m.resnet18(weights='IMAGENET1K_V1')"
# CIFAR-100, only if it is not under $AIP_DATASETS (downloads to ./data/cifar-100-python)
uv run python -c "import torchvision; torchvision.datasets.CIFAR100('./data', download=True); torchvision.datasets.CIFAR100('./data', train=False, download=True)"
# and in hpc/config.sh: CIFAR100_ROOT=$PROJECT_DIR/data
```

A 2-minute smoke test of the full pipeline on a GPU node, with no checkpoints and no datasets needed:

```bash
srun -p gpu2 --gres=gpu:1 -t 00:20:00 --pty bash -l
uv run python experiments/experiment_restructuring_suite.py --model resnet56 --random_teacher --synthetic_data \
    --smoke --budget_metric flops --suite baselines --targets 50 --out_dir /tmp/$USER/smoke
uv run python experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --random_teacher \
    --synthetic_data --smoke --budget_metric flops --targets 50 --out_dir /tmp/$USER/smoke_in
```

## 1. Submit

```bash
hpc/submit_all.sh --dry-run                    # prints every sbatch command; submits nothing
hpc/submit_all.sh                              # everything: suites wait for the teachers (afterok)
```

Order and dependencies: `teachers` first; `main`, `baselines`, `ablations` and `finetune` wait for the
whole `teachers` array (`afterok`); `imagenet` and `mlp` need no teachers and start immediately. With
`MAX_PARALLEL=4` at most 4 tasks of each phase run at once.

One phase at a time, or some lines of it:

```bash
hpc/submit_all.sh --phase teachers
hpc/submit_all.sh --phase main --phase baselines --after <teachers_jobid>   # wait for an earlier submission
hpc/submit_all.sh --phase imagenet --lines 1-3                             # array range syntax
```

If teachers already exist (e.g. copied from the local machine into `checkpoints/v2/`), the teacher
tasks exit immediately (`--skip_existing`: checkpoint plus `.log.json`, and no pending `.resume.pt`).

## 2. Monitor

```bash
squeue -u $USER -o "%.18i %.12j %.8T %.10M %.6D %R"
sacct -j <jobid> --format=JobID,JobName%20,State,Elapsed,ExitCode,MaxRSS
tail -f logs/cmi_main_<jobid>_<task>.out
```

Each log starts with the host, git commit (and number of dirty files), plan line, the exact command and
`nvidia-smi`. Logs are `logs/%x_%A_%a.out` (job name, array job id, task id).

## 3. Preemption, time limits and requeue

Jobs are submitted with `--requeue --signal=B:USR1@300`. Five minutes before the time limit Slurm sends USR1
to the batch shell. `run_array.sbatch` forwards it to the Python process and runs `scontrol requeue` on the
task:

* **Teacher training** saves `checkpoints/v2/<model>_<dataset>_seed<N>.pth.resume.pt` after every epoch
  (model, optimizer, LR scheduler, epoch, RNG states). On USR1 it stops at the next batch, and after the
  requeue it continues from the last finished epoch. A resumed run gives the same weights as an
  uninterrupted one (`tests/test_teacher_resume.py`). The resume file is deleted when training finishes.
* **Suites** write `suite.json` after every result row and skip finished rows on restart; causal scores,
  baseline scores and sensitivity profiles are cached in `cache/` and in `suite.json`.

## 4. After the runs

```bash
uv run python experiments/aggregate_results.py --roots results --out results/aggregate
# -> results/aggregate/{tables.md, tables.tex, summary.json, acc_vs_flops_*.png/pdf, selection_*.png/pdf}
```

Copy back `results/` (small) and, if you want them locally, `checkpoints/v2/` (teachers):
`rsync -av panther:/home1/.../CausualMechanisticInterpretability/results/ results_hpc/`.

## Files

* `config.sh`: cluster settings (edit this one)
* `run_array.sbatch`: generic array task: runs plan line `$SLURM_ARRAY_TASK_ID` via `$PY` (default `uv run python`), with logging and the USR1 trap
* `submit_all.sh`: submission with phases, dependencies, `--dry-run`, `--phase`, `--after`, `--lines`
* `make_plans.py`: regenerates `plans/*.txt` and the local queue `experiments/jobs_plan_local.tsv`
* `plans/<phase>.txt`: one argument line per task (no comments or blank lines: line N = array task N)

## Known unknowns

* The ImageNet path and layout (`$AIP_DATASETS/imagenet` with `train/` and `val/` class folders) are not confirmed.
* Whether `gpu2` requires an account or QOS, and whether compute nodes have internet access.
* `uv run` forwarding: the trap signals `uv`'s Python child directly, so it does not rely on uv forwarding signals.
  This was tested locally with a stand-in launcher, not with uv on the cluster.
