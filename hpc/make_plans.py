"""
Writes the Slurm plan files hpc/plans/<phase>.txt (one `python` argument line per array task) and the local
A1000 queue experiments/jobs_plan_local.tsv (name<TAB>args, Windows paths). Edit the lists below, re-run

    python hpc/make_plans.py

and commit the regenerated files. Plan lines never contain quotes or spaces inside arguments.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [0, 1, 2]
CIFAR_MODELS = ["resnet56", "vgg16"]           # the standard pruning benchmarks
ALSO_CIFAR10 = ["resnet18"]                     # the paper's existing model (teachers also train locally)
DATASETS = ["cifar10", "cifar100"]
FT_EPOCHS = 20
IMAGENET_TARGETS = "44 54 63"                   # ~2.3G / 1.9G / 1.5G MACs of ResNet-50's 4.09G


def ckpt(model, ds, seed, win=False):
    p = f"checkpoints/v2/{model}_{ds}_seed{seed}.pth"
    return p.replace("/", "\\") if win else p


def suite(model, ds, seed, suite_name, metric, extra="", win=False):
    script = "experiments\\experiment_restructuring_suite.py" if win else "experiments/experiment_restructuring_suite.py"
    return (f"{script} --model {model} --dataset {ds} --seed {seed} --suite {suite_name} "
            f"--budget_metric {metric} --num_workers {4 if win else 5} --eval_batch_size 256{extra}").strip()


def cifar_runs():
    runs = [(m, ds, s) for m in CIFAR_MODELS for ds in DATASETS for s in SEEDS]
    runs += [(m, "cifar10", s) for m in ALSO_CIFAR10 for s in SEEDS]
    return runs


def plans():
    P = {}
    P["teachers"] = [f"experiments/train_teacher_cifar.py --model {m} --dataset {ds} --seed {s} --epochs 200 "
                     f"--num_workers 5 --skip_existing" for m, ds, s in cifar_runs()]
    P["main"] = [suite(m, ds, s, "main", "flops", " --latency") for m, ds, s in cifar_runs()]
    # the paper's units-budget tables (legacy configs + DeepAbstract) on CIFAR-10
    P["main"] += [suite(m, "cifar10", s, "main", "units") for m in CIFAR_MODELS + ALSO_CIFAR10 for s in SEEDS]
    P["baselines"] = [suite(m, ds, s, "baselines", "flops") for m, ds, s in cifar_runs()]
    P["ablations"] = [suite(m, "cifar10", s, "ablations", "flops") for m in CIFAR_MODELS for s in SEEDS]
    P["finetune"] = [suite(m, "cifar10", s, "finetune", "flops", f" --finetune_epochs {FT_EPOCHS}")
                     for m in CIFAR_MODELS for s in SEEDS]
    im = " --num_workers 5 --batch_size 128 --eval_batch_size 256 --amp"  # root/format/shards from hpc/config.sh env
    P["imagenet"] = [f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
                     f"--suite main --budget_metric flops --targets {IMAGENET_TARGETS} --latency{im}" for s in SEEDS]
    P["imagenet"] += [f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
                      f"--suite baselines --budget_metric flops --targets {IMAGENET_TARGETS} --repairs lsq{im}"
                      for s in SEEDS]
    P["imagenet"] += ["experiments/experiment_restructuring_suite.py --model tv_resnet18 --dataset imagenet --seed 0 "
                      f"--suite main --budget_metric flops --targets 30 50 70 --latency{im}"]
    P["mlp"] = ["experiments/experiment_mlp_suite.py --models mlp3 --suites main baselines --budget_metric units flops",
                "experiments/experiment_mlp_suite.py --models mlp5 --suites main baselines --budget_metric units flops"]
    return P


def local_jobs():
    """Local A1000 (8 GB) queue: CIFAR-10 teachers for ResNet-56 / VGG-16 and the CIFAR-10 suites."""
    jobs = []
    for m in CIFAR_MODELS:
        for s in SEEDS:
            jobs.append((f"teacher_{m}_cifar10_s{s}",
                         f"experiments\\train_teacher_cifar.py --model {m} --dataset cifar10 --epochs 200 --seed {s} "
                         f"--num_workers 4 --skip_existing --checkpoint {ckpt(m, 'cifar10', s, win=True)}"))
    for m in CIFAR_MODELS + ALSO_CIFAR10:
        for s in SEEDS:
            for sname, metric, extra in (("main", "flops", " --latency"), ("main", "units", ""),
                                         ("baselines", "flops", "")):
                jobs.append((f"{sname}_{metric}_{m}_cifar10_s{s}",
                             suite(m, "cifar10", s, sname, metric, extra, win=True)))
    for m in CIFAR_MODELS:
        jobs.append((f"ablations_flops_{m}_cifar10_s0", suite(m, "cifar10", 0, "ablations", "flops", win=True)))
        jobs.append((f"finetune_flops_{m}_cifar10_s0",
                     suite(m, "cifar10", 0, "finetune", "flops", f" --finetune_epochs {FT_EPOCHS}", win=True)))
    return jobs


def main():
    os.makedirs(os.path.join(ROOT, "hpc", "plans"), exist_ok=True)
    for phase, lines in plans().items():
        with open(os.path.join(ROOT, "hpc", "plans", f"{phase}.txt"), "w", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(f"hpc/plans/{phase}.txt: {len(lines)} lines")
    jobs = local_jobs()
    with open(os.path.join(ROOT, "experiments", "jobs_plan_local.tsv"), "w", newline="\n") as f:
        f.write("".join(f"{n}\t{a}\n" for n, a in jobs))
    print(f"experiments/jobs_plan_local.tsv: {len(jobs)} jobs")


if __name__ == "__main__":
    main()
