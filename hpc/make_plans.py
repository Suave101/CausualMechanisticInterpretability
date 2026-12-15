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
# Vision transformers (--suite vit, explore_results/TRANSFORMERS.md): MLP-neuron pruning ratios as in VBP / DVBP,
# plus FLOPs targets (the MLPs are ~2/3 of a DeiT's MACs, so 40% FLOPs ~= 60% of the hidden neurons). DVBP's
# protocol: 8192 calibration images from ImageNet-train (fixed seed), no augmentation, no fine-tuning.
VIT_MODELS = ["deit_t", "deit_s", "deit_b", "vit_b_16"]
VIT_MLP_TARGETS = "20 30 40 50 60"
VIT_FLOPS_TARGETS = "20 30 40"
VIT_CALIB = " --imagenet_calib 8192 --calib_samples 8192"
# vitseq: the refit re-solves fc2 of every block (scope all), so mask / mean-shift variants would duplicate LSQ
VIT_SEQ_CONFIGS = "ours causal_global causal_uniform vbp dvbp actvar_lsq actvar_sens dvbp_sens l1 taylor random id"
# Sequential (error-propagating) LSQ refit, the recommended setting of explore_results/SUMMARY.md
SEQ_DEFAULT = dict(seq_refit="all", seq_target="stream", seq_bn="none", seq_ridge="1e-3", seq_samples="2048")
# seqablations: one factor of the refit at a time around SEQ (our config only, ResNet-56 / VGG-16 on CIFAR-10)
SEQ_ABLATIONS = {"ridge1e-4": dict(seq_ridge="1e-4"), "ridge1e-2": dict(seq_ridge="1e-2"),
                 "samples512": dict(seq_samples="512"), "samples8192": dict(seq_samples="8192"),
                 "targetlocal": dict(seq_target="local"), "consumers": dict(seq_refit="consumers")}


# seqimagenet_fix variants (explore_results/R50_BUDGET.md); out_dir suffix -> suite flags
R50_FIX_VARIANTS = {"fixA": " --budget_floor auto --budget_min_keep 0.3",            # recommended
                    "fixB": " --budget_floor auto",                                 # floor only
                    "fixC": " --budget_floor auto --budget_min_keep 0.3 --allocator dp"}


# vitfix (explore_results/VIT_BUDGET_SEQ.md): the transformer sensitivity-budget rows with the R50 allocator fix, and
# the refit with 4x the images (+ offload), with / without the 1000-way head refit; out_dir suffix -> suite flags
VIT_FIX_CONFIGS = "ours actvar_sens dvbp_sens"
VIT_FIX_VARIANTS = {
    "fixA": R50_FIX_VARIANTS["fixA"],
    "fixB": R50_FIX_VARIANTS["fixB"],
    "seq8k_fixA": R50_FIX_VARIANTS["fixA"] + " --seq_refit all --seq_target stream --seq_bn none --seq_ridge 1e-3"
                  " --seq_samples 8192 --seq_offload",
    "seq8knohead_fixA": R50_FIX_VARIANTS["fixA"] + " --seq_refit all --seq_target stream --seq_bn none --seq_ridge 1e-3"
                        " --seq_samples 8192 --seq_offload --seq_head keep",
}


def seq_flags(**override):
    return "".join(f" --{k} {v}" for k, v in dict(SEQ_DEFAULT, **override).items())


SEQ = seq_flags()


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
    # Sequential-refit phases: same runs as main/baselines (FLOPs budget), separate out_dirs, and the paper runs'
    # sensitivity profiles reused (--sens_from; re-profiled if that suite.json is missing)
    def seq_line(m, ds, s, suite_name, out_sub, extra, sens_from):
        tag = f"results/{m}_{ds}_seed{s}"
        return suite(m, ds, s, suite_name, "flops",
                     f"{extra} --out_dir {tag}/{out_sub} --sens_from {tag}/{sens_from}/suite.json")
    P["seqmain"] = [seq_line(m, ds, s, "main", "main_flops_seq", " --latency" + SEQ, "main_flops")
                    for m, ds, s in cifar_runs()]
    # --repairs lsq: with --seq_refit all every layer from the first pruned one is re-solved, so "mask + seq"
    # would duplicate "LSQ + seq"
    P["seqbaselines"] = [seq_line(m, ds, s, "baselines", "baselines_flops_seq", SEQ + " --repairs lsq",
                                  "baselines_flops") for m, ds, s in cifar_runs()]
    P["seqablations"] = [seq_line(m, "cifar10", s, "main", f"seqabl_{k}_flops",
                                  seq_flags(**v) + " --main_configs ours", "main_flops")
                         for m in CIFAR_MODELS for s in SEEDS for k, v in SEQ_ABLATIONS.items()]
    im = " --num_workers 5 --batch_size 128 --eval_batch_size 256 --amp"  # root/format/shards from hpc/config.sh env
    P["imagenet"] = [f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
                     f"--suite main --budget_metric flops --targets {IMAGENET_TARGETS} --latency{im}" for s in SEEDS]
    P["imagenet"] += [f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
                      f"--suite baselines --budget_metric flops --targets {IMAGENET_TARGETS} --repairs lsq{im}"
                      for s in SEEDS]
    P["imagenet"] += ["experiments/experiment_restructuring_suite.py --model tv_resnet18 --dataset imagenet --seed 0 "
                      f"--suite main --budget_metric flops --targets 30 50 70 --latency{im}"]
    # seqimagenet: the imagenet runs with the sequential refit (src/utils/seqlsq.py handles the torchvision
    # BasicBlock/Bottleneck blocks and the fc head); own out_dirs, profiles reused from the imagenet suite.json
    def seq_in(m, s, suite_name, targets, extra):
        tag = f"results/{m}_imagenet_seed{s}"
        return (f"experiments/experiment_restructuring_suite.py --model {m} --dataset imagenet --seed {s} "
                f"--suite {suite_name} --budget_metric flops --targets {targets}{extra}{SEQ}{im} "
                f"--out_dir {tag}/{suite_name}_flops_seq --sens_from {tag}/{suite_name}_flops/suite.json")
    P["seqimagenet"] = [seq_in("tv_resnet50", s, "main", IMAGENET_TARGETS, " --latency") for s in SEEDS]
    P["seqimagenet"] += [seq_in("tv_resnet50", s, "baselines", IMAGENET_TARGETS, " --repairs lsq") for s in SEEDS]
    P["seqimagenet"] += [seq_in("tv_resnet18", 0, "main", "30 50 70", " --latency")]
    # seqimagenet_fix: ResNet-50 sensitivity-budget rows with the profile-conditioning fix of
    # explore_results/R50_BUDGET.md (BN-recal floor removed, per-layer min keep), without and with the sequential
    # refit; only the budget rows change (uniform rows: main_flops / main_flops_seq), profiles reused (--sens_from)
    P["seqimagenet_fix"] = []
    for s in SEEDS:
        tag = f"results/tv_resnet50_imagenet_seed{s}"
        for vname, vflags in R50_FIX_VARIANTS.items():
            for seq_on in (False, True):
                P["seqimagenet_fix"].append(
                    f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
                    f"--suite main --budget_metric flops --targets {IMAGENET_TARGETS} --main_configs ours s03 budget"
                    f"{vflags}{SEQ if seq_on else ''}{im} --out_dir {tag}/main_flops{'_seq' if seq_on else ''}_{vname} "
                    f"--sens_from {tag}/main_flops/suite.json")
    # vit: training-free MLP-neuron pruning of DeiT-T/S/B and ViT-B/16 (calibration seeds 0-2), mlp-ratio and FLOPs
    # budgets; vitseq: the same with the sequential refit, profiles reused from the vit suite.json (--sens_from)
    def vit_line(m, s, metric, targets, extra=""):
        return (f"experiments/experiment_restructuring_suite.py --model {m} --dataset imagenet --seed {s} --suite vit "
                f"--budget_metric {metric} --targets {targets}{VIT_CALIB}{extra}{im}")
    vit_runs = [(m, s, metric, t) for m in VIT_MODELS for s in SEEDS
                for metric, t in (("mlp", VIT_MLP_TARGETS), ("flops", VIT_FLOPS_TARGETS))]
    P["vit"] = [vit_line(m, s, metric, t) for m, s, metric, t in vit_runs]
    P["vitseq"] = [vit_line(m, s, metric, t, f" --vit_configs {VIT_SEQ_CONFIGS}{SEQ}"
                            f" --out_dir results/{m}_imagenet_seed{s}/vit_{metric}_seq"
                            f" --sens_from results/{m}_imagenet_seed{s}/vit_{metric}/suite.json")
                   for m, s, metric, t in vit_runs]
    # vitfix: budgeted rows only (+ the global act-variance control in the refit lines), profiles reused
    P["vitfix"] = [vit_line(m, s, metric, t, f" --vit_configs {VIT_FIX_CONFIGS}{' actvar_lsq' if 'seq' in v else ''}{flags}"
                            f" --out_dir results/{m}_imagenet_seed{s}/vit_{metric}_{v}"
                            f" --sens_from results/{m}_imagenet_seed{s}/vit_{metric}/suite.json")
                   for m, s, metric, t in vit_runs for v, flags in VIT_FIX_VARIANTS.items()]
    # cifarfix: the R50 allocator fix (fixA) on every CIFAR suite row that uses the sensitivity budget -- main
    # (ours, s=0.3, Causal + budget) and the budgeted baselines selectors -- without and with the sequential refit;
    # own out_dirs (<suite>_flops[_seq]_fixA, the aggregator tags the rows [floor+min0.3] from config budget_fix),
    # profiles reused from the paper runs (--sens_from), repairs as in baselines / seqbaselines
    fixA = R50_FIX_VARIANTS["fixA"]
    FIX_MAIN = " --main_configs ours s03 budget"
    P["cifarfix"] = []
    for m, ds, s in cifar_runs():
        for seq_on in (False, True):
            sq = "_seq" if seq_on else ""
            P["cifarfix"].append(seq_line(m, ds, s, "main", f"main_flops{sq}_fixA",
                                          f" --latency{FIX_MAIN}{fixA}{SEQ if seq_on else ''}", "main_flops"))
            P["cifarfix"].append(seq_line(m, ds, s, "baselines", f"baselines_flops{sq}_fixA",
                                          f" --budgets sens{fixA}{SEQ + ' --repairs lsq' if seq_on else ''}",
                                          "baselines_flops"))
    # r50fixsel: ResNet-50 budgeted baselines selectors (--budgets sens, LSQ repair as in imagenet / seqimagenet)
    # with fixA, without / with seq; plus ResNet-18 ImageNet seed 0 main budget rows with fixA (+- seq)
    P["r50fixsel"] = []
    for s in SEEDS:
        tag = f"results/tv_resnet50_imagenet_seed{s}"
        for seq_on in (False, True):
            P["r50fixsel"].append(
                f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
                f"--suite baselines --budget_metric flops --targets {IMAGENET_TARGETS} --budgets sens --repairs lsq"
                f"{fixA}{SEQ if seq_on else ''}{im} --out_dir {tag}/baselines_flops{'_seq' if seq_on else ''}_fixA "
                f"--sens_from {tag}/baselines_flops/suite.json")
    tag = "results/tv_resnet18_imagenet_seed0"
    for seq_on in (False, True):
        P["r50fixsel"].append(
            "experiments/experiment_restructuring_suite.py --model tv_resnet18 --dataset imagenet --seed 0 "
            f"--suite main --budget_metric flops --targets 30 50 70 --latency{FIX_MAIN}{fixA}{SEQ if seq_on else ''}{im} "
            f"--out_dir {tag}/main_flops{'_seq' if seq_on else ''}_fixA --sens_from {tag}/main_flops/suite.json")
    # --- profilefix / cifarfloor (explore_results/REVIEW_FIX_PROFILER.md) ------------------------------------------
    # profilefix: our budgeted config re-profiled with the unified profiler (--profile_ref bnrecal: fixed seeded
    # eval-transform BN batches, KL vs the BN-re-estimated teacher, implies --fixed_data), NO floor / min-keep, without
    # and with the sequential refit. The seq line reuses the no-seq line's profile when that one has finished (else it
    # re-profiles; the profile is deterministic, so both give the same numbers). Transformers (no BN) also get a
    # min-keep-only variant. Own out_dirs (*_pbn*); the aggregator tags the rows [profile:bnrecal].
    PBN = " --profile_ref bnrecal"
    P["profilefix"] = []
    for m, ds, s in cifar_runs():
        tag = f"results/{m}_{ds}_seed{s}"
        for seq_on in (False, True):
            P["profilefix"].append(suite(m, ds, s, "main", "flops",
                                         f" --latency --main_configs ours{PBN}{SEQ if seq_on else ''}"
                                         f" --out_dir {tag}/main_flops{'_seq' if seq_on else ''}_pbn"
                                         f" --sens_from {tag}/main_flops_pbn/suite.json"))
    for s in SEEDS:
        tag = f"results/tv_resnet50_imagenet_seed{s}"
        for seq_on in (False, True):
            P["profilefix"].append(
                f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
                f"--suite main --budget_metric flops --targets {IMAGENET_TARGETS} --latency --main_configs ours{PBN}"
                f"{SEQ if seq_on else ''}{im} --out_dir {tag}/main_flops{'_seq' if seq_on else ''}_pbn "
                f"--sens_from {tag}/main_flops_pbn/suite.json")
    for m in ("deit_s", "deit_b"):
        for s in SEEDS:
            tag = f"results/{m}_imagenet_seed{s}"
            for vname, vflags in (("pbn", ""), ("pbn_min03", " --budget_min_keep 0.3")):
                for seq_on in (False, True):
                    P["profilefix"].append(vit_line(
                        m, s, "mlp", VIT_MLP_TARGETS,
                        f" --vit_configs ours{PBN}{vflags}{SEQ if seq_on else ''}"
                        f" --out_dir {tag}/vit_mlp{'_seq' if seq_on else ''}_{vname}"
                        f" --sens_from {tag}/vit_mlp_pbn/suite.json"))
    # cifarfloor: is the CIFAR loss of fixA (floor + min keep 0.3, cifarfix) due to the floor or the min keep? Same
    # budget rows as cifarfix's main lines (ours, s=0.3, Causal + budget) with --budget_floor auto only (= fixB),
    # without / with seq, paper profiles reused (--sens_from main_flops). Rows tagged [floor].
    P["cifarfloor"] = []
    for m, ds, s in cifar_runs():
        for seq_on in (False, True):
            sq = "_seq" if seq_on else ""
            P["cifarfloor"].append(seq_line(m, ds, s, "main", f"main_flops{sq}_fixB",
                                            f" --latency{FIX_MAIN}{R50_FIX_VARIANTS['fixB']}{SEQ if seq_on else ''}",
                                            "main_flops"))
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
