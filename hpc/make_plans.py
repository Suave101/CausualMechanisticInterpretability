"""
Writes the Slurm plan files hpc/plans/<phase>.txt (one `python` argument line per array task) and the local
A1000 queue experiments/jobs_plan_local.tsv (name<TAB>args, Windows paths). Edit the lists below, re-run

    python hpc/make_plans.py

and commit the regenerated files. Plan lines never contain quotes or spaces inside arguments.
"""
import os
import re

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

# Calibration-size sweep (explore_results/CALIBSIZE_PLAN.md): total calibration images N per family, up to the family's
# saturation point (the largest default image count of any calibration consumer; above it every N is identical by
# construction): ViT 8192 (LSQ / activation statistics, DVBP; = the 8192-image ImageNet pool of VIT_CALIB, the most any
# cluster run has drawn), ResNet-50 4096 (final BN re-estimation reads the whole 4096-image pool), CIFAR 2048 (LSQ,
# rtrain2048 re-estimation and refit; the validation pool needs at most 1600 for the BN re-estimation)
CALIB_N = {"vit": [256, 512, 1024, 2048, 4096, 8192], "r50": [256, 512, 1024, 2048, 4096],
           "cifar": [256, 512, 1024, 2048]}
CALIB_VIT_TARGETS = "30 40 60"       # 2nd, 3rd and 5th column of the paper's ViT MLP-ratio table
CALIB_CIFAR = [("resnet56", "cifar10")]
CALIB_CNN_BASELINE = "thinet"        # strongest data-driven rule on ResNet-50 (tab:r50sel) and CIFAR-100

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
    # --- winter campaign, Phase 1 (explore_results/CAMPAIGN_WINTER.md) ---------------------------------------------
    # rules_pbn: the ResNet-50 selection-rule comparison of the paper (Table tab:r50sel: 13 rules without the refit, 14
    # with it, DeepAbstract only with it) with the unified profiler instead of fixA: r50fixsel's baselines lines with
    # --profile_ref bnrecal and no floor / min keep. The bnrecal profile (key ..._refbnrecal; same for the main and
    # baselines suites) is reused from profilefix's main_flops_pbn (--sens_from); else re-profiled (deterministic).
    P["rules_pbn"] = []
    for s in SEEDS:
        tag = f"results/tv_resnet50_imagenet_seed{s}"
        for seq_on in (False, True):
            P["rules_pbn"].append(
                f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
                f"--suite baselines --budget_metric flops --targets {IMAGENET_TARGETS} --budgets sens --repairs lsq"
                f"{PBN}{SEQ if seq_on else ''}{im} --out_dir {tag}/baselines_flops{'_seq' if seq_on else ''}_pbn "
                f"--sens_from {tag}/main_flops_pbn/suite.json")
    # pbn_recal_variants (review E1): is the weak CIFAR bnrecal reference (teacher_vs_ref_kl 0.08-0.59,
    # RESULTS_PROFILEFIX_CIFARFLOOR.md section 2) fixed by re-estimating on augmented training images and/or more images?
    # Re-estimation set in {augmented 320, clean 2048, augmented 2048, clean 5120}; the KL images stay main_flops_pbn's.
    # Causal + LSQ + budget (ours), no floor / min keep, targets 30 50 70, 5 CIFAR settings x seeds 0-2, without
    # (pbn_recal_variants) and with the refit (pbn_recal_variants_seq: waits, reuses the profile via --sens_from, and
    # copies its teacher_vs_ref_kl into its own suite.json). Success: teacher_vs_ref_kl <= 0.01 and no loss against the
    # original budget (main_flops "ours") at 70%.
    PBN_RECAL_VARIANTS = {"rtrain320": " --profile_recal_data train --profile_recal_images 320",
                          "reval2048": " --profile_recal_images 2048",
                          "rtrain2048": " --profile_recal_data train --profile_recal_images 2048",
                          "reval5120": " --profile_recal_images 5120"}
    P["pbn_recal_variants"], P["pbn_recal_variants_seq"] = [], []
    for m, ds, s in cifar_runs():
        tag = f"results/{m}_{ds}_seed{s}"
        for v, vflags in PBN_RECAL_VARIANTS.items():
            for seq_on, ph in ((False, "pbn_recal_variants"), (True, "pbn_recal_variants_seq")):
                P[ph].append(suite(m, ds, s, "main", "flops",
                                   f" --targets 30 50 70 --main_configs ours{PBN}{vflags}{SEQ if seq_on else ''}"
                                   f" --out_dir {tag}/main_flops{'_seq' if seq_on else ''}_pbn_{v}"
                                   f" --sens_from {tag}/main_flops_pbn_{v}/suite.json"))
    # CIFAR default after day 1 (explore_results/RESULTS_CAMPAIGN_DAY1.md): the unified profiler with the reference
    # re-estimated on 2048 augmented training images ("rtrain2048"; teacher_vs_ref_kl <= 0.008, no loss at 70 %). The
    # `train` option is CIFAR-only, so ImageNet phases keep PBN. New CIFAR pbn lines write to *_pbn_rtrain2048* dirs.
    RT = "rtrain2048"
    PBN_C = PBN + PBN_RECAL_VARIANTS[RT]
    # rules_pbn_cifar: the CIFAR counterpart of rules_pbn with the CIFAR default reference. The paper's CIFAR 14-rule
    # tables (tab:main / tab:c100: "... + LSQ (budget) + seq"; app. tab:main-noseq: "... + LSQ (budget)") come from the
    # baselines (no refit, 13 rules) and seqbaselines (SEQ + --repairs lsq, 14 rules: + DeepAbstract) phases; only the
    # budgeted LSQ rows depend on the profile, so --budgets sens --repairs lsq (as rules_pbn). 5 settings x seeds 0-2 x
    # {no refit, refit}, targets 30 50 70. Profile reused from pbn_recal_variants' main_flops_pbn_rtrain2048 (same key
    # for the main and baselines suites); the causal row is main_flops[_seq]_pbn_rtrain2048 "ours".
    P["rules_pbn_cifar"] = []
    for m, ds, s in cifar_runs():
        tag = f"results/{m}_{ds}_seed{s}"
        for seq_on in (False, True):
            P["rules_pbn_cifar"].append(suite(m, ds, s, "baselines", "flops",
                                              f" --targets 30 50 70 --budgets sens --repairs lsq{PBN_C}"
                                              f"{SEQ if seq_on else ''}"
                                              f" --out_dir {tag}/baselines_flops{'_seq' if seq_on else ''}_pbn_{RT}"
                                              f" --sens_from {tag}/main_flops_pbn_{RT}/suite.json"))
    # orderdep: the paper's "identical configurations run in different suites differ by up to 0.7 points" (§Run-to-run
    # nondeterminism: ablation base config vs main no-refit pipeline, ResNet-56 / VGG-16 on CIFAR-10). Legacy profiler,
    # fresh processes, no --sens_from: main ours alone (profile drawn first, = main_flops); ablations with only the
    # allocator factor (base drawn first); ablations causal_weight + reserve_share (the paper ablation's history up to
    # the base row, = ablations_flops). Then main and causal_weight + reserve_share again with --fixed_data, which
    # should give identical base rows.
    OD = {"od_main": ("main", " --latency --main_configs ours"),
          "od_alloc": ("ablations", " --ablations allocator"),
          "od_cwrs": ("ablations", " --ablations causal_weight reserve_share"),
          "od_main_fd": ("main", " --latency --main_configs ours --fixed_data"),
          "od_cwrs_fd": ("ablations", " --ablations causal_weight reserve_share --fixed_data")}
    P["orderdep"] = [suite(m, "cifar10", s, sname, "flops", f"{flags} --out_dir results/{m}_cifar10_seed{s}/{sname}_flops_{v}")
                     for m in CIFAR_MODELS for s in SEEDS for v, (sname, flags) in OD.items()]
    # seeds_extra: seeds 3 and 4 for the headline rows. ResNet-50 (calibration seeds; teacher = torchvision): the full main
    # suite (original budget + uniform rows; source of the legacy profile), pbn +- seq, then (after main) the seq
    # main suite and fixA +- seq, exactly as imagenet / seqimagenet / profilefix / seqimagenet_fix. CIFAR (teacher seeds):
    # new teachers, then main_flops and pbn (rtrain2048, the CIFAR default) +- seq, then seqmain, fixA +- seq (cifarfix main lines) and fixB +- seq
    # (cifarfloor lines). Three phases per family so --sens_from always finds its source.
    X_SEEDS = [3, 4]
    P["seeds_extra_r50"], P["seeds_extra_r50_dep"] = [], []
    for s in X_SEEDS:
        tag = f"results/tv_resnet50_imagenet_seed{s}"
        r50 = (f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
               f"--suite main --budget_metric flops --targets {IMAGENET_TARGETS}")
        P["seeds_extra_r50"].append(f"{r50} --latency{im}")
        for seq_on in (False, True):
            P["seeds_extra_r50"].append(f"{r50} --latency --main_configs ours{PBN}{SEQ if seq_on else ''}{im} "
                                        f"--out_dir {tag}/main_flops{'_seq' if seq_on else ''}_pbn "
                                        f"--sens_from {tag}/main_flops_pbn/suite.json")
        P["seeds_extra_r50_dep"].append(seq_in("tv_resnet50", s, "main", IMAGENET_TARGETS, " --latency"))
        for seq_on in (False, True):
            P["seeds_extra_r50_dep"].append(
                f"{r50} --main_configs ours s03 budget{fixA}{SEQ if seq_on else ''}{im} "
                f"--out_dir {tag}/main_flops{'_seq' if seq_on else ''}_fixA --sens_from {tag}/main_flops/suite.json")
    x_runs = [(m, ds, s) for m in CIFAR_MODELS for ds in DATASETS for s in X_SEEDS]
    x_runs += [(m, "cifar10", s) for m in ALSO_CIFAR10 for s in X_SEEDS]
    P["seeds_extra_teachers"] = [f"experiments/train_teacher_cifar.py --model {m} --dataset {ds} --seed {s} --epochs 200 "
                                 f"--num_workers 5 --skip_existing" for m, ds, s in x_runs]
    P["seeds_extra_cifar"], P["seeds_extra_cifar_dep"] = [], []
    for m, ds, s in x_runs:
        tag = f"results/{m}_{ds}_seed{s}"
        P["seeds_extra_cifar"].append(suite(m, ds, s, "main", "flops", " --latency"))
        for seq_on in (False, True):
            P["seeds_extra_cifar"].append(suite(m, ds, s, "main", "flops",
                                                f" --latency --main_configs ours{PBN_C}{SEQ if seq_on else ''}"
                                                f" --out_dir {tag}/main_flops{'_seq' if seq_on else ''}_pbn_{RT}"
                                                f" --sens_from {tag}/main_flops_pbn_{RT}/suite.json"))
        P["seeds_extra_cifar_dep"].append(seq_line(m, ds, s, "main", "main_flops_seq", " --latency" + SEQ, "main_flops"))
        for vname, vflags in (("fixA", fixA), ("fixB", R50_FIX_VARIANTS["fixB"])):
            for seq_on in (False, True):
                sq = "_seq" if seq_on else ""
                P["seeds_extra_cifar_dep"].append(seq_line(m, ds, s, "main", f"main_flops{sq}_{vname}",
                                                           f" --latency{FIX_MAIN}{vflags}{SEQ if seq_on else ''}",
                                                           "main_flops"))
    # profilefix_clean (review E4a): the 60 profilefix lines again, from a clean tagged commit, into *_clean out_dirs;
    # profiles are recomputed in this phase (--sens_from points at the clean siblings only). run_array.sbatch refuses
    # to start when tracked code is modified (REQUIRE_CLEAN_<phase>=1 in hpc/config.sh).
    def clean(line):
        return re.sub(r"(--(?:out_dir|sens_from) results/\S+?)(/suite\.json)?(?=\s|$)",
                      lambda mm: mm.group(1) + "_clean" + (mm.group(2) or ""), line)
    P["profilefix_clean_cifar"] = [clean(l) for l in P["profilefix"] if "--dataset imagenet" not in l]
    P["profilefix_clean_imagenet"] = [clean(l) for l in P["profilefix"] if "--dataset imagenet" in l]
    # stream_ablation (E14): refit target stream vs local with the unified profiler, ResNet-56 C10/C100, ResNet-18 C10
    P["stream_ablation"] = []
    for m, ds in (("resnet56", "cifar10"), ("resnet56", "cifar100"), ("resnet18", "cifar10")):
        for s in SEEDS:
            tag = f"results/{m}_{ds}_seed{s}"
            for tgt in ("stream", "local"):
                P["stream_ablation"].append(suite(m, ds, s, "main", "flops",
                                                  f" --latency --main_configs ours{PBN}{seq_flags(seq_target=tgt)}"
                                                  f" --out_dir {tag}/main_flops_seq_pbn_tgt{tgt}"
                                                  f" --sens_from {tag}/main_flops_pbn/suite.json"))
    # minkeep_sweep (E6): per-layer min keep x in {0 .. 0.4} on the pbn budget, no refit, joint pruned-model KL vs the
    # teacher on 512 calibration images per row (--joint_kl_images). Profiles reused from the pbn runs (min keep does
    # not enter the profile key) or from the x = 0 sibling.
    MK = [0.0, 0.1, 0.2, 0.3, 0.4]
    JKL = " --joint_kl_images 512"
    mk = lambda x: f"mk{int(round(100 * x)):02d}"
    # CIFAR: the rtrain2048 reference (CIFAR default), profile from pbn_recal_variants' main_flops_pbn_rtrain2048
    P["minkeep_sweep_cifar"] = [suite(m, ds, s, "main", "flops",
                                      f" --main_configs ours{PBN_C} --budget_min_keep {x:g}{JKL}"
                                      f" --out_dir results/{m}_{ds}_seed{s}/main_flops_pbn_{RT}_{mk(x)}"
                                      f" --sens_from results/{m}_{ds}_seed{s}/main_flops_pbn_{RT}/suite.json"
                                      f" results/{m}_{ds}_seed{s}/main_flops_pbn_{RT}_mk00/suite.json")
                                for m in ("resnet56",) for ds in DATASETS for s in SEEDS for x in MK]
    P["minkeep_sweep_imagenet"] = []
    for s in SEEDS:
        tag = f"results/tv_resnet50_imagenet_seed{s}"
        for x in MK:
            P["minkeep_sweep_imagenet"].append(
                f"experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
                f"--suite main --budget_metric flops --targets {IMAGENET_TARGETS} --main_configs ours{PBN} "
                f"--budget_min_keep {x:g}{JKL}{im} --out_dir {tag}/main_flops_pbn_{mk(x)} "
                f"--sens_from {tag}/main_flops_pbn/suite.json {tag}/main_flops_pbn_mk00/suite.json")
    for m, s, metric, t in vit_runs:
        tag = f"results/{m}_imagenet_seed{s}"
        for x in MK:
            P["minkeep_sweep_imagenet"].append(vit_line(
                m, s, metric, t, f" --vit_configs ours{PBN} --budget_min_keep {x:g}{JKL}"
                f" --out_dir {tag}/vit_{metric}_pbn_{mk(x)}"
                f" --sens_from {tag}/vit_{metric}_pbn/suite.json {tag}/vit_{metric}_pbn_{mk(0)}/suite.json"))
    # r18_imagenet (E7): torchvision ResNet-18, calibration seeds 0-2, targets 30 50 70, unified profiler; ours
    # (+- refit), then the selection-rule suite (as rules_pbn; DeepAbstract only with the refit) reusing that profile.
    R18 = "experiments/experiment_restructuring_suite.py --model tv_resnet18 --dataset imagenet --seed {s} " \
          "--budget_metric flops --targets 30 50 70"
    P["r18_imagenet"], P["r18_imagenet_rules"] = [], []
    for s in SEEDS:
        tag = f"results/tv_resnet18_imagenet_seed{s}"
        for seq_on in (False, True):
            sq = "_seq" if seq_on else ""
            P["r18_imagenet"].append(f"{R18.format(s=s)} --suite main --latency --main_configs ours{PBN}"
                                     f"{SEQ if seq_on else ''}{im} --out_dir {tag}/main_flops{sq}_pbn "
                                     f"--sens_from {tag}/main_flops_pbn/suite.json")
            P["r18_imagenet_rules"].append(f"{R18.format(s=s)} --suite baselines --budgets sens --repairs lsq{PBN}"
                                           f"{SEQ if seq_on else ''}{im} --out_dir {tag}/baselines_flops{sq}_pbn "
                                           f"--sens_from {tag}/main_flops_pbn/suite.json")
    # latency (E8): the pbn "ours" rows of seed 0 re-run with --dump_kept (latency_kept), then
    # experiments/latency_bench.py times teacher vs sliced models (batch 1 / 256, fp16, torch.compile off / on) on an
    # H200 (latency_h200) and an A100-SXM4 (latency_a100).
    LAT = [("resnet56", "cifar10", "main", "flops", "30 50 70", "main_flops_pbn"),
           ("vgg16", "cifar10", "main", "flops", "30 50 70", "main_flops_pbn"),
           ("resnet18", "cifar10", "main", "flops", "30 50 70", "main_flops_pbn"),
           ("tv_resnet50", "imagenet", "main", "flops", IMAGENET_TARGETS, "main_flops_pbn"),
           ("deit_s", "imagenet", "vit", "mlp", VIT_MLP_TARGETS, "vit_mlp_pbn"),
           ("deit_b", "imagenet", "vit", "mlp", VIT_MLP_TARGETS, "vit_mlp_pbn")]
    P["latency_kept"], P["latency_h200"], P["latency_a100"] = [], [], []
    for m, ds, sname, metric, t, src in LAT:
        tag = f"results/{m}_{ds}_seed0"
        cfg = "--vit_configs ours" if sname == "vit" else "--main_configs ours"
        flags = (f" --targets {t} {cfg}{PBN} --out_dir {tag}/{src}_lat --sens_from {tag}/{src}/suite.json"
                 f" --dump_kept {tag}/{src}_lat/kept.json")
        if ds == "imagenet":
            P["latency_kept"].append(f"experiments/experiment_restructuring_suite.py --model {m} --dataset imagenet "
                                     f"--seed 0 --suite {sname} --budget_metric {metric}"
                                     f"{VIT_CALIB if sname == 'vit' else ''}{flags}{im}")
        else:
            P["latency_kept"].append(suite(m, ds, 0, sname, metric, flags))
        for gpu in ("h200", "a100"):
            P[f"latency_{gpu}"].append(f"experiments/latency_bench.py --model {m} --dataset {ds} "
                                       f"--kept {tag}/{src}_lat/kept.json --batch_sizes 1 256 --dtypes fp16 "
                                       f"--compile off on --out results/latency/{gpu}_{m}_{ds}_seed0.json")
    # latency_v2 (explore_results/LATENCY_V2.md): the same kept.json files re-timed with the fair bench (sliced models'
    # plain forward vs the plain teacher, exact and multiple-of-8 widths, warmup 50 / 200 iters x 5 rounds, no dynamo
    # recompile-limit fallback); new output files, so the v1 results above stay untouched.
    P["latency_v2_h200"], P["latency_v2_a100"] = [], []
    for m, ds, sname, metric, t, src in LAT:
        tag = f"results/{m}_{ds}_seed0"
        for gpu in ("h200", "a100"):
            P[f"latency_v2_{gpu}"].append(f"experiments/latency_bench.py --model {m} --dataset {ds} "
                                          f"--kept {tag}/{src}_lat/kept.json --batch_sizes 1 256 --dtypes fp16 "
                                          f"--compile off on --pad 1 8 --warmup 50 --iters 200 --repeats 5 "
                                          f"--timing_path auto --out results/latency/v2_{gpu}_{m}_{ds}_seed0.json")
    # --- calibration-size sweep (explore_results/CALIBSIZE_PLAN.md) ----------------------------------------------
    # One total budget N (--calib_total): every calibration consumer takes min(its default, N) images, all from the
    # first N of one fixed per-seed permutation (nested). Cells above a family's saturation point CALIB_SAT (where every
    # consumer already has its default) are identical by construction and are not run. Out_dirs
    # results/<model>_<ds>_seed<s>/calibsize/<name>_n<N>; the aggregator tags the rows [calib:N].
    # ViT: paper transformer default = unified profiler + min keep 0.3, MLP-ratio budgets 30/40/60 (2nd/3rd/5th
    #      column of tab:vit-mlp); ours (no refit) and DVBP + OB2C (global) in one line, then ours + refit_2048.
    # ResNet-50: pbn, 44/54/63; ours, then ours + refit and ThiNet + LSQ (budget) on the same profile.
    # ResNet-56 / CIFAR-10: pbn + rtrain2048 (CIFAR default), 30/50/70; same three rows.
    cs = lambda m, ds, s, name, n: f"results/{m}_{ds}_seed{s}/calibsize/{name}_n{n}"
    P["calibsize_vit"], P["calibsize_vit_seq"] = [], []
    for m in VIT_MODELS:
        for s in SEEDS:
            for n in CALIB_N["vit"]:
                src = cs(m, "imagenet", s, "vit_mlp_pbn_min03", n)
                P["calibsize_vit"].append(vit_line(m, s, "mlp", CALIB_VIT_TARGETS,
                                                   f" --vit_configs ours dvbp{PBN} --budget_min_keep 0.3"
                                                   f" --calib_total {n} --out_dir {src}"))
                P["calibsize_vit_seq"].append(vit_line(m, s, "mlp", CALIB_VIT_TARGETS,
                                                       f" --vit_configs ours{PBN} --budget_min_keep 0.3{SEQ}"
                                                       f" --calib_total {n}"
                                                       f" --out_dir {cs(m, 'imagenet', s, 'vit_mlp_seq_pbn_min03', n)}"
                                                       f" --sens_from {src}/suite.json"))
    R50 = ("experiments/experiment_restructuring_suite.py --model tv_resnet50 --dataset imagenet --seed {s} "
           f"--budget_metric flops --targets {IMAGENET_TARGETS}")
    P["calibsize_r50"], P["calibsize_r50_dep"] = [], []
    for s in SEEDS:
        for n in CALIB_N["r50"]:
            src = cs("tv_resnet50", "imagenet", s, "main_flops_pbn", n)
            ct = f" --calib_total {n}"
            P["calibsize_r50"].append(f"{R50.format(s=s)} --suite main --main_configs ours{PBN}{ct}{im} --out_dir {src}")
            P["calibsize_r50_dep"].append(f"{R50.format(s=s)} --suite main --main_configs ours{PBN}{SEQ}{ct}{im} "
                                          f"--out_dir {cs('tv_resnet50', 'imagenet', s, 'main_flops_seq_pbn', n)} "
                                          f"--sens_from {src}/suite.json")
            P["calibsize_r50_dep"].append(f"{R50.format(s=s)} --suite baselines --methods {CALIB_CNN_BASELINE} "
                                          f"--budgets sens --repairs lsq{PBN}{ct}{im} "
                                          f"--out_dir {cs('tv_resnet50', 'imagenet', s, 'baselines_flops_pbn_' + CALIB_CNN_BASELINE, n)} "
                                          f"--sens_from {src}/suite.json")
    P["calibsize_cifar"], P["calibsize_cifar_dep"] = [], []
    for m, ds in CALIB_CIFAR:
        for s in SEEDS:
            for n in CALIB_N["cifar"]:
                src = cs(m, ds, s, f"main_flops_pbn_{RT}", n)
                ct = f" --targets 30 50 70 --calib_total {n}"
                P["calibsize_cifar"].append(suite(m, ds, s, "main", "flops", f"{ct} --main_configs ours{PBN_C}"
                                                                             f" --out_dir {src}"))
                P["calibsize_cifar_dep"].append(suite(m, ds, s, "main", "flops",
                                                      f"{ct} --main_configs ours{PBN_C}{SEQ}"
                                                      f" --out_dir {cs(m, ds, s, f'main_flops_seq_pbn_{RT}', n)}"
                                                      f" --sens_from {src}/suite.json"))
                P["calibsize_cifar_dep"].append(suite(m, ds, s, "baselines", "flops",
                                                      f"{ct} --methods {CALIB_CNN_BASELINE} --budgets sens --repairs lsq"
                                                      f"{PBN_C} --out_dir "
                                                      f"{cs(m, ds, s, f'baselines_flops_pbn_{RT}_{CALIB_CNN_BASELINE}', n)}"
                                                      f" --sens_from {src}/suite.json"))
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
