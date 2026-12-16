"""Winter campaign Phase 1 plans (explore_results/CAMPAIGN_WINTER.md): the committed plan files are what
hpc/make_plans.py generates, every line parses, out_dirs are unique, and every --sens_from source is either an
existing result or produced by a phase that the dependent phase waits for (DEPENDS_<phase> in hpc/config.sh)."""
import importlib.util
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASE1 = ["cifarfloor", "rules_pbn", "pbn_recal_variants", "pbn_recal_variants_seq", "orderdep", "seeds_extra_r50",
          "seeds_extra_r50_dep", "seeds_extra_teachers", "seeds_extra_cifar", "seeds_extra_cifar_dep",
          "profilefix_clean_cifar", "profilefix_clean_imagenet", "stream_ablation", "minkeep_sweep_cifar",
          "minkeep_sweep_imagenet", "r18_imagenet", "r18_imagenet_rules", "latency_kept", "latency_h200", "latency_a100", "rules_pbn_cifar",
          "latency_v2_h200", "latency_v2_a100"]
RT2048 = " --profile_recal_data train --profile_recal_images 2048"
# day-1 phases, finished and pushed (explore_results/RESULTS_CAMPAIGN_DAY1.md): later phases may read their outputs
DAY1 = ["cifarfloor", "pbn_recal_variants", "pbn_recal_variants_seq", "orderdep", "stream_ablation",
        "profilefix_clean_cifar", "profilefix_clean_imagenet"]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MP = _load("make_plans_c", "hpc/make_plans.py")
CP = _load("check_plans_c", "hpc/check_plans.py")


def _config_depends():
    deps = {}
    for line in open(os.path.join(ROOT, "hpc", "config.sh")):
        m = re.match(r'^DEPENDS_(\w+)="([^"]*)"', line)
        if m:
            deps[m.group(1)] = m.group(2).split()
    return deps


@pytest.mark.parametrize("phase", PHASE1)
def test_plan_file_is_generated(phase):
    lines = MP.plans()[phase]
    assert open(os.path.join(ROOT, "hpc", "plans", f"{phase}.txt")).read() == "\n".join(lines) + "\n"


def test_phase1_plans_check():
    outs, errors, _, srcs = CP.check(PHASE1, results="")
    assert errors == []
    assert len(outs) == sum(len(MP.plans()[p]) for p in PHASE1)
    deps = _config_depends()
    for where, src in srcs:
        d = os.path.dirname(src)
        if d not in outs:
            continue  # an existing cluster result (main_flops, main_flops_pbn of seeds 0-2)
        src_phase, phase = outs[d].split(":")[0], where.split(":")[0]
        if src_phase in DAY1 and src_phase != phase:
            assert os.path.exists(os.path.join(ROOT, src)), (where, src)  # a finished day-1 output
            continue
        # the source is the line itself, a sibling of the same array (deterministic pbn profile, re-profiled if not
        # finished), or a phase this one waits for
        assert src_phase == phase or src_phase in deps.get(phase, []), (where, src)
        if src_phase == phase and outs[d] != where:
            assert "--profile_ref bnrecal" in open(os.path.join(ROOT, "hpc", "plans", f"{phase}.txt")).read()


def test_rules_pbn_is_r50fixsel_with_the_unified_profiler():
    P = MP.plans()
    fix = [l for l in P["r50fixsel"] if "tv_resnet50" in l]
    assert len(fix) == len(P["rules_pbn"]) == 6
    for a, b in zip(fix, P["rules_pbn"]):
        norm = lambda l: re.sub(r" --(out_dir|sens_from) \S+", "", l)
        assert norm(a).replace(" --budget_floor auto --budget_min_keep 0.3", "") == \
            norm(b).replace(" --profile_ref bnrecal", "")


def test_every_phase_has_resources_and_a_partition():
    txt = open(os.path.join(ROOT, "hpc", "config.sh")).read()
    for ph in PHASE1:
        for v in ("TIME", "MEM", "CPUS"):
            assert re.search(rf"(^|; ){v}_{ph}=", txt, re.M), (v, ph)
        assert re.search(rf"PARTITION_{ph}=\$\{{PARTITION_{ph}:-(gpu1|gpu2|h200)\}}", txt), ph
        lines = open(os.path.join(ROOT, "hpc", "plans", f"{ph}.txt")).read().splitlines()
        # suites that read ImageNet / DeiT data run on h200 with node-local staging (latency_bench reads no data and
        # deliberately runs on both GPU types)
        if any("--dataset imagenet" in l and "experiment_restructuring_suite.py" in l for l in lines):
            assert re.search(rf"PARTITION_{ph}=\$\{{PARTITION_{ph}:-h200\}}", txt), ph
            assert re.search(rf"STAGE_{ph}=\$\{{STAGE_{ph}-localscratch\}}", txt), ph


def test_pbn_recal_variants_review_spec():
    """E1: recal in {augmented 320, clean 2048, augmented 2048, clean 5120} x 5 CIFAR settings x seeds 0-2 x
    {no refit, refit} x targets 30 50 70, ours, no floor / min keep."""
    S = CP._suite_module()
    P = MP.plans()
    seen = set()
    for ph, seq in (("pbn_recal_variants", False), ("pbn_recal_variants_seq", True)):
        for l in P[ph]:
            a = S.build_parser().parse_args(l.split()[1:])
            assert a.profile_ref == "bnrecal" and a.main_configs == ["ours"] and a.targets == [30, 50, 70]
            assert a.budget_floor == "none" and a.budget_min_keep == 0 and (a.seq_refit == "all") == seq
            seen.add((a.model, a.dataset, a.seed, a.profile_recal_data, a.profile_recal_images, seq))
    assert {(d, n) for *_, d, n, _ in seen} == {("train", 320), ("eval", 2048), ("train", 2048), ("eval", 5120)}
    assert len(seen) == 5 * 3 * 4 * 2 == len(P["pbn_recal_variants"]) + len(P["pbn_recal_variants_seq"])


def test_profilefix_clean_reruns_profilefix_into_new_dirs():
    P = MP.plans()
    clean = P["profilefix_clean_cifar"] + P["profilefix_clean_imagenet"]
    assert len(clean) == len(P["profilefix"]) == 60
    strip = lambda l: re.sub(r"_clean(?=/|\s|$)", "", l)
    assert sorted(map(strip, clean)) == sorted(P["profilefix"])
    for l in clean:
        assert all(p.endswith("_clean") or p.endswith("_clean/suite.json")
                   for p in re.findall(r"--(?:out_dir|sens_from) (\S+)", l))
    txt = open(os.path.join(ROOT, "hpc", "config.sh")).read()
    assert "REQUIRE_CLEAN_profilefix_clean_cifar=1" in txt and "REQUIRE_CLEAN_profilefix_clean_imagenet=1" in txt
    sb = open(os.path.join(ROOT, "hpc", "run_array.sbatch")).read()
    assert 'REQUIRE_CLEAN:-0}" = 1' in sb and "exit 3" in sb


def test_minkeep_sweep_logs_joint_kl():
    P = MP.plans()
    lines = P["minkeep_sweep_cifar"] + P["minkeep_sweep_imagenet"]
    assert len(lines) == 30 + 15 + 120
    assert all("--joint_kl_images 512" in l and "--profile_ref bnrecal" in l for l in lines)
    assert {re.search(r"--budget_min_keep (\S+)", l).group(1) for l in lines} == {"0", "0.1", "0.2", "0.3", "0.4"}


def test_cifar_pbn_lines_use_rtrain2048_and_imagenet_is_unchanged():
    """Day-1 CIFAR default (RESULTS_CAMPAIGN_DAY1.md): every CIFAR pbn line of the remaining batches uses the rtrain2048
    reference and writes to a *_pbn_rtrain2048* out_dir; ImageNet pbn lines never do (`train` is CIFAR-only)."""
    P = MP.plans()
    for ph in ("minkeep_sweep_cifar", "seeds_extra_cifar", "rules_pbn_cifar"):
        pbn = [l for l in P[ph] if "--profile_ref bnrecal" in l]
        assert pbn, ph
        for l in pbn:
            assert RT2048 in l and "--dataset cifar" in l
            assert all("_pbn_rtrain2048" in p for p in re.findall(r"--(?:out_dir|sens_from) (\S+)", l)), l
            assert all("_pbn_rtrain2048" in p for p in re.findall(r"results/\S+/suite\.json", l)), l
    assert len(P["minkeep_sweep_cifar"]) == 30 and len(P["seeds_extra_cifar"]) == 30
    # seeds_extra_cifar: the legacy main line per (model, dataset, seed) is unchanged; _dep has no pbn lines
    legacy = [l for l in P["seeds_extra_cifar"] if "--profile_ref" not in l]
    assert len(legacy) == 10 and all(l.endswith("--eval_batch_size 256 --latency") for l in legacy)
    assert not any("--profile_ref" in l for l in P["seeds_extra_cifar_dep"])
    for ph in ("rules_pbn", "minkeep_sweep_imagenet", "r18_imagenet", "r18_imagenet_rules", "seeds_extra_r50",
               "seeds_extra_r50_dep", "latency_kept"):
        assert not any("--profile_recal" in l and "--dataset imagenet" in l for l in P[ph]), ph


def test_rules_pbn_cifar_spec():
    """CIFAR counterpart of rules_pbn: baselines suite, budgeted LSQ rows of all rules (13; 14 with the refit, which
    adds DeepAbstract), pbn + rtrain2048, 5 settings x seeds 0-2 x {no refit, refit}, targets 30 50 70, profile from
    main_flops_pbn_rtrain2048."""
    S = CP._suite_module()
    P = MP.plans()
    seen = set()
    for l in P["rules_pbn_cifar"]:
        a = S.build_parser().parse_args(l.split()[1:])
        assert a.suite == "baselines" and a.budget_metric == "flops" and a.targets == [30, 50, 70]
        assert a.budgets == ["sens"] and a.repairs == ["lsq"] and a.methods is None
        assert a.profile_ref == "bnrecal" and a.profile_recal_data == "train" and a.profile_recal_images == 2048
        assert a.budget_floor == "none" and a.budget_min_keep == 0
        seq = a.seq_refit == "all"
        if seq:  # the seqbaselines refit settings
            assert (a.seq_target, a.seq_bn, a.seq_ridge, a.seq_samples) == ("stream", "none", 1e-3, 2048)
        tag = f"results/{a.model}_{a.dataset}_seed{a.seed}"
        assert a.out_dir == f"{tag}/baselines_flops{'_seq' if seq else ''}_pbn_rtrain2048"
        assert a.sens_from == [f"{tag}/main_flops_pbn_rtrain2048/suite.json"]
        seen.add((a.model, a.dataset, a.seed, seq))
    assert seen == {(m, ds, s, q) for m, ds, s in MP.cifar_runs() for q in (False, True)}
    assert len(P["rules_pbn_cifar"]) == 30
