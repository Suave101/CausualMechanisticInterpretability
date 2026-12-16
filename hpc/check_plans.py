"""
Checks plan files before a submission (no Slurm needed; explore_results/CAMPAIGN_WINTER.md):

    python hpc/check_plans.py rules_pbn orderdep ...        # phases (hpc/plans/<phase>.txt)
    python hpc/check_plans.py --results results <phases>    # also check against an existing results tree
    python hpc/check_plans.py --status <phases>             # after the runs: which outputs exist / are missing

For every suite line: it parses with the suite's argument parser, its out_dir (explicit --out_dir or the suite's
default) is unique across all the given phases, the out_dir does not already contain a suite.json under --results
(a finished or partial run would be resumed, not rerun; use --allow_existing to only warn), and every --sens_from
source either exists under --results or is the out_dir of a line in the given phases (then that phase must run
first; reported as "produced by <phase>"). Teacher lines: the checkpoint path is unique. latency_bench lines: the
--out file is unique and new, and --kept comes from a suite out_dir. Exit code 1 on any error.
"""
import argparse
import importlib.util
import os
import shlex
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _suite_module():
    sys.path.insert(0, ROOT)
    spec = importlib.util.spec_from_file_location("suite_plancheck",
                                                  os.path.join(ROOT, "experiments", "experiment_restructuring_suite.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plan_lines(phase):
    path = os.path.join(ROOT, "hpc", "plans", f"{phase}.txt")
    with open(path) as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return path, lines


def check(phases, results="results", allow_existing=False):
    S = _suite_module()
    parser = S.build_parser()
    errors, warnings, outs, srcs = [], [], {}, []
    for phase in phases:
        path, lines = plan_lines(phase)
        for i, line in enumerate(lines, 1):
            where = f"{phase}:{i}"
            if not line.strip() or line != line.strip():
                errors.append(f"{where}: empty line or surrounding whitespace (line N must be array task N)")
                continue
            argv = shlex.split(line)
            script, rest = argv[0], argv[1:]
            if script.endswith("train_teacher_cifar.py"):
                kv = dict(zip(rest[::2], rest[1::2]))
                out = kv.get("--checkpoint") or f"checkpoints/v2/{kv['--model']}_{kv['--dataset']}_seed{kv['--seed']}.pth"
            elif script.endswith("experiment_restructuring_suite.py"):
                try:
                    args = parser.parse_args(rest)
                except SystemExit:
                    errors.append(f"{where}: does not parse: {line}")
                    continue
                out = os.path.normpath(S.resolve_paths(args)[2])
                for src in args.sens_from or []:
                    srcs.append((where, os.path.normpath(src)))
                if results and os.path.exists(os.path.join(ROOT, results, os.path.relpath(out, "results"), "suite.json")):
                    (warnings if allow_existing else errors).append(f"{where}: {out}/suite.json already exists")
            elif script.endswith("latency_bench.py"):  # output = --out JSON; input = a suite out_dir's kept.json
                # flag -> following token (multi-value flags such as --batch_sizes 1 256 / --pad 1 8 break pairing)
                kv = {t: rest[i + 1] for i, t in enumerate(rest[:-1]) if t.startswith("--")}
                if "--out" not in kv or "--kept" not in kv:
                    errors.append(f"{where}: latency_bench line without --out / --kept: {line}")
                    continue
                out = os.path.normpath(kv["--out"])
                srcs.append((where, os.path.normpath(kv["--kept"])))
                if results and os.path.exists(os.path.join(ROOT, results, os.path.relpath(out, "results"))):
                    (warnings if allow_existing else errors).append(f"{where}: {out} already exists")
            else:
                warnings.append(f"{where}: not checked ({script})")
                continue
            if out in outs:
                errors.append(f"{where}: out {out} also written by {outs[out]}")
            outs[out] = where
    for where, src in srcs:
        d = os.path.dirname(src)
        if d in outs:
            prod = outs[d]
            if prod != where and prod.split(":")[0] == where.split(":")[0]:
                warnings.append(f"{where}: --sens_from {src} comes from {prod} in the same array (no ordering: "
                                f"re-profiled if that line has not finished)")
            continue
        if results and not os.path.exists(os.path.join(ROOT, results, os.path.relpath(src, "results"))):
            warnings.append(f"{where}: --sens_from {src} not in {results}/ (the run re-profiles if it is missing on the cluster)")
    return outs, errors, warnings, srcs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phases", nargs="+")
    p.add_argument("--results", default="results", help="results tree to check against ('' = skip)")
    p.add_argument("--allow_existing", action="store_true")
    p.add_argument("--status", action="store_true", help="report per phase which outputs exist (suite.json / checkpoint)")
    a = p.parse_args(argv)
    if a.status:
        outs, _, _, _ = check(a.phases, results="", allow_existing=True)
        missing = 0
        for phase in a.phases:
            mine = [(o, w) for o, w in outs.items() if w.split(":")[0] == phase]
            gone = [(o, w) for o, w in mine
                    if not os.path.exists(os.path.join(ROOT, o if o.endswith((".pth", ".json")) else os.path.join(o, "suite.json")))]
            missing += len(gone)
            print(f"{phase}: {len(mine) - len(gone)}/{len(mine)} present")
            for o, w in sorted(gone, key=lambda x: int(x[1].split(":")[1])):
                print(f"  missing line {w.split(':')[1]}: {o}")
        return 1 if missing else 0
    outs, errors, warnings, srcs = check(a.phases, a.results, a.allow_existing)
    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("ERROR:", e)
    n_prod = sum(os.path.dirname(s) in outs for _, s in srcs)
    print(f"{len(outs)} outputs in {len(a.phases)} phases, {len(srcs)} --sens_from ({n_prod} produced by these phases), "
          f"{len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
