import json, os, sys, statistics as st
ROOT = sys.argv[1]
OURS = "Causal + LSQ + budget (s=1)"
def load(p):
    try:
        with open(p) as f: return json.load(f)
    except FileNotFoundError: return None
def ms(xs):
    if not xs: return None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0), len(xs)
def fmt(t):
    if t is None: return "—"
    m, s, n = t
    return f"{m:.2f} ± {s:.2f}" + ("" if n == 3 else f" (n={n})")
def collect(model, ds, sub, config=OURS, seeds=(0, 1, 2)):
    out, teach, files, diag, prof = {}, [], [], [], {}
    for s in seeds:
        p = os.path.join(ROOT, "results", f"{model}_{ds}_seed{s}", sub, "suite.json")
        d = load(p)
        if d is None: continue
        files.append(p); teach.append(d["teacher_acc"])
        for r in d["results"]:
            if r["config"] == config: out.setdefault(r["target"], []).append(r["zs_acc"])
        for k, v in (d.get("profile_diag") or {}).items(): diag.append(v)
        prof[s] = d.get("sensitivity")
    return out, teach, files, diag, prof
CIFAR = [("resnet56", "cifar10"), ("resnet56", "cifar100"), ("vgg16", "cifar10"), ("vgg16", "cifar100"), ("resnet18", "cifar10")]
data = {}; lines = []; P = lines.append
for seq in ("", "seq_"):
    so = "_seq" if seq else ""
    P(f"\n### CIFAR, {'with' if seq else 'no'} seq refit\n")
    P(f"| setting | teacher | target | old `main_flops{so}` | fixA `main_flops_{seq}fixA` | fixB `main_flops_{seq}fixB` | pbn `main_flops_{seq}pbn` | pbn−old | pbn−fixA | fixA−old |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for m, ds in CIFAR:
        old = collect(m, ds, f"main_flops{so}"); fa = collect(m, ds, f"main_flops_{seq}fixA")
        fb = collect(m, ds, f"main_flops_{seq}fixB"); pb = collect(m, ds, f"main_flops_{seq}pbn")
        tch = ms(old[1])
        for t in sorted(old[0]):
            o, a, b, p_ = ms(old[0].get(t, [])), ms(fa[0].get(t, [])), ms(fb[0].get(t, [])), ms(pb[0].get(t, []))
            d1 = f"{p_[0]-o[0]:+.2f}" if (p_ and o) else "—"
            d2 = f"{p_[0]-a[0]:+.2f}" if (p_ and a) else "—"
            d3 = f"{a[0]-o[0]:+.2f}" if (a and o) else "—"
            P(f"| {m}/{ds} | {tch[0]:.2f} | {t:.0f} | {fmt(o)} | {fmt(a)} | {fmt(b)} | {fmt(p_)} | {d1} | {d2} | {d3} |")
            data[f"{m}/{ds}/{seq or 'noseq'}/{t:.0f}"] = dict(old=o, fixA=a, fixB=b, pbn=p_, teacher=tch,
                pbn_seeds=pb[0].get(t), old_seeds=old[0].get(t), fixA_seeds=fa[0].get(t))
for seq in ("", "seq_"):
    so = "_seq" if seq else ""
    m, ds = "tv_resnet50", "imagenet"
    P(f"\n### ResNet-50 / ImageNet, {'with' if seq else 'no'} seq refit\n")
    P(f"| target | old `main_flops{so}` | fixA `main_flops_{seq}fixA` | fixB `main_flops_{seq}fixB` | fixC (DP) `main_flops_{seq}fixC` | pbn `main_flops_{seq}pbn` | pbn−old | pbn−fixA |")
    P("|---|---|---|---|---|---|---|---|")
    old = collect(m, ds, f"main_flops{so}")
    vs = {k: collect(m, ds, f"main_flops_{seq}{k}") for k in ("fixA", "fixB", "fixC", "pbn")}
    for t in sorted(old[0]):
        o = ms(old[0][t]); r = {k: ms(v[0].get(t, [])) for k, v in vs.items()}
        P(f"| {t:.0f} | {fmt(o)} | {fmt(r['fixA'])} | {fmt(r['fixB'])} | {fmt(r['fixC'])} | {fmt(r['pbn'])} | {r['pbn'][0]-o[0]:+.2f} | {r['pbn'][0]-r['fixA'][0]:+.2f} |")
        data[f"r50/{seq or 'noseq'}/{t:.0f}"] = dict(old=o, **r, pbn_seeds=vs['pbn'][0].get(t), fixA_seeds=vs['fixA'][0].get(t), old_seeds=old[0][t])
    P(f"teacher: {fmt(ms(old[1]))}")
for m in ("deit_s", "deit_b"):
    for seq in ("", "seq_"):
        P(f"\n### {m} / ImageNet, mlp budget, {'with' if seq else 'no'} seq refit\n")
        cols = [("old", f"vit_mlp{'_seq' if seq else ''}"), ("fixA", None if seq else "vit_mlp_fixA"),
                ("fixB", None if seq else "vit_mlp_fixB"), ("pbn", f"vit_mlp_{seq}pbn"), ("pbn_min03", f"vit_mlp_{seq}pbn_min03")]
        cols = [(k, v) for k, v in cols if v]
        P("| target | " + " | ".join(f"{k} `{v}`" for k, v in cols) + " |")
        P("|---|" + "---|" * len(cols))
        got = {k: collect(m, "imagenet", v) for k, v in cols}
        for t in sorted(got["pbn"][0]):
            P(f"| {t:.0f} | " + " | ".join(fmt(ms(got[k][0].get(t, []))) for k, _ in cols) + " |")
            data[f"{m}/{seq or 'noseq'}/{t:.0f}"] = {k: ms(got[k][0].get(t, [])) for k, _ in cols}
        P(f"teacher: {fmt(ms(got['pbn'][1]))}")
P("\n### profile_diag\n")
P("| setting | seed-file | teacher_vs_ref_kl | teacher_acc | ref_acc | recal_images | kl_images |")
P("|---|---|---|---|---|---|---|")
for m, ds, sub in [(m, ds, "main_flops_pbn") for m, ds in CIFAR + [("tv_resnet50", "imagenet")]] + [(m, "imagenet", "vit_mlp_pbn") for m in ("deit_s", "deit_b")]:
    c = collect(m, ds, sub)
    for f, v in zip(c[2], c[3]):
        P(f"| {m}/{ds} | {os.path.basename(os.path.dirname(os.path.dirname(f)))} | {v['teacher_vs_ref_kl']:.4g} | {v['teacher_acc']:.4f} | {v['ref_acc']:.4f} | {v['recal_images']} | {v['kl_images']} |")
P("\n### profile determinism\n")
pairs = [(m, ds, "main_flops_pbn", "main_flops_seq_pbn") for m, ds in CIFAR + [("tv_resnet50", "imagenet")]] + \
        [(m, "imagenet", "vit_mlp_pbn", x) for m in ("deit_s", "deit_b") for x in ("vit_mlp_seq_pbn", "vit_mlp_pbn_min03", "vit_mlp_seq_pbn_min03")]
for m, ds, a, b in pairs:
    pa, pb = collect(m, ds, a)[4], collect(m, ds, b)[4]
    res = []
    for s in (0, 1, 2):
        A, B = pa.get(s), pb.get(s)
        res.append("missing" if A is None or B is None else ("identical" if json.dumps(A, sort_keys=True) == json.dumps(B, sort_keys=True) else "DIFFERENT"))
    P(f"- {m}/{ds} {a} vs {b}: {res}")
print("\n".join(lines))
json.dump(data, open("/tmp/cmi_analysis/data.json", "w"), indent=1)
