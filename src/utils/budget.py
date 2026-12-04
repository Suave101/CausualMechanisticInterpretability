"""
Per-layer keep counts for a global budget.

budget_metric "units": the target is the % of all units kept (legacy; every layer is prunable).
budget_metric "flops": the target is a % FLOPs (MAC) reduction of the physically sliced model; only
sliceable (non-coupled) layers are pruned, coupled residual-stream layers stay at full width.

Allocators (all return {layer: kept count}):
  uniform_counts      same keep ratio in every prunable layer; the ratio is solved by bisection so the
                      FLOPs target is met, then single-channel corrections close the rounding gap.
  greedy_counts       sensitivity budget: repeatedly lower the keep ratio of the layer with the smallest
                      loss increase per removed MAC (or unit), then interpolate the last step exactly.
  dp_counts           SPDY-style dynamic program over the keep-ratio grid with additive per-layer MAC
                      costs (exact for MLP/ResNet-internal layers, a first-order approximation where two
                      consecutive layers are both pruned, as in VGG), followed by the same exact correction.
Profile conditioning (`condition_sensitivity`; both allocators take `floor` and `min_keep`, defaults = off):
  floor     subtract the layer-independent offset of the profiles before allocating. Every profiled point
            re-estimates all BN statistics (bn_recal full) from a few calibration batches, so on a pretrained
            ImageNet teacher KL(keep 0.9) is already ~0.02 in every layer (65% of KL(0.5) on ResNet-50; on CIFAR
            the offset is 10-100x smaller in absolute terms); keep 1.0 is not profiled and stored as 0, so the first
            cut of every layer looks expensive and the greedy deepens a few already-cut layers instead
            (explore_results/R50_BUDGET.md). "auto" = min over layers of the loss at the largest profiled keep < 1;
            a float is used as is. Losses are clipped at 0.
  min_keep  per-layer keep-ratio floor (max prune 1 - min_keep): grid points below it are not offered, so no
            layer is starved by the additive isolated-layer model (it ignores compounding across layers).
Every FLOPs plan is finished by `match_flops`, which hits the target within `tol` (default 0.5%) of the
unpruned MACs whenever one channel of granularity allows it.
"""
import numpy as np


def _clip(k, n):
    return int(min(n, max(1, k)))


def macs_of(cost_model, counts):
    keeps = [counts.get(l, n) for l, n in enumerate(cost_model.sizes)]
    return cost_model.cost(keeps)["macs"]


def prunable_layers(cost_model, metric):
    if metric == "units":
        return list(range(len(cost_model.sizes)))
    return [l for l, c in enumerate(cost_model.coupled) if not c]


def target_macs(cost_model, reduction_pct):
    return (1.0 - reduction_pct / 100.0) * cost_model.full["macs"]


def match_flops(cost_model, counts, target, layers, tol=0.005, max_steps=100000):
    """Adjust counts one channel at a time (largest/smallest relative width first) until
    |MACs - target| <= tol * full MACs or no single step improves the error."""
    counts = dict(counts)
    full = cost_model.full["macs"]
    sizes = cost_model.sizes
    for _ in range(max_steps):
        m = macs_of(cost_model, counts)
        err = m - target
        if abs(err) <= tol * full:
            break
        # remove from the widest-kept layer when above target, add to the narrowest when below
        if err > 0:
            cands = sorted((l for l in layers if counts[l] > 1), key=lambda l: -counts[l] / sizes[l])
            step = -1
        else:
            cands = sorted((l for l in layers if counts[l] < sizes[l]), key=lambda l: counts[l] / sizes[l])
            step = 1
        if not cands:
            break
        l = cands[0]
        counts[l] += step
        if abs(macs_of(cost_model, counts) - target) >= abs(err):
            counts[l] -= step
            break
    return counts


def uniform_counts(cost_model, metric, target, tol=0.005):
    """target: % units kept (units) or % FLOPs reduction (flops)."""
    sizes = cost_model.sizes
    layers = prunable_layers(cost_model, metric)
    if metric == "units":
        return {l: _clip(int(round(target / 100.0 * sizes[l])), sizes[l]) for l in layers}
    goal = target_macs(cost_model, target)

    def at(q):
        return {l: _clip(int(round(q * sizes[l])), sizes[l]) for l in layers}
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if macs_of(cost_model, at(mid)) > goal:
            hi = mid
        else:
            lo = mid
    best = min((at(lo), at(hi)), key=lambda c: abs(macs_of(cost_model, c) - goal))
    return match_flops(cost_model, best, goal, layers, tol=tol)


def sensitivity_floor(sensitivity, layers=None):
    """min over layers of the loss at the largest profiled keep ratio < 1 (the BN-recalibration offset)."""
    vals = []
    for l, losses in sensitivity.items():
        if layers is not None and l not in layers:
            continue
        sub = [r for r in losses if r < 1.0]
        if sub:
            vals.append(losses[max(sub)])
    return max(0.0, min(vals)) if vals else 0.0


def condition_sensitivity(sensitivity, floor=None, min_keep=0.0, layers=None):
    """Profiles with the offset `floor` (None/0: off, "auto": sensitivity_floor, float) removed and the keep
    ratios below `min_keep` dropped. Keep 1.0 stays 0. Returns a new {layer: {keep: loss}}."""
    if floor == "auto":
        floor = sensitivity_floor(sensitivity, layers)
    floor = float(floor or 0.0)
    out = {}
    for l, losses in sensitivity.items():
        c = {r: (0.0 if r >= 1.0 else max(0.0, v - floor)) for r, v in losses.items()
             if r >= 1.0 or r >= min_keep - 1e-9}
        out[l] = c
    return out


def _monotone_curves(sensitivity, layers):
    curves = {}
    for l in layers:
        losses = sensitivity[l]
        grid = sorted(losses.keys(), reverse=True)
        running, curve = 0.0, []
        for r in grid:
            running = max(running, losses[r])
            curve.append((r, running))
        if curve[0][0] < 1.0:
            curve.insert(0, (1.0, 0.0))
        curves[l] = curve
    return curves


def greedy_counts(cost_model, metric, target, sensitivity, tol=0.005, floor=None, min_keep=0.0):
    """Sensitivity budget (generalizes CausalRestructuringMethod.allocate_layer_budget to FLOPs)."""
    sizes = cost_model.sizes
    layers = [l for l in prunable_layers(cost_model, metric) if l in sensitivity]
    if floor or min_keep:
        sensitivity = condition_sensitivity(sensitivity, floor, min_keep, layers)
    curves = _monotone_curves(sensitivity, layers)
    pos = {l: 0 for l in layers}
    counts = {l: sizes[l] for l in layers}

    if metric == "units":
        total = sum(sizes)
        goal = target / 100.0 * total
        cur = lambda c: sum(c.values()) + sum(sizes[l] for l in range(len(sizes)) if l not in c)
    else:
        goal = target_macs(cost_model, target)
        cur = lambda c: macs_of(cost_model, c)

    while cur(counts) > goal:
        best, best_cost, best_counts = None, None, None
        now = cur(counts)
        for l in layers:
            p = pos[l]
            if p + 1 >= len(curves[l]):
                continue
            (_, loss0), (r1, loss1) = curves[l][p], curves[l][p + 1]
            trial = dict(counts)
            trial[l] = _clip(int(round(r1 * sizes[l])), sizes[l])
            removed = now - cur(trial)
            if removed <= 0:
                pos[l] += 1
                continue
            cost = (loss1 - loss0) / removed
            if best_cost is None or cost < best_cost:
                best, best_cost, best_counts = l, cost, trial
        if best is None:
            break
        if cur(best_counts) < goal:
            # last step: shrink `best` only as far as needed (bisection on its count)
            lo, hi = best_counts[best], counts[best]
            while hi - lo > 1:
                mid = (lo + hi) // 2
                trial = dict(counts)
                trial[best] = mid
                if cur(trial) < goal:
                    lo = mid
                else:
                    hi = mid
            counts[best] = hi
            if cur(counts) > goal:
                counts[best] = lo
            break
        counts = best_counts
        pos[best] += 1
    if metric == "flops":
        counts = match_flops(cost_model, counts, goal, layers, tol=tol)
    return counts


def dp_counts(cost_model, metric, target, sensitivity, bins=2000, tol=0.005, floor=None, min_keep=0.0):
    """SPDY-style DP: minimize sum_l loss_l(r_l) s.t. sum_l cost_l(r_l) <= budget over the keep grid."""
    sizes = cost_model.sizes
    layers = [l for l in prunable_layers(cost_model, metric) if l in sensitivity]
    if floor or min_keep:
        sensitivity = condition_sensitivity(sensitivity, floor, min_keep, layers)
    curves = _monotone_curves(sensitivity, layers)
    full_counts = {l: sizes[l] for l in layers}
    if metric == "units":
        base = sum(sizes)
        goal = target / 100.0 * base
        saving = lambda l, k: sizes[l] - k
    else:
        base = cost_model.full["macs"]
        goal = target_macs(cost_model, target)

        def saving(l, k):
            trial = dict(full_counts)
            trial[l] = k
            return base - macs_of(cost_model, trial)
    need = base - goal  # total saving required
    if need <= 0:
        return full_counts
    scale = bins / need
    # options per layer: (integer saving in bins, loss, count)
    opts = []
    for l in layers:
        o = []
        for r, loss in curves[l]:
            k = _clip(int(round(r * sizes[l])), sizes[l])
            o.append((int(np.floor(saving(l, k) * scale)), loss, k))
        opts.append(o)
    INF = float("inf")
    B = bins
    prev = np.full(B + 1, INF)
    prev[0] = 0.0
    back = []  # per layer: (source state, option index) for every target state
    for o in opts:
        ns = np.full(B + 1, INF)
        bp_s = np.full(B + 1, -1, dtype=np.int64)
        bp_j = np.full(B + 1, -1, dtype=np.int64)
        for j, (sv, loss, _) in enumerate(o):
            sv = min(max(sv, 0), B)
            cand = prev + loss
            if sv < B:  # targets t = s + sv < B, one source each
                c = cand[:B - sv]
                better = c < ns[sv:B]
                tgt = np.arange(sv, B)[better]
                ns[tgt] = c[better]
                bp_s[tgt] = tgt - sv
                bp_j[tgt] = j
            seg = cand[B - sv:]  # every s with s + sv >= B lands on the cap B
            m = int(np.argmin(seg))
            if seg[m] < ns[B]:
                ns[B] = seg[m]
                bp_s[B] = B - sv + m
                bp_j[B] = j
        back.append((bp_s, bp_j))
        prev = ns
    state = B if np.isfinite(prev[B]) else int(np.max(np.where(np.isfinite(prev))[0]))
    counts = {}
    for i in range(len(opts) - 1, -1, -1):
        bp_s, bp_j = back[i]
        counts[layers[i]] = opts[i][bp_j[state]][2]
        state = bp_s[state]
    if metric == "flops":
        counts = match_flops(cost_model, counts, goal, layers, tol=tol)
    return counts
