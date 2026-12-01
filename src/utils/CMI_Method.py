# src/utils/CMI_Method.py
import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

def compute_causal_fingerprints_and_scores(
    model, 
    val_loader, 
    device, 
    max_profile_samples=256, 
    cache_dir="cache", 
    model_id=None,
    score_layers=None,
    max_batch=1024,
    amp_dtype=None,
    slow=False,
    fp_batch=256,
):
    """Calculates or loads cached activation fingerprints and single-unit causal ablation scores.

    score_layers: optional set of layer indices to score (units of other layers get score 0; used when
                  only block-internal channels are pruned). Part of the cache key via model_id.
    max_batch / amp_dtype: batching and autocast for models with a fast downstream-only path.
    """
    
    # 0. Check Disk Cache First
    if model_id is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{model_id}_causal_cache_fp32.pt")
        if os.path.exists(cache_path):
            print(f"--> [Cache Hit] Loading cached ablation scores & fingerprints from {cache_path}")
            cache_data = torch.load(cache_path, map_location="cpu", weights_only=False)
            return cache_data["fingerprints"], cache_data["ablation_scores"], cache_data["unit_map"]

    model.eval()
    
    # 1. Collect a fast calibration subset (default: 256 samples)
    val_imgs_list = []
    total_samples = 0
    for x, _ in val_loader:
        val_imgs_list.append(x)
        total_samples += x.size(0)
        if total_samples >= max_profile_samples:
            break
            
    val_imgs = torch.cat(val_imgs_list)[:max_profile_samples].to(device)

    # 2. Baseline Forward Pass & Feature Extraction (fp32: ablation scores can be ~1e-4)
    with torch.no_grad():
        baseline_logits = model(val_imgs)
        # Fingerprints in chunks (identical to one pass; keeps ImageNet-sized activations off the GPU)
        pooled = None
        for i in range(0, val_imgs.shape[0], fp_batch):
            acts = model.get_layer_activations(val_imgs[i:i + fp_batch])
            if pooled is None:
                pooled = [[] for _ in acts]
            for l_idx, act in enumerate(acts):
                pooled[l_idx].append((act.mean(dim=(2, 3)) if act.dim() == 4 else act).float().cpu())

    fps = []
    unit_map = []  # Maps global_idx -> (layer_idx, local_unit_idx)
    
    for l_idx, chunks in enumerate(pooled):
        fp = torch.cat(chunks).T.numpy()
        fps.append(fp)
        for u_idx in range(fp.shape[0]):
            unit_map.append((l_idx, u_idx))

    # Dead channels keep all-zero fingerprints; make_safe_fps handles them downstream
    all_fps = np.vstack(fps)

    ablation_scores = np.zeros(len(unit_map))
    
    # 3. tqdm progress bar over unit ablations
    print(f"--> [Cache Miss] Computing activation fingerprints and causal ablation scores ({len(unit_map)} units)...")
    if hasattr(model, "ablation_scores_fast") and not slow:
        # Same quantity, but only the network downstream of each layer is re-run, several units per batch
        ablation_scores = model.ablation_scores_fast(val_imgs, layers=score_layers, max_batch=max_batch,
                                                     amp_dtype=amp_dtype, progress=True)
        if score_layers is not None:
            ablation_scores = np.nan_to_num(ablation_scores, nan=0.0)
    else:
        with torch.no_grad():
            for global_idx, (l_idx, u_idx) in enumerate(tqdm(unit_map, desc="Computing Causal Ablation Scores", unit="unit")):
                if score_layers is not None and l_idx not in score_layers:
                    continue
                ablated_logits = model.forward_with_ablation(val_imgs, l_idx, u_idx)
                sim = F.cosine_similarity(baseline_logits, ablated_logits, dim=1).mean().item()
                ablation_scores[global_idx] = 1.0 - sim

    # 4. Save to Disk Cache
    if model_id is not None:
        torch.save({
            "ablation_scores": ablation_scores,
            "fingerprints": all_fps,
            "unit_map": unit_map
        }, cache_path)
        print(f"--> Saved causal metrics to {cache_path}")

    return all_fps, ablation_scores, unit_map

def compute_activation_fingerprints(model, data_loader, device, max_samples=256, pool=1):
    """
    Activation fingerprints only (no ablation). For conv layers, pool=1 uses the spatial mean
    (doc Step 2); pool>1 keeps a pool x pool spatial grid, so each channel's fingerprint has
    max_samples * pool^2 entries.
    """
    model.eval()
    per_layer = None
    seen = 0
    with torch.no_grad():
        for x, _ in data_loader:
            x = x[: max_samples - seen].to(device)
            acts = model.get_layer_activations(x)
            if per_layer is None:
                per_layer = [[] for _ in acts]
            for l_idx, act in enumerate(acts):
                if act.dim() == 4:
                    act = F.adaptive_avg_pool2d(act, pool) if pool > 1 else act.mean(dim=(2, 3), keepdim=True)
                    fp = act.permute(1, 0, 2, 3).reshape(act.shape[1], -1)
                else:
                    fp = act.T
                per_layer[l_idx].append(fp.float().cpu())
            seen += x.shape[0]
            if seen >= max_samples:
                break
    return np.vstack([torch.cat(chunks, dim=1).numpy() for chunks in per_layer])

def rearrange_neurons_front_loaded(ablation_scores, top_n_pct=15.0):
    total_units = len(ablation_scores)
    n_top = int(np.ceil((top_n_pct / 100.0) * total_units))
    
    sorted_indices = np.argsort(ablation_scores)[::-1]
    top_n_indices = sorted_indices[:n_top]
    remaining_indices = sorted_indices[n_top:]
    
    return top_n_indices, remaining_indices
