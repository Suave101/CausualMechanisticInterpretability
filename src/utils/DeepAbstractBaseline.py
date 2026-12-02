# src/utils/DeepAbstractBaseline.py
import copy
import os
import torch
import torch.nn as nn
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from src.utils.FineTuningMethod import fine_tune_submodel


def get_linear_layers(model: nn.Module):
    """Extracts all nn.Linear submodules from the model in execution order."""
    return [module for module in model.modules() if isinstance(module, nn.Linear)]


def evaluate_accuracy(model: nn.Module, data_loader: torch.utils.data.DataLoader, device: torch.device, mask_vector: torch.Tensor = None) -> float:
    """Evaluates classification accuracy of the network."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            if mask_vector is not None and hasattr(model, "forward_with_mask"):
                logits = model.forward_with_mask(x, mask_vector)
            else:
                logits = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return (correct / total) * 100.0 if total > 0 else 0.0


def recalibrate_batchnorm(model, val_loader, mask_vector, device, num_batches=50):
    """Recalibrates BatchNorm statistics after channel masking (fresh cumulative average).

    Matches CausalRestructuringMethod.recalibrate_batchnorm so both methods are
    evaluated under the same BN protocol (reset stats, momentum=None, 50 batches).
    """
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    saved_momentum = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    model.train()
    with torch.no_grad():
        for i, (x, _) in enumerate(val_loader):
            if i >= num_batches:
                break
            x = x.to(device)
            if hasattr(model, "forward_with_mask"):
                _ = model.forward_with_mask(x, mask_vector)
            else:
                _ = model(x)
    for bn, momentum in zip(bns, saved_momentum):
        bn.momentum = momentum
    model.eval()


def abstract_layer(
    sub_model: nn.Module,
    layer_idx: int,
    activations: np.ndarray,
    n_clusters: int,
    cluster_method: str,
    linear_layers: list,
    global_unit_offset: int
):
    """
    Applies Algorithm 1 from Ashok et al. (2020) to a single layer:
    1. Clusters raw activation vectors.
    2. Selects representative neurons rep(C) closest to centroids.
    3. Sums outgoing weights into representative neurons: W_{*, rep(C)}^{(l)} <- sum_{i in C} W_{*, i}^{(l)}.
    4. Zeroes out outgoing weights of non-representative neurons.
    """
    n_units = activations.shape[0]
    actual_k = min(max(1, n_clusters), n_units)
    
    if actual_k == n_units:
        labels = np.arange(n_units)
    else:
        if cluster_method.lower() == "kmeans":
            clusterer = KMeans(n_clusters=actual_k, random_state=42, n_init=5)
        else:
            clusterer = AgglomerativeClustering(n_clusters=actual_k, metric="euclidean", linkage="average")
        labels = clusterer.fit_predict(activations)

    layer_kept = []
    layer_mask_indices = []

    has_linear = (linear_layers is not None and (layer_idx + 1) < len(linear_layers))
    next_linear = linear_layers[layer_idx + 1] if has_linear else None

    for c_id in range(actual_k):
        members = np.where(labels == c_id)[0]
        if len(members) == 0:
            continue
        
        if len(members) == 1:
            rep = members[0]
        else:
            cluster_fps = activations[members]
            centroid = cluster_fps.mean(axis=0)
            dists = np.linalg.norm(cluster_fps - centroid, axis=1)
            rep = members[np.argmin(dists)]

        layer_kept.append(rep)
        layer_mask_indices.append(global_unit_offset + rep)

        if next_linear is not None:
            with torch.no_grad():
                summed_outgoing = next_linear.weight.data[:, members].sum(dim=1)
                next_linear.weight.data[:, rep] = summed_outgoing
                
                non_reps = [m for m in members if m != rep]
                if len(non_reps) > 0:
                    next_linear.weight.data[:, non_reps] = 0.0

    return layer_kept, layer_mask_indices


def deepabstract_activations(teacher_model, loader, device, num_calibration_samples, cache_path):
    """Per-layer activation matrices (units x samples; conv maps mean-pooled over space), cached on disk.
    Shared by run_deepabstract_baseline (units budget) and the suite's FLOPs-budget DeepAbstract selector."""
    if os.path.exists(cache_path):
        print(f"--> [Cache Hit] Loading DeepAbstract activations from {cache_path}")
        layer_activations = torch.load(cache_path, weights_only=False)
    else:
        print(f"--> [Cache Miss] Extracting DeepAbstract layer activations ({num_calibration_samples} samples)...")
        teacher_model.eval()
        layer_fps_list = []
        total_samples = 0

        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                batch_acts = teacher_model.get_layer_activations(x)
                
                if not layer_fps_list:
                    layer_fps_list = [[] for _ in range(len(batch_acts))]
                
                for l_idx, act in enumerate(batch_acts):
                    if act.dim() == 4:
                        act_pooled = act.mean(dim=(2, 3))
                    else:
                        act_pooled = act
                    layer_fps_list[l_idx].append(act_pooled.T.cpu().numpy())
                
                total_samples += x.size(0)
                if total_samples >= num_calibration_samples:
                    break

        layer_activations = [
            np.concatenate(fps, axis=1)[:, :num_calibration_samples]
            for fps in layer_fps_list
        ]
        torch.save(layer_activations, cache_path)
        print(f"--> Saved activation fingerprints to {cache_path}")

    return layer_activations


def run_deepabstract_baseline(
    teacher_model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    reduction_rate: float = 0.4,
    accuracy_threshold: float = None,
    cluster_method: str = "kmeans",
    device: torch.device = torch.device("cpu"),
    num_calibration_samples: int = 54000,
    train_loader: torch.utils.data.DataLoader = None,
    model_id: str = "default_model",
    cache_dir: str = "cache",
    ft_epochs: int = 0,
    **kwargs
):
    """
    Executes DeepAbstract framework (Ashok et al., 2020) with Activation Caching and PyTorch 2.6 Compatibility.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{model_id}_deepabstract_activations.pt")
    layer_activations = deepabstract_activations(teacher_model, val_loader, device, num_calibration_samples, cache_path)

    sub_model = copy.deepcopy(teacher_model).to(device)
    linear_layers = get_linear_layers(sub_model)

    global_kept_indices = []
    global_unit_offset = 0
    total_orig_units = 0
    total_kept_units = 0

    for l_idx, fp in enumerate(layer_activations):
        n_units = fp.shape[0]
        total_orig_units += n_units
        
        if accuracy_threshold is not None:
            low = 1
            high = n_units
            best_k = n_units
            
            while low <= high:
                mid = (low + high) // 2
                temp_model = copy.deepcopy(sub_model)
                temp_lineable = get_linear_layers(temp_model)
                
                abstract_layer(
                    temp_model, l_idx, fp, mid, cluster_method, 
                    temp_lineable, global_unit_offset
                )
                acc = evaluate_accuracy(temp_model, val_loader, device)
                
                if acc >= accuracy_threshold:
                    best_k = mid
                    high = mid - 1
                else:
                    low = mid + 1
            target_k = best_k
        else:
            target_k = max(1, int(round(n_units * (1.0 - reduction_rate))))

        layer_kept, mask_indices = abstract_layer(
            sub_model, l_idx, fp, target_k, cluster_method, 
            linear_layers, global_unit_offset
        )

        global_kept_indices.extend(mask_indices)
        global_unit_offset += n_units
        total_kept_units += len(layer_kept)

    mask_vector = torch.zeros(total_orig_units, device=device)
    mask_vector[global_kept_indices] = 1.0

    recalibrate_batchnorm(sub_model, val_loader, mask_vector, device)

    sub_model.eval()
    correct_zs = 0
    correct_agr = 0
    total_test_samples = 0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            teacher_logits = teacher_model(x)
            teacher_preds = teacher_logits.argmax(dim=1)

            if hasattr(sub_model, "forward_with_mask"):
                abs_logits = sub_model.forward_with_mask(x, mask_vector)
            else:
                abs_logits = sub_model(x)

            abs_preds = abs_logits.argmax(dim=1)
            correct_zs += (abs_preds == y).sum().item()
            correct_agr += (abs_preds == teacher_preds).sum().item()
            total_test_samples += y.size(0)

    zs_acc = (correct_zs / total_test_samples) * 100.0
    zs_agreement = (correct_agr / total_test_samples) * 100.0

    print("\n--- [DeepAbstract Zero-Shot Abstraction (Ashok et al. 2020)] ---")
    print(f"  -> Units Retained: {total_kept_units} / {total_orig_units} ({total_kept_units/total_orig_units*100:.1f}%)")
    print(f"  -> Zero-Shot Accuracy: {zs_acc:.2f}%")
    print(f"  -> Zero-Shot Teacher Agreement: {zs_agreement:.2f}%")

    ft_acc, ft_agreement = zs_acc, zs_agreement
    if ft_epochs > 0 and train_loader is not None:
        ft_res = fine_tune_submodel(
            sub_model=sub_model,
            teacher_model=teacher_model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            mask_vector=mask_vector,
            ft_epochs=ft_epochs
        )
        ft_acc = ft_res["ft_acc"]
        ft_agreement = ft_res["ft_agreement"]

    return {
        "method": "DeepAbstract_Exact",
        "total_units": total_orig_units,
        "kept_units": total_kept_units,
        "zs_acc": zs_acc,
        "zs_agreement": zs_agreement,
        "ft_acc": ft_acc,
        "ft_agreement": ft_agreement
    }
