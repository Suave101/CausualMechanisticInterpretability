# src/utils/FineTuningMethod.py
import time
import torch
import torch.nn.functional as F
import torch.optim as optim

class EMAModel:
    """Exponential Moving Average (EMA) Parameter Smoother[cite: 23]."""
    def __init__(self, model, decay=0.98):
        self.model = model
        self.decay = decay
        self.shadow = {
            n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad
        }
        # BN running statistics are smoothed too, so they match the EMA weights
        self.buffer_shadow = {
            n: b.data.clone() for n, b in model.named_buffers() if b.dtype.is_floating_point
        }
        self.backup = {}
        self.buffer_backup = {}

    def update(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = (1.0 - self.decay) * p.data + self.decay * self.shadow[n]
        for n, b in self.model.named_buffers():
            if n in self.buffer_shadow:
                self.buffer_shadow[n] = (1.0 - self.decay) * b.data + self.decay * self.buffer_shadow[n]

    def apply_shadow(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                self.backup[n] = p.data.clone()
                p.data.copy_(self.shadow[n])
        for n, b in self.model.named_buffers():
            if n in self.buffer_shadow:
                self.buffer_backup[n] = b.data.clone()
                b.data.copy_(self.buffer_shadow[n])

    def restore(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                p.data.copy_(self.backup[n])
        for n, b in self.model.named_buffers():
            if n in self.buffer_backup:
                b.data.copy_(self.buffer_backup[n])

def kd_loss_fn(student_logits, teacher_logits, labels, T=2.0, alpha=0.85):
    """Knowledge Distillation Loss combining soft KL-Divergence and Cross-Entropy[cite: 23, 24]."""
    soft_teacher = F.softmax(teacher_logits / T, dim=1)
    soft_student = F.log_softmax(student_logits / T, dim=1)
    kl = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (T ** 2)
    ce = F.cross_entropy(student_logits, labels)
    return alpha * kl + (1.0 - alpha) * ce

def fine_tune_submodel(
    sub_model,
    teacher_model,
    train_loader,
    test_loader,
    device,
    mask_vector=None,
    ft_epochs=5,
    lr=1e-3,
    beta=0.98,
    T=2.0,
    alpha=0.85,
    optimizer_name="adam",
    weight_decay=0.0,
    cosine=False,
    max_batches=None,
):
    """
    Executes Knowledge Distillation (KD) fine-tuning with Exponential Moving Average (EMA)[cite: 23].
    Enforces channel masking throughout training and evaluation if mask_vector is provided.
    optimizer_name "sgd" uses momentum 0.9 (Nesterov); cosine=True decays the LR to 0 over all steps.
    max_batches limits batches per epoch (smoke tests).
    """
    print(f"\n--- [Step 5: Fine-Tuning via KD + EMA ({ft_epochs} Epochs)] ---")
    if optimizer_name == "sgd":
        optimizer = optim.SGD(sub_model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(sub_model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = ft_epochs * (max_batches or len(train_loader))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps)) if cosine else None
    ema = EMAModel(sub_model, decay=beta)
    
    teacher_model.eval()
    sub_model.train()

    t0_ft = time.time()
    for epoch in range(ft_epochs):
        running_loss = 0.0
        sub_model.train()
        for bi, (bx, by) in enumerate(train_loader):
            if max_batches is not None and bi >= max_batches:
                break
            bx, by = bx.to(device), by.to(device)
            with torch.no_grad():
                t_logits = teacher_model(bx)
            optimizer.zero_grad()
            
            if mask_vector is not None and hasattr(sub_model, "forward_with_mask"):
                s_logits = sub_model.forward_with_mask(bx, mask_vector)
            else:
                s_logits = sub_model(bx)

            loss = kd_loss_fn(s_logits, t_logits, by, T=T, alpha=alpha)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            ema.update()
            running_loss += loss.item()
        print(f"  -> FT Epoch {epoch+1}/{ft_epochs} | Loss: {running_loss/len(train_loader):.4f}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ema.apply_shadow()
    sub_model.eval()
    teacher_model.eval()

    total_correct = 0
    total_agreement = 0
    total_samples = 0

    with torch.no_grad():
        for bx, by in test_loader:
            bx, by = bx.to(device), by.to(device)
            t_preds = teacher_model(bx).argmax(dim=1)
            
            if mask_vector is not None and hasattr(sub_model, "forward_with_mask"):
                ft_logits = sub_model.forward_with_mask(bx, mask_vector)
            else:
                ft_logits = sub_model(bx)

            ft_preds = ft_logits.argmax(dim=1)

            total_correct += (ft_preds == by).sum().item()
            total_agreement += (ft_preds == t_preds).sum().item()
            total_samples += by.size(0)

    ema.restore()

    ft_acc = (total_correct / total_samples) * 100.0 if total_samples > 0 else 0.0
    ft_agreement = (total_agreement / total_samples) * 100.0 if total_samples > 0 else 0.0
    ft_time = time.time() - t0_ft

    print(f"\n--- [Step 6: Post Fine-Tuning Results ({ft_time:.1f}s)] ---")
    print(f"  -> Fine-Tuned Accuracy:  {ft_acc:.2f}%")
    print(f"  -> Fine-Tuned Teacher Agreement: {ft_agreement:.2f}%")

    return {
        "ft_acc": ft_acc,
        "ft_agreement": ft_agreement,
        "ft_time": ft_time
    }
