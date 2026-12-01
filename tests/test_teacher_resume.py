import importlib.util
import os

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _trainer():
    spec = importlib.util.spec_from_file_location("trainer", os.path.join(ROOT, "experiments", "train_teacher_cifar.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_interrupted_training_resumes_to_the_same_weights(tmp_path):
    common = ["--model", "resnet56", "--epochs", "3", "--max_batches", "2", "--batch_size", "8", "--num_workers", "0",
              "--synthetic_data", "--seed", "1"]
    a, b = str(tmp_path / "a.pth"), str(tmp_path / "b.pth")
    _trainer().main(common + ["--checkpoint", a])
    with pytest.raises(SystemExit) as e:
        _trainer().main(common + ["--checkpoint", b, "--stop_after_epochs", "1"])
    assert e.value.code == 3 and os.path.exists(b + ".resume.pt")
    assert torch.load(b + ".resume.pt", weights_only=False)["epoch"] == 1
    _trainer().main(common + ["--checkpoint", b])
    assert not os.path.exists(b + ".resume.pt")
    sa, sb = torch.load(a), torch.load(b)
    for k in sa:
        assert torch.allclose(sa[k].float(), sb[k].float(), atol=1e-6), k
