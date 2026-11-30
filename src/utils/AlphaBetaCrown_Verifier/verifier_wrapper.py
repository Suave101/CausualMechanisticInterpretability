# src/utils/AlphaBetaCrown_Verifier/verifier_wrapper.py
import torch

class AlphaBetaCrownVerifier:
    """Wrapper interface for formal neural network verification bounds using alpha-beta-CROWN."""
    def __init__(self, model: torch.nn.Module):
        self.model = model

    def verify_robustness(self, input_tensor: torch.Tensor, epsilon: float = 0.03) -> dict:
        """Computes certified lower bounds for perturbed inputs.

        NOTE: alpha-beta-CROWN is not integrated yet. This stub performs no
        verification and must not be reported as a certified result.
        """
        return {
            "status": "not_implemented",
            "epsilon": epsilon,
            "min_margin": None,
        }