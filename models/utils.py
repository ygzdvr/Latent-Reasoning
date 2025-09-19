############################################################################
# Utility functions for the models
############################################################################

import torch
import torch.nn.functional as F

def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, x.shape[-1:], eps=1e-6).type_as(x)