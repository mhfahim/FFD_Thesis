import os
import random
from typing import Optional

import numpy as np


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set seeds for reproducibility across Python + NumPy.
    Torch/Qiskit will be added later if needed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    # If later you add torch:
    # - set torch.manual_seed, cuda seeds, and deterministic flags here.
    # For CP-0 we keep it minimal and deterministic within our smoke pipeline.
