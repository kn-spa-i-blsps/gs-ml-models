import numpy as np
import torch

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Optional, Protocol
from dataclasses import dataclass, field

Image = Prediction = np.ndarray | torch.Tensor
Metadata = dict[str, Any]

# The type for our classification model.
class Classifier(Protocol):
    def predict(self, X: Image) -> Prediction: ...

@dataclass
class SampleItem:
    image: Any
    is_good: bool
    metadata: Metadata = field(default_factory=dict)
    rejection_reason: Optional[dict[str, Any]] = None

@dataclass
class SamplerResult:
    total_generated : int

    good_images: list[SampleItem] = field(default_factory=list)
    rejected_images: list[SampleItem] = field(default_factory=list)

    @property
    def generated_count(self) -> int:
        return self.total_generated

    @property
    def acceptance_rate(self) -> float:
        if self.total_generated == 0.0:
            return 0.0

        return float(len(self.good_images)) / float(self.total_generated)

class SamplerBase(ABC):
    def __init__(self, model: Classifier):
        self.model = model

    # Returns a SamplerResult containing up to n good images.
    @abstractmethod
    def sample(
        self, 
        n : int, 
        keep_rejected : bool = False,
    ) -> SamplerResult:
        pass