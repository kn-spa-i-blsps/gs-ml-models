import numpy as np
import torch

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Optional, Protocol
from dataclasses import dataclass, field

Image = Prediction = np.ndarray | torch.Tensor
Metadata = dict[str, Any]

# Our generator's type. A callable which returns the image data (either as
# a numpy array or as a torch tensor) and a dictionary with the metadata.
# The returned image should be of the shape (3, H, W).
ImageGenerator = Callable[[], tuple[Image, Metadata]]

# The type for our classification model.
class Classifier(Protocol):
    @abstractmethod
    def predict(self, X: Image) -> Prediction:
        raise NotImplementedError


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

        return float(len(self.good_images)) / float(self.total_generated);

class SamplerBase(ABC):
    def __init__(self, generator: ImageGenerator, model: Classifier):
        self.generator = generator
        self.model = model

    # Returns a SamplerResult containing up to n good images.
    @abstractmethod
    def sample(
        self, 
        n : int, 
        keep_rejected : bool = False,
        **kwargs
    ) -> SamplerResult:
        pass