from abc import ABC, abstractmethod
from typing import Any, Optional
from dataclasses import dataclass, field

@dataclass
class SampleData:
    image: Any
    is_good: bool
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class SamplerResult:
    good_images: list[SampleData] = field(default_factory=dict)
    rejected_images: list[SampleData] = field(default_factory=dict)

class SamplerBase(ABC):
    # Returns a SamplerResult containing up to n good images.
    @abstractmethod
    def sample(
        self, 
        n : int, 
        max_attempts : Optional[int], 
        **kwargs
    ) -> SamplerResult:
        pass