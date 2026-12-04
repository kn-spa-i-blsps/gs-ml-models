import sampler_base as base

from typing import Optional

class BasicSampler(base.SamplerBase):
    def __init__(
        self,
        generator: base.ImageGenerator,
        model: base.Classifier,
        threshold: float = 0.5,
        batch_size: int = 16,
    ):
        super().__init__(generator, model)

        self.threshold = threshold
        self.batch_size = batch_size

    def sample(
            self,
            n: int,
            max_attempts: Optional[int],
            keep_rejected: bool = False
    ) -> base.SamplerResult:
        raise NotImplementedError
