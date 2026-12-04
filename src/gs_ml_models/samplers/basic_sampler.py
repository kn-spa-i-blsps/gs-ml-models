import sampler_base as base
from .. import image_adapter

import torch
from typing import Optional, Any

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
            keep_rejected: bool = False,
            max_attempts: Optional[int] = None
    ) -> base.SamplerResult:
        if max_attempts is None:
            max_attempts = 20 * n

        total_generated = 0
        good_images: list[base.SampleItem] = []
        rejected_images: list[base.SampleItem] = []

        while len(good_images) < n and total_generated < max_attempts:
            current_batch_size = min(self.batch_size, max_attempts - total_generated)
            raw_images: list[base.Image] = []
            metas: list[base.Metadata] = []
            
            for i in range(current_batch_size):
                image, metadata = self.generator()
                raw_images.append(image)
                metas.append(metadata)

            batch = torch.stack(raw_images)
            batch = image_adapter.to_standard_size(batch)

            scores = self.model.predict(batch)
            scores = torch.as_tensor(scores)

            if scores.shape[0] != current_batch_size:
                raise ValueError(f'Model returned invalid number of results ('
                                 f'{scores.shape[0]} when {current_batch_size}'
                                 f' was expected).');

            for image, meta, score in raw_images, metas, scores:
                total_generated += 1

                if score >= self.threshold:
                    good_images.append(base.SampleItem(image, True, meta))
                elif keep_rejected:
                    rejected_images.append(base.SampleItem(image, False, meta))

        return base.SamplerResult(total_generated, good_images, rejected_images)