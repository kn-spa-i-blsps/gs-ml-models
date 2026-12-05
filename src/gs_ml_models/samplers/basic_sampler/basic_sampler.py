from gs_ml_models import image_adapter
from gs_ml_models.samplers import sampler_base as base

import torch
from typing import Optional, Literal

# Possible modes for image resizing.
Modes = Literal['stretch', 'crop', 'pad']

# Prepares a single image for prediction by the model (converts it to a tensor
# and resizes it to the standard size).
def _prepare_image(raw_image: base.Image, mode: Modes) -> torch.Tensor:
    prepared_image = torch.as_tensor(raw_image).detach().cpu()

    if raw_image.ndim != 3 or raw_image.shape[0] != 3:
        raise ValueError('Expected image of shape (3, H, W), got '
                            f'{tuple(raw_image.shape)} instead.')

    if (prepared_image.shape[1:] != image_adapter.STANDARD_SIZE or 
        prepared_image.dtype != torch.float32):

        prepared_image = image_adapter.to_standard_size(prepared_image, 
                                                        mode=mode,
                                                        to_float=True)

    return prepared_image

class BasicSampler(base.SamplerBase):
    def __init__(
        self,
        generator: base.ImageGenerator,
        model: base.Classifier,
        threshold: float = 0.5,
        batch_size: int = 16,
        resize_mode: Modes = 'stretch'
    ):
        super().__init__(generator, model)

        self.threshold = threshold
        self.batch_size = batch_size
        self.resize_mode = resize_mode

    def sample(
            self,
            n: int,
            keep_rejected: bool = False,
            max_attempts: Optional[int] = None
    ) -> base.SamplerResult:
        if n < 0:
            raise ValueError(f'n must be >= 0 ({n} given).');

        if max_attempts <= 0:
            raise ValueError(f'max_attempts must be > 0 ({max_attempts} given)')

        if max_attempts is None:
            max_attempts = 20 * n

        total_generated = 0
        good_images: list[base.SampleItem] = []
        rejected_images: list[base.SampleItem] = []

        while len(good_images) < n and total_generated < max_attempts:
            current_batch_size = min(self.batch_size, max_attempts - total_generated)
            images: list[torch.Tensor] = []
            metas: list[base.Metadata] = []
            
            for i in range(current_batch_size):
                image, metadata = self.generator()
                images.append(_prepare_image(image, self.resize_mode))
                metas.append(metadata)

            batch = torch.stack(images, dim=0)

            scores = self.model.predict(batch)
            scores = torch.as_tensor(scores).flatten()

            if scores.shape[0] != current_batch_size:
                raise ValueError(f'Model returned invalid number of results ('
                                 f'{scores.shape[0]} when {current_batch_size}'
                                 f' was expected).')

            for image, meta, score in zip(images, metas, scores):
                total_generated += 1

                if score >= self.threshold:
                    good_images.append(base.SampleItem(image, True, meta))

                    if len(good_images) == n:
                        break
                elif keep_rejected:
                    rejected_images.append(base.SampleItem(image, False, meta))

        return base.SamplerResult(total_generated, good_images, rejected_images)
