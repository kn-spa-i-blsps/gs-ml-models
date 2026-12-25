from gs_ml_models import image_adapter
from gs_ml_models.samplers import sampler_base as base

import torch
from typing import Optional, Literal, Callable

# Possible modes for image resizing.
Modes = Literal['stretch', 'crop', 'pad']

# Our generator's type. A callable which returns the image data (either as
# a numpy array or as a torch tensor) and a dictionary with the metadata.
# The returned image should be of the shape (3, H, W).
ImageGenerator = Callable[[], tuple[base.Image, base.Metadata]]

# Prepares a single image for prediction by the model. Returns the prepared image
# in its original size and resized to the standard image size.
def _prepare_image(
        raw_image: base.Image, 
        mode: Modes
) -> tuple[torch.Tensor, torch.Tensor]:
    prepared_image = torch.as_tensor(raw_image).detach().cpu()

    if prepared_image.ndim != 3 or prepared_image.shape[0] != 3:
        raise ValueError('Expected image of shape (3, H, W), got '
                            f'{tuple(raw_image.shape)} instead.')

    # Convert prepared_image to torch.float32 if necessary.
    if prepared_image.dtype != torch.float32:
        if prepared_image.dtype == torch.uint8:
            prepared_image = prepared_image.to(torch.float32) / 255.0
        else:
            prepared_image = prepared_image.to(torch.float32)

    if prepared_image.shape[1:] != image_adapter.STANDARD_SIZE:
        resized_image = image_adapter.to_standard_size(prepared_image, 
                                                        mode=mode,
                                                        to_float=True)
    else:
        resized_image = prepared_image


    return prepared_image, resized_image

class BasicSampler(base.SamplerBase):
    def __init__(
        self,
        generator: ImageGenerator,
        model: base.Classifier,
        threshold: float = 0.5,
        batch_size: int = 16,
        resize_mode: Modes = 'stretch'
    ):
        super().__init__(model)

        if batch_size <= 0:
            raise ValueError(f'batch_size must be positive ({batch_size}'
                             ' provided)')

        self.generator = generator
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
            raise ValueError(f'n must be >= 0 ({n} given).')

        if max_attempts is None:
            max_attempts = 20 * n
        elif max_attempts <= 0:
            raise ValueError(f'max_attempts must be > 0 ({max_attempts} given)')

        total_generated = 0
        good_images: list[base.SampleItem] = []
        rejected_images: list[base.SampleItem] = []

        while len(good_images) < n and total_generated < max_attempts:
            current_batch_size = min(self.batch_size, max_attempts - total_generated)
            resized_images: list[torch.Tensor] = []
            original_images: list[torch.Tensor] = []
            metas: list[base.Metadata] = []
            
            for _ in range(current_batch_size):
                image, metadata = self.generator()

                original_image, resized_image = _prepare_image(image, self.resize_mode)
                resized_images.append(resized_image)
                original_images.append(original_image)

                metas.append(metadata)

            batch = torch.stack(resized_images, dim=0)

            with torch.no_grad():
                scores = self.model.predict(batch)

            scores = torch.as_tensor(scores).detach().cpu().flatten()

            if scores.shape[0] != current_batch_size:
                raise ValueError(f'Model returned invalid number of results ('
                                 f'{scores.shape[0]} when {current_batch_size}'
                                 f' was expected).')

            for image, meta, score in zip(original_images, metas, scores):
                total_generated += 1

                if score >= self.threshold:
                    good_images.append(base.SampleItem(image, True, meta))

                    if len(good_images) == n:
                        break
                elif keep_rejected:
                    rejected_images.append(base.SampleItem(image, False, meta))

        return base.SamplerResult(total_generated, good_images, rejected_images)
