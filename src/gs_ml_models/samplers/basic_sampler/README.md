# Basic sampler
## BasicSampler
An implementation of a basic rejection sampler.
- `BasicSampler(generator, model, threshold=0.5, batch_size=16, resize_mode='stretch')`
    - `generator` - a callable producing `(image, metadata)` pairs with `(3, H, W)` images.
    - `model` - a classifier accepting a batch tensor of shape `(B, 3, *STANDARD_SIZE)` that returns per-image quality scores convertible to a 1D tensor of length `B`.
    - `threshold` - the acceptance threshold that an image's quality must be higher or equal to in order to be classified as a good image.
    - `batch_size` - maximum number of images scored per `model.predict()` call.
    - `resize_mode` - resizing strategy passed to `image_adapter.to_standard_size()` used to resize images of non-standard size for the classifier (`'stretch'`, `'crop'` or `'pad'`).
- `sample(n, keep_rejected=False, max_attempts=None)`
    - `max_attempts` - an upper bound on the amount of images generated and evaluated. If `max_attempts` is `None`, it gets set to `20 * n` by default.

## BasicGenerator
A pseudo-random generator that creates random views from a `SplatRenderer`.
- `BasicGenerator(renderer, *, height=480, width=640, fov_deg=60.0, k_target_gaussians=3, min_distance_ratio=0.15, max_distance_ratio=0.5, camera_jitter_ratio=0.05, bg_color=(0.0, 0.0, 0.0), under_water_render=False, seed=None)`
    - `renderer` - an implementation of `SplatRenderer`.
    - `height` - the height of the output image.
    - `width` - the width of the output image.
    - `fov_deg` - horizontal field of view in degrees.
    - `k_target_gaussians` - number of gaussian ceters averaged to compute the look-at target.
    - `min_distance_ratio` - minimum sphere-sampling distance as a fraction of `scene_diameter`.
    - `max_distance_ratio` - maximum sphere-sampling distance as a fraction of `scene_diameter`.
    - `camera_jitter_ratio` - standard deviation of isotropic Gaussian jitter around `dataset_cameras` as a fraction of `scene_diameter`, when `dataset_cameras` are provided by the renderer.
    - `bg_color` - `(R, G, B)` background color in `[0.0, 1.0]` passed to the renderer. Ignored in underwater mode.
    - `under_water_render` - when set to `True`, enabled `renderer.render_underwater()` if it is provided by the renderer.
    - `seed` - seed for the random number generator.
- `__call__()` - samples a new camera pose and renders the scene. Returns a `tuple[Image, Metadata]`.

## SplatRenderer
Specifies the protocol that `BasicGenerator` expects from a renderer.
### Required contract
- `splats['means']` - a non-empty collection of 3D gaussian centers with shape `(N, 3)` convertible via `torch.as_tensor()`
- `render(c2w, K, width, height, bg_color)` - renders a single view inside a `torch.no_grad()` context. Returns a tensor of shape `(H, W, 3)`.
    - `c2w` - `(4, 4)` `float32` numpy camera-to-world matrix using the OpenCV convention
    - `K` - `(3, 3)` `float32` numpy pinhole intrinsics matrix.
    - `width` - output image width.
    - `height` - output image height.
    - `bg_color` - `(R, G, B)` background color in `[0.0, 1.0]`.
### Optional capabilities
- `approximate_world_up()` - normalized `(3,)` vector used to level the camera. When absent, `[0.0, 1.0, 0.0]` is used.
- `dataset_cameras` - an array-like of shape `(M, 3)` specifying the COLMAP camera positions. Used to select the camera position for the sample. When absent, positions are sampled on a sphere around the target.
- `render_underwater(c2w, K, width, height)` and `water_renderer` - invoked instead of `render()` when `under_water_render` is `True`.

## Example
The `WaterGsplatRenderer` in the below example is provided by the [gaussian-sampling](https://github.com/kn-spa-i-blsps/gaussian-sampling) repo.

```python
from gs_ml_models.samplers.basic_sampler.basic_generator import BasicGenerator
from gs_ml_models.samplers.basic_sampler.basic_sampler import BasicSampler

# Provided by gaussian-sampling.
from gaussiansampler.sampling.water_gsplat_renderer import WaterGsplatRenderer

renderer = WaterGsplatRenderer('path/to/scene.ply')

generator = BasicGenerator(
    renderer,
    under_water_render=True,
    seed=42,
)

# classifier can be any model implementing .predict(batch) -> scores
classifier = ...

sampler = BasicSampler(
    generator=generator,
    model=classifier,
    threshold=0.5,
)

result = sampler.sample(n=10)
```

## Running tests
All unit tests use a mock renderer and do not require a GPU.
```bash
uv sync
uv run pytest -v
```