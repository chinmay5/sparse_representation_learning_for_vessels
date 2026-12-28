# Two-stage flow matching

Stage one learns dense bottleneck occupancy. Stage two learns normalized VAE
features on occupied coordinates. Generation samples occupancy, samples features
on that support, denormalizes them, and runs the frozen sparse occupancy decoder.

Both stages use `x_t = (1 - t) * noise + t * data` and target velocity
`data - noise`: **t=0 is noise; t=1 is data**. Sampling uses Euler integration.
The models alone scale embedding times by 1000, following TRELLIS. Training uses
AdamW, velocity MSE, and gradient clipping, with no EMA.

## Run

Use the existing project environment and run from the repository root. Keep the
sparse backend and attention backend used by your VAE. This package does not set
them or install dependencies. Its defaults target CUDA; CPU checks require
`generative_model.device=cpu generative_model.occupancy_model.use_flash_attention=false` and a working CPU sparse
backend.

The installed CPU spconv build used for verification cannot fuse convolution
bias during inference. Generation was checked using its unfused path in the
test harness; the package does not add a backend workaround. Full VAE decoding
and training on the target CUDA environment still need to be run.

The runner reads the merged project config of `load_config()` (`configs/local/` locally, `configs/cluster/` when
`SLURM_JOB_USER` is set). Its `generative_model` block (`generative.yaml`) holds `vae_checkpoint`, `output_dir` and the
flow settings; the other blocks supply the VAE class (`model`), parameters, dataset paths, and native volume dimensions
(`data`). The VAE must be an occupancy VAE with one output logit per voxel.

```bash
python -m generative_model.runner command=train-occupancy
python -m generative_model.runner command=train-features
```

Each command first caches the training posteriors in CPU memory, then trains
its stage; the VAE is released after caching. Every training scan is encoded as
is plus `anatomy_augmentation.copies` augmented copies (default 4, so 5x the
data). The `anatomy_augmentation` block lives in `generative.yaml` (top-level key) and is
shared with the dense baseline (`generative_model/anatomy_augmentation.py`). A copy
is a left-right flip with probability `flip_prob`, followed by a
smooth cubic B-spline elastic deformation (`control_spacing`,
`displacement_std` and the clip `max_displacement`, all in voxels), resampled
by inverse nearest-neighbour lookup inside the fixed grid. Copies are seeded by
`seed`, scan name and copy index, so the cache is rebuilt identically on resume.
Flips and 90-degree rotations from the voxel dataset are not used
(`augment=False`).

**Note on flips:** only scans whose dataset (filename prefix) is listed in
`flip_datasets` are ever flipped. By default this is `costa` (brain MRA), whose
anatomy is roughly left-right symmetric. Lung and airway datasets (`atm`,
`aiib`, `aeropath`, `hipas`, `parse`, `pulmonary`) are asymmetric, so they are
never mirrored: mirrored training scans would leak mirrored anatomy into
generated samples. All other copies get the elastic deformation only.

Posterior features are resampled on every dataset access.
Normalization statistics are computed over all cached posteriors, original and
augmented, include posterior variance, and weight every active voxel equally.

Both denoisers are regularized as in EDM: dropout inside each residual block,
before its second convolution (`generative_model.occupancy_model.dropout`,
`generative_model.feature_model.dropout`, default 0.1). Dropout adds no parameters, and sampling
runs the models in eval mode, so it is off during generation.

Every setting can be overridden with OmegaConf `key=value` arguments (the generative settings sit under
`generative_model.`). Overrides of keys that don't exist are rejected:

```bash
python -m generative_model.runner command=train-features \
  generative_model.vae_checkpoint=/path/to/vae.ckpt generative_model.training.epochs=1000 \
  generative_model.training.batch_size=2
```

Checkpoints are written after each epoch as `occupancy.pt` and `features.pt`
under `generative_model.output_dir` (`outputs/generative_model/skel_recall` locally,
a directory on the cluster share in `configs/cluster/generative.yaml`). Each stage also
saves the resolved merged config of the run (`occupancy.yaml` or `features.yaml`) there as a record.
Model constructor settings, including `patch_size`, must match training. Both stages
must use the same VAE and dataset geometry.

Resume and generation rebuild everything from the live merged config, so pass the same
`key=value` overrides that were used for training again. The saved `{stage}.yaml` lists the resolved values
used for training.

Resume to a **total** epoch count, retaining optimizer state, normalization
statistics, and Torch RNG state:

```bash
python -m generative_model.runner command=train-features \
  generative_model.training.resume=outputs/generative_model/skel_recall/features.pt \
  generative_model.training.epochs=3000
```

Data loading runs in the main process, which keeps posterior sampling on the
restored Torch RNG.

Generate samples from the trained checkpoints:

```bash
python -m generative_model.runner command=generate \
  generative_model.generation.num_samples=16
```

Samples use the native NIfTI array order and an identity affine, matching the
dense baseline. Grid dimensions come from `data.base_resolution`. The identity
affine does not preserve a source scan's physical spacing, origin, or orientation.
Samples are written one at a time as binary
`sample_0000.nii.gz`, etc., under `generative_model.generation.output_dir`; repeated runs replace
those filenames. Change the output directory to retain previous samples.

## Geometry and model choices

The voxel dataset transposes native NIfTI arrays by `(2, 1, 0)`. We reverse
`data.base_resolution` to get model XYZ, then divide by
`2 ** downsample_levels` for the bottleneck. Export through `save_volume`
reverses that transpose.
For native `[640, 640, 832]` and three VAE downsampling levels, model XYZ is
`(832, 640, 640)` and the bottleneck is `(104, 80, 80)`. Volume dimensions must
be divisible by the VAE factor; bottleneck dimensions must also be divisible by
`2 ** (len(generative_model.occupancy_model.channels) - 1)` for the dense U-Net.

Dense occupancy uses MONAI's 3D MAISI U-Net. Feature flow combines Direct3D-S2
sparse residual blocks with TRELLIS-style time modulation, Q/K normalization,
XYZ position embeddings, and global attention over occupied spatial patches.
The approved feature model remains 384 channels, eight blocks, six heads, and
128 local channels. It is unconditional; attention has quadratic compute cost
in the occupied patch count. These are adaptations to this project, not
TRELLIS checkpoints or a claim of equivalent trained quality.

Occupancy flow outputs continuous binary targets, thresholded directly at 0.5.
Decoder outputs are logits, thresholded after sigmoid. Empty generated support
is not repaired or resampled; errors propagate from the sparse operations.

## Modules

- `dataset.py`: cached original and augmented posteriors, and ragged batch
  collation.
- `anatomy_augmentation.py`: elastic deformation and left-right flip of sparse
  voxel sets, shared with the dense baseline.
- `model.py`: dense occupancy and sparse feature velocity models.
- `train.py`: flow losses and a trainer for either stage.
- `generation.py`: Euler sampling and sparse VAE decoding.
- `utils.py`: feature statistics, checkpoint loading, and NIfTI export.
- `run.py`: project integration used by the command-line runner.
- `runner.py`: entry point for training and generation commands.

Lower-level modules can also be used directly from notebooks without the CLI.
