# VAEsselSparse: Sparse Volumetric Representation Learning for Vessel-Like Anatomical Structures

![Overview of VAEsselSparse](assets/vaesselsparse_overview.png)

Official code for **"Sparse Volumetric Representation Learning for Vessel-Like Anatomical Structures"**.

Vessels and airways fill only a small part of a scan. VAEsselSparse uses this sparsity to learn compact latent representations directly from whole-organ segmentation masks at 0.5 mm resolution, without first reducing them to centerline graphs. This repository covers the three parts of the paper:

1. **Reconstruction**: a sparse convolution + sparse attention VAE that compresses a 640×640×832 mask by 8×8×8 and decodes it back to voxels.
2. **Generative modeling**: two-stage flow matching on the VAE latents. The first stage generates the occupied latent positions, the second the features at those positions.
3. **Representation learning**: classification of INSTED, TopCoW and TopAneu from the learned latents, compared with graph networks and dense volumetric models.

It also contains the dense VAE and MedVAE baselines, the ablations, the evaluation metrics and the t-SNE plots.

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Configuration System](#configuration-system)
- [Data Setup](#data-setup)
- [Which Command Reproduces Which Table](#which-command-reproduces-which-table)
- [Part 1: Reconstruction](#part-1-reconstruction)
- [Part 2: Generative Modeling](#part-2-generative-modeling)
- [Part 3: Representation Learning](#part-3-representation-learning)
- [Ablations](#ablations)
- [Evaluation & Metrics](#evaluation--metrics)
- [t-SNE Visualization](#t-sne-visualization)
- [Checkpoints](#checkpoints)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Repository Structure

```
.
├── environment_setup.py         # load_config(): YAML config + command-line overrides, used by every script
├── configs/
│   ├── local/                   # workstation config: dataset.yaml, vae_training.yaml, generative.yaml
│   └── cluster/                 # same files for SLURM jobs
├── voxel_dataset.py             # sparse dataset, occupancy cache and skeleton cache
├── train_vae.py                 # Part 1: train VAEsselSparse
├── inference_vae_ours.py        # Part 1: test-set reconstruction and metrics
├── direct3d_s2/                 # sparse VAE architecture (adapted from Direct3D-S2)
├── generative_model/            # Part 2: two-stage flow matching (see its README)
├── representation_learning/     # Part 3: classification benchmark
│   ├── prepare.py, run.py, summarize.py, run_all.sh   # entry points
│   ├── preprocessing/           # INSTED, TopCoW and TopAneu volumes
│   ├── datasets/, graphs/, features/                  # labels, Voreen graphs, frozen VAE features
│   └── methods/, experiments/   # classifiers and per-task settings
├── dense_conv_baseline/         # dense VAE baseline and its latent flow matching
├── medVAE_baselines/            # MedVAE baseline
├── ablations/                   # sparse attention, Skeleton Recall loss, matched-crop COSTA study
├── metrics/                     # reconstruction and generative metrics (see its README)
├── visualizations/              # t-SNE of the latent spaces
├── assets/                      # overview figure
└── bootstrap/                   # preprocessing of the reconstruction datasets
```

---

## Installation

Developed with **Python 3.13.5** and **PyTorch 2.6.0 (CUDA 12.4)** on an **NVIDIA RTX A6000 (48 GB)**.

```bash
git clone https://github.com/chinmay5/sparse_representation_learning_for_vessels.git
cd sparse_representation_learning_for_vessels

python3.13 -m venv .venv
source .venv/bin/activate

# 1) PyTorch, matched to your CUDA version
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

2\) Install the packages listed in [requirements.txt](requirements.txt). Three of them need extra care:

- **torchsparse** (2.1.0) is the sparse convolution backend. Build it from [source](https://github.com/mit-han-lab/torchsparse) against your PyTorch and CUDA versions.
- **flash-attn** is optional. The training and inference scripts select `xformers` for sparse attention.
- **medvae** is only needed for the MedVAE baseline. It requires an older NumPy, so install it in a separate environment.

---

## Configuration System

- `configs/local/` is used by default, and `configs/cluster/` when the environment variable `SLURM_JOB_USER` is set.
- Any setting can be overridden on the command line as `some.nested.key=value`:

```bash
python train_vae.py training.batch_size=2 training.output_dir=outputs/my_run
```

Run all commands **from the repository root**.

---

## Data Setup

### 1. Download the released files

The split files, the TopCoW cross-validation folds and the Voreen vessel graphs are released separately from this repository: TODO (link).

### 2. Set the paths

The configs contain placeholders instead of real folders. Replace them at the top of `configs/local/dataset.yaml` (and `configs/cluster/dataset.yaml` if you use SLURM). All other paths are derived from them.

| Placeholder | Config key | What it is |
|---|---|---|
| `/path/to/DATA_ROOT` | `data_root` | Working data: released split files and graphs, preprocessed masks, and caches |
| `/path/to/RAW_DATA_ROOT` | `raw_data_root` | Original datasets as downloaded. Only needed for preprocessing and for the TopCoW and TopAneu labels |
| `/path/to/VESSELTOK_ROOT` | `vesseltok_root` | Clone of the [VesselTok repository](https://github.com/chinmay5/vessel_tok). Only needed for the comparison with VesselTok samples |
| `/path/to/OUTPUT_ROOT` | `output_root` (cluster only) | Checkpoints and results of SLURM jobs. Local runs write to `outputs/` in this repository |

For example:

```yaml
data_root: /data/vaesselsparse
raw_data_root: /data/raw_datasets
```

You can also set them for a single run, e.g. `python train_vae.py data_root=/data/vaesselsparse`.

**Expected layout:**

```
DATA_ROOT/
├── isotropic/splits/                  # train_files.pkl, val_files.pkl, test_files.pkl (released)
├── isotropic_05/
│   ├── voreen_graphs/<masks>/         # <case>_graph.vtp (released); <masks> is e.g. topcow_cropped
│   ├── raw_vols/, cropped/            # reconstruction masks at 0.5 mm, before and after cropping
│   ├── cropped_cache/                 # occupancy and skeleton caches (built automatically)
│   └── aneur*/, topcow*/, topaneu*/   # INSTED, TopCoW and TopAneu masks
└── representation_learning_cache/     # classification caches (built automatically)

RAW_DATA_ROOT/
├── ATM2022/labelsTr/
├── AIIB2023/gt/
├── AeroPath/gt/
├── COSTA/labels/
├── HiPaS/annotation/artery/nifti/
├── PARSE2022/train/gt/
├── Pulmonary_AV/gt/
├── INSTED2024/vesselfm/               # vesselFM segmentations of INSTED
├── TopCoW2024/labelsTr_ct/
├── TopCoW2024_Data_Release/antpos_edges_labelsTr/
└── TopAneu/                           # vessel_masks/, type_masks/, location_jsons/
```

If a dataset is stored elsewhere, override its key under `data` in `dataset.yaml`, or link the folder into `RAW_DATA_ROOT`.

### 3. Preprocess the masks

Each script reads from `RAW_DATA_ROOT`, resamples the masks to 0.5 mm, then crops and pads them to a fixed size.

| Data | Used for | Size | Command |
|---|---|---|---|
| ATM, AIIB, AeroPath, COSTA, HiPaS, PARSE, Pulmonary_AV | reconstruction, generation | 640×640×832 | `python -m bootstrap.convert_seg_to_isotropic` |
| INSTED | classification | 640×640×832 | `python -m representation_learning.preprocessing.insted` |
| TopCoW | classification | 320×320×320 | `python -m representation_learning.preprocessing.topcow` |
| TopAneu | classification | 320×320×320 | `python -m representation_learning.preprocessing.topaneu` |

Please follow the citation and usage terms of each original dataset.

---

## Which Command Reproduces Which Table

| Paper | Content | Section |
|---|---|---|
| Table 1 | Reconstruction: ours, Dense VAE, MedVAE | [Part 1](#part-1-reconstruction) |
| Table 2 | Classification on INSTED, TopCoW, TopAneu | [Part 3](#part-3-representation-learning) |
| Table 3 | Generation quality | [Part 2](#part-2-generative-modeling), [Metrics](#evaluation--metrics) |
| Table 4 | Skeleton supervision | [Ablations](#skeleton-supervision-table-4) |
| Table 5 | Matched 128³ crops on COSTA | [Ablations](#matched-crop-training-on-costa-table-5) |
| Table 6 | Sparse attention | [Ablations](#sparse-attention-table-6) |

---

## Part 1: Reconstruction

### VAEsselSparse

```bash
# Build the skeleton cache (once)
python train_vae.py training.build_cache_only=true

# Train
CUDA_VISIBLE_DEVICES=0 python train_vae.py

# Reconstruct the test set and print the metrics
CUDA_VISIBLE_DEVICES=0 python inference_vae_ours.py
```

**Outputs** (default folder `outputs/skel_recall_lambda_1/`):

- `checkpoints/best.ckpt`, used by all later steps through `vae_checkpoint`
- `loss_terms.csv`, the loss of each epoch
- `vae_reconstructions/<case>_pred.nii.gz`

Training stops with an error if `training.output_dir` already holds a run. To evaluate another run, set `vae_checkpoint` and `vae_reconstruction_dir`. For a quick test, train on two volumes per split:

```bash
CUDA_VISIBLE_DEVICES=0 python train_vae.py training.debug_max_files=2 training.num_epochs=2 \
    training.val_every=1 training.output_dir=outputs/vae_smoke
```

### Baseline: Dense VAE

```bash
CUDA_VISIBLE_DEVICES=0 python -m dense_conv_baseline.trainer               # train
CUDA_VISIBLE_DEVICES=0 python -m dense_conv_baseline.inference_vae_dense   # reconstruct the test set
python -m metrics.compute_recons_metric                                    # score the reconstructions
```

- Decoding a full 640×640×832 volume needs **more than 48 GB** of GPU memory.
- For the version without skeleton supervision, add `dense_vae_training.skeleton_weight=0` and a new `dense_vae_training.output_dir`.

### Baseline: MedVAE

Uses the pretrained `medvae_4_1_3d` model and writes to `medvae_reconstruction_dir`:

```bash
CUDA_VISIBLE_DEVICES=0 python -m medVAE_baselines.benchmark_vae_recon
```

Score the folder as described in [Evaluation & Metrics](#reconstruction).

---

## Part 2: Generative Modeling

### VAEsselSparse

**Prerequisite:** a trained VAE from Part 1.

```bash
python -m generative_model.runner command=train-occupancy   # stage 1: where the latents are
python -m generative_model.runner command=train-features    # stage 2: the features at those positions
python -m generative_model.runner command=generate generative_model.generation.num_samples=160
```

Checkpoints (`occupancy.pt`, `features.pt`) and `samples/` are written to `outputs/generative_model/skel_recall/`. Resuming, augmentation and model details are in [generative_model/README.md](generative_model/README.md).

### Baseline: Dense VAE

**Prerequisite:** a trained dense VAE in `dense_vae_training.output_dir`. The script extracts the latents, trains the flow model and generates 160 samples:

```bash
CUDA_VISIBLE_DEVICES=0 python -m dense_conv_baseline.diffusion_dense
```

Everything is written to `dense_latent_flow_matching/` inside `dense_vae_training.output_dir`.

---

## Part 3: Representation Learning

### Tasks and methods

| Task | `rep_learning.task` | Classes |
|---|---|---|
| INSTED | `insted` | healthy / aneurysm / stenosis |
| TopCoW | `topcow` | posterior communicating arteries absent / present |
| TopAneu | `topaneu_saccular` | saccular / non-saccular aneurysm |

| Group in Table 2 | Method | `rep_learning.method` |
|---|---|---|
| Centerline graph | GIN, GCN, SAGE, GATv2 | `gin`, `gcn`, `sage`, `gatv2` |
| Volumetric | ResNet3D-10, ViT | `resnet3d`, `vit3d` |
| Dense latent | RF, CNN classifier | `dense_rf`, `dense_cnn` |
| Sparse latent (ours) | RF, Readout, Readout + FT | `sparse_vae_rf`, `sparse_vae_readout`, `sparse_vae_readout_trainable_proj` |

Every method is trained with 5 seeds on the same 3 folds.

### Step 1: Prepare the folds, graphs and features

```bash
python -m representation_learning.prepare rep_learning.task=insted   # or topcow, topaneu_saccular
```

For TopCoW, first copy the released folds to `outputs/representation_learning_multiseed/topcow/folds.json`.

The dense VAE features are extracted the first time they are needed. INSTED needs more than 48 GB of GPU memory for this. You can extract the features on a larger GPU and copy the file to `DATA_ROOT/representation_learning_cache/insted/features/dense_maisi/`, together with the `.basenames.txt` file written next to it:

```bash
python -m representation_learning.features.dense_maisi_extract rep_learning.task=insted \
    dense_maisi.checkpoint=/path/to/dense_vae/best.ckpt dense_maisi.out=/path/to/features_and_labels.pkl
```

### Step 2: Train and evaluate

One method on one task:

```bash
python -m representation_learning.run rep_learning.task=insted rep_learning.method=gatv2
```

All methods on all tasks, including preparation and the summary tables:

```bash
GPUS="0" bash representation_learning/run_all.sh
```

`GPUS="0 1 2"` spreads the jobs over several GPUs. `TASKS` and `METHODS` select a subset. Finished results are kept, so the script can be restarted.

### Step 3: Create the tables

```bash
python -m representation_learning.summarize
```

Tables are written as Markdown, LaTeX and CSV to `outputs/representation_learning_multiseed/summary/`.

---

## Ablations

### Skeleton supervision (Table 4)

```bash
# Sparse VAE without skeleton supervision
CUDA_VISIBLE_DEVICES=0 python train_vae.py training.skeleton_weight=0 training.output_dir=outputs/vae_bce_only

# Original Skeleton Recall loss
python -m ablations.train_original_skeleton_recall training.build_cache_only=true
CUDA_VISIBLE_DEVICES=0 python -m ablations.train_original_skeleton_recall \
    training.output_dir=outputs/vae_original_skeleton_recall training.batch_size=8
```

Evaluate either run with its own checkpoint and output folder:

```bash
CUDA_VISIBLE_DEVICES=0 python inference_vae_ours.py \
    vae_checkpoint=outputs/vae_bce_only/checkpoints/best.ckpt \
    vae_reconstruction_dir=outputs/vae_bce_only/vae_reconstructions
```

### Matched-crop training on COSTA (Table 5)

Compares dense and sparse VAEs trained on the same 128³ crops.

```bash
# Data
python -m ablations.spectral_nature.create_costa_dataset
python -m ablations.spectral_nature.costa_crop_dataset

# Dense VAE
python -m ablations.spectral_nature.train_dense_costa_crop
python -m ablations.spectral_nature.infer_dense_costa_crop

# VAEsselSparse
python -m ablations.spectral_nature.train_sparse_costa_crop
python -m ablations.spectral_nature.infer_sparse_costa_crop

# Latent Coord.: keeps the latent positions, replaces the features by a constant
python -m ablations.spectral_nature.ablate_encoder_features
```


### Sparse attention (Table 6)

```bash
# Train and evaluate the VAE without attention
python train_vae.py model.type=sparse_vae_no_transformer_384 training.output_dir=outputs/skel_recall_lambda_1_no_transformer
python inference_vae_ours.py model.type=sparse_vae_no_transformer_384 \
    vae_checkpoint=outputs/skel_recall_lambda_1_no_transformer/checkpoints/best.ckpt \
    vae_reconstruction_dir=outputs/skel_recall_lambda_1_no_transformer/vae_reconstructions

# Classification with both VAEs
CUDA_VISIBLE_DEVICES=0 python -m ablations.transformer_ablation
```

To rebuild only the table from saved results, add `transformer_ablation.summarize_only=true` to the last command.

---

## Evaluation & Metrics

Definitions and settings are in [metrics/README.md](metrics/README.md).

| Metric | Command |
|---|---|
| Dice, clDice, Betti errors, HD95 (reconstruction) | see below |
| MMD, COV, 1-NNA, FID, KID, precision, recall, density, coverage, branch statistics (generation) | `python -m metrics.compute_generative_metrics` |
| Betti numbers and tortuosity of the skeletons (generation) | `python -m metrics.centerline_topology` |

### Reconstruction

`inference_vae_ours.py` already prints these metrics. To score any folder of `<case>_pred.nii.gz` files, for example the MedVAE one:

```bash
python -c "
from environment_setup import load_config
from metrics.compute_recons_metric import evaluate_prediction_folder
cfg = load_config()
evaluate_prediction_folder(cfg.medvae_reconstruction_dir, cfg.data.processed_dir_isotropic_cropped)
"
```

This writes `metrics_per_case.csv` and `metrics_summary.json` into the folder.

### Generation

1. Generate the samples of both models ([Part 2](#part-2-generative-modeling)). If they are not in the default folders, change `GEN_DIRS` at the top of `metrics/compute_generative_metrics.py`.
2. FID, KID and the related scores use an anatomy classifier, expected at `outputs/anatomy_classifier/best.pt`. Train it with `python -m metrics.anatomy_classifier`.
3. Run `python -m metrics.compute_generative_metrics`. Results go to `outputs/generative_metrics/skel_recall_vs_dense/`.

`metrics.centerline_topology` also compares with VesselTok samples, read from `VESSELTOK_ROOT`. The folders are listed in `metrics/centerline_topology.yaml`.

---

## t-SNE Visualization

Plots the INSTED latents of VAEsselSparse and the Dense VAE, colored by class:

```bash
python -m visualizations.latent_space_insted
```

The dense VAE features must be extracted first ([Part 3](#step-1-prepare-the-folds-graphs-and-features)). The plots are saved to `outputs/latent_space_viz/plots/`.

---

## Checkpoints

The final sparse VAE and the two-stage generative model are on [Hugging Face](https://huggingface.co/chinmay55/vaesselsparse). Download them from the repository root, which puts every file in its default location:

```bash
pip install -U huggingface_hub
hf download chinmay55/vaesselsparse --include "outputs/*" --local-dir .
```

| Model | Location | Config key |
|---|---|---|
| VAEsselSparse (sparse VAE) | `outputs/skel_recall_lambda_1/checkpoints/best.ckpt` | `vae_checkpoint` |
| Generative model, stage 1 (latent positions) | `outputs/generative_model/skel_recall/occupancy.pt` | `generative_model.generation.occupancy_checkpoint` |
| Generative model, stage 2 (latent features) | `outputs/generative_model/skel_recall/features.pt` | `generative_model.generation.feature_checkpoint` |

The files contain the weights without the optimizer state, so they can be used for inference but not to resume training. The other models are trained with the commands in the sections above.

---

## License

See [LICENSE.txt](LICENSE.txt). The sparse VAE code in `direct3d_s2/` is adapted from Direct3D-S2, which is released under the MIT License.

---

## Acknowledgements

This codebase builds on:

- [Direct3D-S2](https://github.com/DreamTechAI/Direct3D-S2): sparse VAE architecture and sparse modules
- [TRELLIS](https://github.com/microsoft/TRELLIS): design of the two-stage generative model
- [MONAI](https://github.com/Project-MONAI/MONAI): dense VAE and latent U-Net
- [MedVAE](https://github.com/StanfordMIMI/MedVAE): reconstruction baseline
- [Skeleton Recall](https://github.com/MIC-DKFZ/Skeleton-Recall): skeleton supervision
