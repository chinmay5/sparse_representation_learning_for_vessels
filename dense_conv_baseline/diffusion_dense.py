from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
import glob

from environment_setup import load_config
from generative_model.model import add_resblock_dropout
from .dataset import DenseVoxelDataset
from .extract_dense_dataset_features import compute_features, latent_filenames
from .inference_vae_dense import DenseVAEWrapper

from monai.apps.generation.maisi.networks.diffusion_model_unet_maisi import DiffusionModelUNetMaisi
from omegaconf import OmegaConf


def _save_nifti_xyz(volume_xyz: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    volume_zyx = volume_xyz.transpose(2, 1, 0)
    affine = np.eye(4, dtype=np.float32)
    nib.save(nib.Nifti1Image(volume_zyx.astype(np.uint8), affine), str(output_path))

##############################################################################
# Dataset Code

def plan_latent_files(
    train_filenames: Sequence[str], copies: int, latent_dir: str
) -> Tuple[List[str], List[int], List[str]]:
    """
    Compare latent_dir with the latent files the train split needs.

    Returns:
      - expected_files: {basename}.pt and {basename}_aug{k}.pt (k = 1..copies) of every train scan
      - missing_scan_indices: train-scan indices with at least one of their files missing
      - stale_files: *.pt files in latent_dir that are not expected (other split, old copies setting, ...)
    """
    files_per_scan = [
        [os.path.join(latent_dir, name) for name in latent_filenames(filename, copies)]
        for filename in train_filenames
    ]
    expected_files = [path for scan_files in files_per_scan for path in scan_files]
    missing_scan_indices = [
        idx for idx, scan_files in enumerate(files_per_scan)
        if not all(os.path.exists(path) for path in scan_files)
    ]
    expected_set = set(expected_files)
    stale_files = sorted(
        path for path in glob.glob(os.path.join(latent_dir, "*.pt")) if path not in expected_set
    )
    return expected_files, missing_scan_indices, stale_files


def prepare_dense_latents(cfg, latent_dir: str, vae_checkpoint: str) -> Tuple[List[str], int]:
    """
    Make sure latent_dir holds the latents of every train scan and of its augmented copies.

    Scans with any missing file are (re)extracted with compute_features (all copies + 1
    files; the output is deterministic). Like the sparse LatentDataset, the latents must
    match the current settings: latent_dir/latent_settings.json records the
    anatomy_augmentation config and VAE checkpoint they were made with; if it is missing
    or differs, every train scan is re-extracted. Returns the expected file list and the
    number of train scans.
    """
    copies = int(cfg.anatomy_augmentation.copies)
    train_dataset = DenseVoxelDataset(
        cfg=cfg,
        split="train",
        augment=False,
        crop_size=None,
        min_fg_fraction=0.0,
    )
    expected_files, missing_scan_indices, stale_files = plan_latent_files(
        train_dataset.files, copies, latent_dir
    )
    num_scans = len(train_dataset)

    settings = {
        **OmegaConf.to_container(cfg.anatomy_augmentation, resolve=True),
        "vae_checkpoint": str(vae_checkpoint),
    }
    record_path = os.path.join(latent_dir, "latent_settings.json")
    recorded = None
    if os.path.exists(record_path):
        with open(record_path) as f:
            recorded = json.load(f)
    if recorded != settings:
        if recorded is None:
            reason = "no latent_settings.json record"
        else:
            reason = "changed settings " + str(sorted(
                key for key in settings.keys() | recorded.keys() if settings.get(key) != recorded.get(key)
            ))
        print(f"Dense latents in {latent_dir} do not match the current settings ({reason}); re-extracting all.")
        # Drop the record first: an interrupted extraction must not leave half-old files trusted.
        if recorded is not None:
            os.remove(record_path)
        missing_scan_indices = list(range(num_scans))
    print(
        f"Dense latents in {latent_dir}: {num_scans - len(missing_scan_indices)}/{num_scans} train scans "
        f"complete with {copies} augmented copies; (re)extracting {len(missing_scan_indices)} scans."
    )
    if stale_files:
        print(
            f"WARNING: ignoring {len(stale_files)} latent files that are not expected for the train split, "
            f"e.g. {[os.path.basename(path) for path in stale_files[:5]]}"
        )
    if missing_scan_indices:
        # compute_features builds its own VAE; it is released before the training VAE is loaded.
        compute_features(
            cfg=cfg,
            checkpoint_path=vae_checkpoint,
            dataset=Subset(train_dataset, missing_scan_indices),
            outdir=latent_dir,
        )

    still_missing = [path for path in expected_files if not os.path.exists(path)]
    if still_missing:
        raise RuntimeError(
            f"{len(still_missing)} expected latent files are missing after extraction, "
            f"e.g. {still_missing[:5]}"
        )
    if recorded != settings:
        tmp_path = record_path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(settings, f, indent=2)
        os.replace(tmp_path, record_path)
    return expected_files, num_scans


class DenseLatentDataset(Dataset):
    """
    Load precomputed dense VAE posterior parameters from an explicit list of files.

    Each sample returns:
      - latent: torch.Tensor of shape (C, X, Y, Z)
      - name: base filename stem
      - path: source latent file path
    """

    def __init__(self, files: Sequence[str]):
        super().__init__()
        if not files:
            raise RuntimeError("No latent files given.")
        self.files = list(files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        abs_path = self.files[idx]
        posterior = torch.load(abs_path, map_location="cpu")
        mean = posterior["mean"].detach().to(torch.float32).squeeze(0)
        var = posterior["var"].detach().to(torch.float32).squeeze(0)
        if mean.shape != var.shape:
            raise ValueError(f"Mean/variance shape mismatch in {abs_path}: {mean.shape} vs {var.shape}")
        latent = mean + torch.sqrt(var) * torch.randn_like(mean)
        #print(latent.shape)

        return {
            "latent": latent,
            "name": os.path.basename(abs_path).replace(".pt", ""),
            "path": abs_path,
        }


def dense_latent_collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
    latents = torch.stack([b["latent"] for b in batch], dim=0)
    names = [str(b["name"]) for b in batch]
    paths = [str(b["path"]) for b in batch]
    return {
        "latents": latents,
        "names": names,
        "paths": paths,
    }

################################################################################

@dataclass
class DenseLatentFlowMatchingConfig:
    latent_channels: int
    latent_spatial_shape: Tuple[int, int, int]
    batch_size: int = 2
    num_epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ode_eps: float = 1e-3
    sample_num_examples: int = 4
    sample_num_steps: int = 64
    save_every_n_epochs: int = 10
    # EDM-style dropout inside the U-Net residual blocks, before their second convolution.
    dropout: float = 0.1
    # Unet configs
    base_channels: int = 32
    num_res_blocks: int = 2
    num_down: int = 3
    time_embed_dim: int = 32
    norm_num_groups: int = 32


class FlowMatchingScheduler:
    def __init__(self, eps: float = 1e-3) -> None:
        self.eps = float(eps)

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        t = torch.rand(batch_size, device=device)
        return torch.clamp(t, 0.0, 1.0 - self.eps)

class DenseFlowMatchingTrainer:
    """
    Train a latent flow matching model using MONAI MAISI U-Net denoiser.
    """

    def __init__(
        self,
        vae_wrapper,
        fm_config: DenseLatentFlowMatchingConfig,
        unet_kwargs: Dict[str, Any],
        output_dir: str = "outputs/dense_latent_diffusion/flow_matching",
        device: str = "cuda",
    ) -> None:
        self.fm_config = fm_config
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.model = DiffusionModelUNetMaisi(**unet_kwargs).to(self.device)
        add_resblock_dropout(self.model, float(self.fm_config.dropout))
        num_trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Number of trainable parameters: {num_trainable_params:,}")

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.fm_config.lr),
            weight_decay=0,
        )
        self.scheduler = FlowMatchingScheduler(eps=self.fm_config.ode_eps)
        self.global_step = 0
        self.current_epoch = 0
        self.vae_wrapper = vae_wrapper
        self.periodic_sampler = PeriodicDenseSampler(
            dense_vae_wrapper=vae_wrapper,
            output_dir=str(self.output_dir / "periodic_samples"),
            device=str(self.device),
        )

    def _validate_latent_shape(self, latents: torch.Tensor) -> None:
        expected = (self.fm_config.latent_channels, *self.fm_config.latent_spatial_shape)
        if tuple(latents.shape[1:]) != expected:
            raise ValueError(
                f"Latent shape mismatch. Expected (C,X,Y,Z)={expected}, got {tuple(latents.shape[1:])}."
            )

    def _compute_flow_matching_loss(self, latents: torch.Tensor) -> torch.Tensor:
        bsz = latents.shape[0]
        t = self.scheduler.sample_timesteps(batch_size=bsz, device=latents.device)
        x0 = torch.randn_like(latents)
        t_view = t.view(bsz, 1, 1, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * latents
        v_gt = latents - x0
        v_pred = self.model(x_t, t)
        return F.mse_loss(v_pred, v_gt)

    @torch.no_grad()
    def sample_latents(self, num_samples: int, num_steps: int) -> torch.Tensor:
        self.model.eval()
        shape = (
            int(num_samples),
            int(self.fm_config.latent_channels),
            *tuple(int(v) for v in self.fm_config.latent_spatial_shape),
        )
        x = torch.randn(shape, device=self.device)
        dt = (1.0 - float(self.fm_config.ode_eps)) / num_steps
        t_val = 0.0

        for _ in range(num_steps):
            t = torch.full((shape[0],), t_val, device=self.device)
            v = self.model(x, t)
            x = x + dt * v
            t_val += dt
        return x.detach().cpu()

    def save_checkpoint(self, name: str = "latest.pt") -> Path:
        ckpt_path = self.ckpt_dir / name
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "global_step": int(self.global_step),
                "current_epoch": int(self.current_epoch),
                "fm_config": self.fm_config.__dict__,
            },
            ckpt_path,
        )
        return ckpt_path

    def load_checkpoint(self, checkpoint_path: str) -> None:
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.global_step = int(ckpt.get("global_step", 0))
        self.current_epoch = int(ckpt.get("current_epoch", 0))
        print(f"Loaded flow-matching checkpoint: {checkpoint_path}")

    def sanity_check(self, 
            dataset: DenseLatentDataset,
    ) -> None:
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            num_workers=4,
            pin_memory=self.device.type == "cuda",
            collate_fn=dense_latent_collate_fn,
        )
        for sample in dataloader:
            latents = sample["latents"].to(device=self.device, dtype=self.vae_wrapper.vae_dtype)
            print("Loading latent file for sanity check:", sample["paths"])
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                reconst = self.vae_wrapper.vae.decode(latents)
            probs = torch.sigmoid(reconst)
            batch_size = latents.shape[0]
            for i in range(batch_size):
                pred_single = probs[i : i + 1]
                pred_single = (pred_single > 0.5).to(torch.uint8).squeeze(0).squeeze(0).cpu().numpy()
                name = sample["names"][i]
                # We save the file as a NIFT sample for visualization.
                _save_nifti_xyz(pred_single, self.output_dir / f"sanity_checks/sanity_check_{name}_pred.nii.gz")
                # We just save a single sample for sanity check.
                return
    
    def fit(
        self,
        dataset: DenseLatentDataset,
        num_workers: int = 4,
        resume_checkpoint: Optional[str] = None,
    ) -> None:
        if resume_checkpoint is not None:
            self.load_checkpoint(resume_checkpoint)

        dataloader = DataLoader(
            dataset,
            batch_size=int(self.fm_config.batch_size),
            shuffle=True,
            num_workers=int(num_workers),
            pin_memory=self.device.type == "cuda",
            collate_fn=dense_latent_collate_fn,
        )

        self.model.train()
        epoch_iterator = tqdm(
            range(self.current_epoch, int(self.fm_config.num_epochs)),
            desc="Training epochs",
            unit="epoch",
        )
        for epoch in epoch_iterator:
            epoch_loss = 0.0

            for batch in dataloader:
                latents = batch["latents"].to(device=self.device, dtype=torch.float32)
                self._validate_latent_shape(latents)

                loss = self._compute_flow_matching_loss(latents)

                self.optimizer.zero_grad()
                loss.backward()
                if self.fm_config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.fm_config.grad_clip))
                self.optimizer.step()
                self.global_step += 1
                epoch_loss += float(loss.item())

            avg_loss = epoch_loss / max(len(dataloader), 1)
            epoch_iterator.set_postfix({"loss": f"{avg_loss:.6f}"})

            # current_epoch counts finished epochs, so a resume starts at the next epoch.
            self.current_epoch = epoch + 1
            # Save every epoch, before any decoding, so a crash never loses finished training.
            self.save_checkpoint(name="latest.pt")

            if (epoch + 1) % int(self.fm_config.save_every_n_epochs) == 0:
                self.save_checkpoint(name=f"epoch_{epoch + 1:04d}.pt")
                gen_latents = self.sample_latents(
                    num_samples=int(self.fm_config.sample_num_examples),
                    num_steps=int(self.fm_config.sample_num_steps),
                )
                gen_names = [f"gen_{i}" for i in range(gen_latents.shape[0])]
                self.periodic_sampler.decode_and_save(gen_latents, gen_names, epoch=epoch + 1)
                self.model.train()


class PeriodicDenseSampler:
    """
    Periodically decode latent samples and save NIfTI files for qualitative monitoring.
    """

    def __init__(
        self,
        dense_vae_wrapper,
        output_dir: str = "outputs/dense_latent_diffusion/periodic_samples",
        device: str = "cuda",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = 0.5
        self.vae_wrapper = dense_vae_wrapper
        self.device = device

    @torch.inference_mode()
    def decode_and_save(
        self,
        latents: torch.Tensor,
        names: Sequence[str],
        epoch: int,
    ) -> None:
        if latents.ndim != 5:
            raise ValueError(f"Expected latents shape (B, C, X, Y, Z), got {latents.shape}")
        if len(names) != latents.shape[0]:
            raise ValueError("Length of names must match batch size of latents.")

        epoch_dir = self.output_dir / f"epoch_{int(epoch):04d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names):
            torch.cuda.empty_cache()

            latent_i = latents[i : i + 1].to(device=self.device, dtype=self.vae_wrapper.vae_dtype)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                reconst_i = self.vae_wrapper.vae.decode(latent_i)

            probs_i = torch.sigmoid(reconst_i)
            pred_i = (probs_i >= self.threshold).to(torch.uint8)
            pred_xyz = pred_i.squeeze(0).squeeze(0).cpu().numpy()
            _save_nifti_xyz(pred_xyz, epoch_dir / f"{name}_sample.nii.gz")

            del latent_i, reconst_i, probs_i, pred_i
            torch.cuda.empty_cache()
            print(f"[sampler] saved sample {name} at epoch {epoch} to {epoch_dir / f'{name}_sample.nii.gz'}")

    def maybe_sample_from_dataset(
        self,
        epoch: int,
        dataset: DenseLatentDataset,
        num_samples: int = 4,
    ) -> bool:
        count = min(int(num_samples), len(dataset))
        if count <= 0:
            return False

        indices = np.random.choice(len(dataset), size=count, replace=False).tolist()
        latents = []
        names = []
        for idx in indices:
            sample = dataset[idx]
            latents.append(sample["latent"])
            names.append(str(sample["name"]))

        latent_batch = torch.stack(latents, dim=0)
        self.decode_and_save(latent_batch, names, epoch=epoch)
        return True


def _build_maisi_unet_kwargs(config: DenseLatentFlowMatchingConfig) -> Dict:
    num_levels = int(config.num_down) + 1
    num_channels = tuple(int(config.base_channels * (2 ** i)) for i in range(num_levels))
    attention_levels = tuple(i == (num_levels - 1) for i in range(num_levels))
    num_head_channels = tuple(64 if attn else 0 for attn in attention_levels)
    return {
        "spatial_dims": 3,
        "in_channels": int(config.latent_channels),
        "out_channels": int(config.latent_channels),
        "num_res_blocks": int(config.num_res_blocks),
        "num_channels": num_channels,
        "attention_levels": attention_levels,
        "norm_num_groups": config.norm_num_groups,
        "num_head_channels": num_head_channels,
        "with_conditioning": False,
    }



@torch.inference_mode()
def inference_sampling(num_samples,
                num_steps,
                model,
                device,
                ode_steps,
                latent_channels,
                latent_spatial_shape):
    model.eval()
    shape = (
        int(num_samples),
        int(latent_channels),
        *tuple(int(v) for v in latent_spatial_shape),
    )
    x = torch.randn(shape, device=device)
    dt = (1.0 - float(ode_steps)) / num_steps
    t_val = 0.0

    for _ in range(max(int(num_steps), 1)):
        t = torch.full((shape[0],), t_val, device=device)
        v = model(x, t)
        x = x + dt * v
        t_val += dt
    return x.detach().cpu()


@torch.inference_mode()
def generate_samples(diff_checkpoint,
                    vae_checkpoint,
                    unet_kwargs,
                    output_dir,
                    fm_config):
    checkpoint_path = vae_checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)
    # Prepare the VAE wrapper for decoding latents to dense occupancy.
    vae_wrapper = DenseVAEWrapper(checkpoint_path=checkpoint_path, device=device)
    # Prepare the diffusion model
    diff_model = DiffusionModelUNetMaisi(**unet_kwargs).to(device)
    diff_checkpoint = torch.load(diff_checkpoint, map_location=device)
    diff_model.load_state_dict(diff_checkpoint["model_state_dict"], strict=True)
    fixed_batch_size = 32
    total_samples = 160
    num_loops = total_samples // fixed_batch_size
    latent_list = []
    for _ in tqdm(range(num_loops)):
        # latents = diff_model.sample_latents(num_samples=fixed_batch_size, num_steps=64)
        latents = inference_sampling(
            num_samples=fixed_batch_size,
            num_steps=fm_config.sample_num_steps,
            model=diff_model,
            device=device,
            ode_steps=fm_config.ode_eps,
            latent_channels=fm_config.latent_channels,
            latent_spatial_shape=fm_config.latent_spatial_shape,
        )
        # We will add the latents to a list and save it
        latent_list.append(latents.cpu())
    # Now, we concatenate these to make a big tensor of shape (total_samples, C, X, Y, Z) and save it.
    all_latents = torch.cat(latent_list, dim=0)
    torch.save(all_latents, os.path.join(output_dir, "all_latents.pt"))
    torch.cuda.empty_cache()
    # Now we read the latents one by one and simply decode
    print("Now starting the decoding and saving process. This may take a while...")
    for idx in tqdm(range(all_latents.shape[0])):
        # Here we would run the reverse diffusion process using diff_model to get the final latent samples.
        # For simplicity, let's assume we directly decode the random latents through the VAE decoder.
        latent_i = all_latents[idx : idx + 1].to(device=device, dtype=vae_wrapper.vae_dtype)
        torch.cuda.empty_cache()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            reconst_i = vae_wrapper.vae.decode(latent_i)
        probs_i = torch.sigmoid(reconst_i)
        pred_i = (probs_i >= 0.5).to(torch.uint8)
        pred_xyz = pred_i.squeeze(0).squeeze(0).cpu().numpy()
        safe_name = f"sample_{idx}.nii.gz"
        pred_zyx = pred_xyz.transpose(2, 1, 0)
        affine = np.eye(4, dtype=np.float32)
        nib.save(nib.Nifti1Image(pred_zyx.astype(np.uint8), affine), os.path.join(output_dir, safe_name))
        del latent_i, reconst_i, probs_i, pred_i
        torch.cuda.empty_cache()
                
if __name__ == "__main__":
    cfg = load_config()
    base_output_dir = cfg.dense_vae_training.output_dir
    flow_output_dir = os.path.join(base_output_dir, "dense_latent_flow_matching")
    latent_dir = os.path.join(base_output_dir, "encoder_feats")
    vae_checkpoint = os.path.join(base_output_dir, "checkpoints", "best.ckpt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Train on exactly the train scans and their augmented copies; extract whatever is missing.
    expected_files, num_train_scans = prepare_dense_latents(cfg, latent_dir, vae_checkpoint)
    dataset = DenseLatentDataset(files=expected_files)
    expected_size = num_train_scans * (int(cfg.anatomy_augmentation.copies) + 1)
    if len(dataset) != expected_size:
        raise RuntimeError(f"Dense latent dataset has {len(dataset)} items, expected {expected_size}.")
    #mean_list, std_list = [], []
    #for idx in range(len(dataset)):
    #    sample = dataset[idx]["latent"]
    #    sample_mean = sample.mean()
    #    sample_std = sample.std()
    #    mean_list.append(sample_mean)
    #    std_list.append(sample_std)
    #    print(sample_std)
    #import numpy as np
    #print(np.mean(mean_list))
    #print(np.mean(std_list))
    
    latent_0 = dataset[0]["latent"]
    if not isinstance(latent_0, torch.Tensor):
        raise TypeError("Expected latent tensor in dataset.")

    UNET_DIM = 32 
    # Some logging information from our dataset that is needed for the generative sampling.
    print(latent_0.shape)
    fm_config = DenseLatentFlowMatchingConfig(
        latent_channels=int(latent_0.shape[0]),
        latent_spatial_shape=tuple(int(v) for v in latent_0.shape[1:]),
        batch_size=8,
        num_epochs=500,
        lr=1e-4,
        weight_decay=0.0,
        sample_num_examples=2,
        save_every_n_epochs=200,
        sample_num_steps=64,
        dropout=0.1,
        # UNET-specific kwargs
        base_channels=UNET_DIM,
        num_res_blocks=2,
        num_down=3,
        time_embed_dim=UNET_DIM,
        norm_num_groups=UNET_DIM,  # Has to be adjusted
    )

    vae_wrapper = DenseVAEWrapper(checkpoint_path=vae_checkpoint, device=device)

    trainer = DenseFlowMatchingTrainer(
        vae_wrapper=vae_wrapper,
        fm_config=fm_config,
        unet_kwargs=_build_maisi_unet_kwargs(fm_config),
        output_dir=flow_output_dir,
        device=device,
    )

    # First we do a sanity check
    trainer.sanity_check(dataset=dataset)
    
    trainer.fit(
        dataset=dataset,
        num_workers=4,
        resume_checkpoint=None,
    )

    generate_samples(
        diff_checkpoint=os.path.join(flow_output_dir, "checkpoints", "latest.pt"),
        vae_checkpoint=vae_checkpoint,
        unet_kwargs=_build_maisi_unet_kwargs(fm_config),
        output_dir=os.path.join(flow_output_dir, "inference_samples"),
        fm_config=fm_config,
    )
