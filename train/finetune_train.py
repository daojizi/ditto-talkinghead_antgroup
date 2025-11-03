import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import wandb
import sys
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader, RandomSampler
sys.path.append('/cvlabdata2/chy/data/ditto-talkinghead/core')
from core.models.modules.LMDM import LMDM as DittoLMDM
from core.models.modules.lmdm_modules.utils import extract

 # python train/finetune_train.py  最后一次优化的训练代码
 # mv fine_tuned_checkpoints/fine_tuned_lmdm_hubert.pth  /cvlabdata2/chy/data/checkpoints/ditto_pytorch/models/lmdm_v0.4_hubert.pth
# ======================= 基础配置 =======================
config = {
    "motion_path": "/cvlabdata2/chy/data/ditto-talkinghead/train/output_data/motion_sample.pt",
    "audio_path": "/cvlabdata2/chy/data/ditto-talkinghead/train/output_data/audio_sample.pt",
    "pretrained_lmdm_path": "/cvlabdata2/chy/data/checkpoints/ditto_pytorch/models/lmdm_v0.4_hubert.pth",
    "save_path": "./fine_tuned_checkpoints/fine_tuned_lmdm_hubert.pth",
    "seq_len": 80,
    "epochs": 200,
    "learning_rate": 1e-6,
    "weight_decay": 0.0001,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "project": "ditto-singleclip-finetune",
    # Training dynamics
    "batch_size": 4,
    "window_stride": 1,
    "steps_per_epoch": 100,
    "scheduler_pct_start": 0.2,
    "grad_clip_norm": 1.0,
    # Diffusion fine-tuning controls
    "timestep_warmup_epochs": 80,
    "ema_decay": 0.999,
    "ema_start_step": 50,
    # Auxiliary losses
    "lambda_recon": 0.1,
    "lambda_velocity": 0.05,
    # Logging
    "log_interval": 10,
}


# ======================= 工具函数 =======================
def set_seed(seed=42):
    import random
    import numpy as np
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ======================= 加载数据 =======================
def load_single_clip(motion_path, audio_path, seq_len, device):
    motion = torch.load(motion_path, map_location="cpu").float()   # [T_m, 265]
    audio = torch.load(audio_path, map_location="cpu").float()     # [T_a, 1103]

    # 对齐长度
    min_len = min(len(motion), len(audio))
    if min_len < seq_len:
        raise ValueError(f"Clip 太短：{min_len} 帧 < {seq_len} ")

    print(f"Loaded motion ({motion.shape}), audio ({audio.shape})")

    # 对音频进行插值，以对齐视频帧
    audio = align_audio_to_video(audio, motion.shape[0])  # [T_m, 1103]
    return motion.contiguous(), audio.contiguous()


class SingleClipWindowDataset(Dataset):
    """Dense sliding-window dataset for a single clip."""

    def __init__(self, motion: torch.Tensor, audio: torch.Tensor, seq_len: int, stride: int = 1):
        if motion.shape[0] != audio.shape[0]:
            raise ValueError(f"Motion ({motion.shape}) and audio ({audio.shape}) length mismatch")

        self.motion = motion
        self.audio = audio
        self.seq_len = seq_len
        self.indices = list(range(0, motion.shape[0] - seq_len + 1, stride))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        end = start + self.seq_len
        motion_window = self.motion[start:end]
        audio_window = self.audio[start:end]
        return motion_window, audio_window


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.register(model)

    def register(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    def update(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            assert name in self.shadow
            self.shadow[name].data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def store(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.detach().clone()

    def copy_to(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def restore(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name].data)
        self.backup = {}


# ======================= 音频与视频对齐 =======================
def align_audio_to_video(audio_feats: torch.Tensor, target_len: int) -> torch.Tensor:
    # 如果音频长度等于视频帧数，直接返回
    if audio_feats.shape[0] == target_len:
        return audio_feats

    # 对音频进行插值，以匹配目标长度
    x = audio_feats.unsqueeze(0).transpose(1, 2)  # [1, D, Ta]
    x = F.interpolate(x, size=target_len, mode='linear', align_corners=False)
    return x.transpose(1, 2).squeeze(0)  # [T, D]


# ======================= 训练逻辑 =======================
def finetune_single_clip(config):
    device = torch.device(config["device"]) if not isinstance(config["device"], torch.device) else config["device"]
    seq_len = config["seq_len"]
    lr = config["learning_rate"]

    # 1️⃣ 加载预训练 LMDM
    model = DittoLMDM(motion_feat_dim=265, audio_feat_dim=1103, seq_frames=seq_len).to(device)
    model.device = device
    ckpt = torch.load(config["pretrained_lmdm_path"], map_location=device)
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt
    model.model.load_state_dict(state_dict, strict=False)
    print("✅ Loaded pretrained LMDM weights.")

    # 2️⃣ 加载你的数据
    motion, audio = load_single_clip(config["motion_path"], config["audio_path"], seq_len, device)
    dataset = SingleClipWindowDataset(
        motion, audio, seq_len, stride=config["window_stride"]
    )
    if len(dataset) == 0:
        raise ValueError("Clip太短，无法创建任何训练窗口，请检查seq_len或数据长度。")

    # 3️⃣ 优化器
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config["weight_decay"])

    steps_per_epoch = config["steps_per_epoch"]
    total_steps = config["epochs"] * steps_per_epoch
    scheduler = OneCycleLR(
        optim,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=config["scheduler_pct_start"],
        anneal_strategy="linear",
    )

    amp_enabled = device.type.startswith("cuda")
    scaler = GradScaler(enabled=amp_enabled)

    ema = EMA(model.model, decay=config["ema_decay"])

    # 6️⃣ 启动 wandb
    wandb.init(project=config["project"], mode="offline", config=config)
    wandb.watch(model, log="all", log_freq=50)

    # 7️⃣ 开始微调
    best_loss = float("inf")
    global_step = 0

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_losses = []
        sampler = RandomSampler(
            dataset,
            replacement=True,
            num_samples=config["steps_per_epoch"] * config["batch_size"],
        )
        dataloader = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            sampler=sampler,
            drop_last=True,
        )

        pbar = tqdm(dataloader, total=steps_per_epoch, desc=f"Epoch {epoch}")
        for motion_window, audio_window in pbar:
            global_step += 1
            x_start = motion_window.to(device)
            cond = audio_window.to(device)

            t = sample_timesteps(epoch, model, x_start.shape[0], config["timestep_warmup_epochs"])
            noise = torch.randn_like(x_start)

            sqrt_ac = extract(model.alphas_cumprod.sqrt(), t, x_start.shape)
            sqrt_om_ac = extract((1 - model.alphas_cumprod).sqrt(), t, x_start.shape)
            x_t = sqrt_ac * x_start + sqrt_om_ac * noise

            dummy_cond_frame = torch.zeros(x_start.size(0), x_start.size(-1), device=device, dtype=x_start.dtype)

            with autocast(enabled=amp_enabled):
                pred_noise, pred_motion = model.model_predictions(
                    x_t, dummy_cond_frame, cond, t
                )
                noise_loss = F.mse_loss(pred_noise, noise)
                recon_loss = F.l1_loss(pred_motion, x_start)
                if config["lambda_velocity"] > 0:
                    vel_pred = pred_motion[:, 1:] - pred_motion[:, :-1]
                    vel_target = x_start[:, 1:] - x_start[:, :-1]
                    vel_loss = F.l1_loss(vel_pred, vel_target)
                else:
                    vel_loss = torch.zeros(1, device=device, dtype=x_start.dtype)

                loss = (
                    noise_loss
                    + config["lambda_recon"] * recon_loss
                    + config["lambda_velocity"] * vel_loss
                )

            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip_norm"])
            scaler.step(optim)
            scaler.update()
            scheduler.step()

            if global_step >= config["ema_start_step"]:
                ema.update(model.model)

            step_metrics = {
                "loss/total": loss.item(),
                "loss/noise": noise_loss.item(),
                "loss/recon": recon_loss.item(),
                "loss/velocity": vel_loss.item() if config["lambda_velocity"] > 0 else 0.0,
                "train/timestep": t.float().mean().item(),
                "lr": scheduler.get_last_lr()[0],
            }
            epoch_losses.append(loss.item())

            if global_step % config["log_interval"] == 0:
                wandb.log(step_metrics, step=global_step)

            pbar.set_postfix({"loss": loss.item(), "lr": scheduler.get_last_lr()[0]})

        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
        print(f"Epoch {epoch} - Avg Loss: {avg_loss:.6f}")
        wandb.log({"epoch": epoch, "avg_loss": avg_loss}, step=global_step)

        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs(os.path.dirname(config["save_path"]), exist_ok=True)
            use_ema = global_step >= config["ema_start_step"]
            if use_ema:
                ema.store(model.model)
                ema.copy_to(model.model)
            torch.save(
                {
                    "model_state_dict": model.model.state_dict(),
                    "epoch": epoch,
                    "loss": avg_loss,
                },
                config["save_path"],
            )
            if use_ema:
                ema.restore(model.model)
            print(f"💾 Best model saved to {config['save_path']} (loss={best_loss:.6f})")

    wandb.finish()
    print("🎯 Finetuning finished!")


# ======================= 时间步采样策略 =======================
def sample_timesteps(epoch, model, batch_size, warmup_epochs):
    """Progressively widen the diffusion timestep range as training progresses."""

    device = next(model.parameters()).device
    warmup_epochs = max(1, warmup_epochs)
    progress = min(1.0, epoch / warmup_epochs)
    upper_bound = int(model.n_timestep * (0.5 + 0.5 * progress))
    upper_bound = max(1, upper_bound)

    base = torch.randint(0, upper_bound, (batch_size,), device=device, dtype=torch.long)
    if progress > 0:
        extra = torch.randint(0, upper_bound, (batch_size,), device=device, dtype=torch.long)
        mask = torch.bernoulli(torch.full((batch_size,), progress, device=device)).bool()
        base = torch.where(mask, torch.max(base, extra), base)

    return base


# ======================= 主程序 =======================
if __name__ == "__main__":
    set_seed(42)
    finetune_single_clip(config)
