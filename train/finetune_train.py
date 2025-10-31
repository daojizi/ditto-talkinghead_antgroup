import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import wandb
import sys
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import OneCycleLR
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
    "project": "ditto-singleclip-finetune"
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
    motion = torch.load(motion_path).float()   # [T_m, 265]
    audio = torch.load(audio_path).float()     # [T_a, 1103]

    # 对齐长度
    min_len = min(len(motion), len(audio))
    if min_len < seq_len:
        raise ValueError(f"Clip 太短：{min_len} 帧 < {seq_len} ")

    print(f"Loaded motion ({motion.shape}), audio ({audio.shape})")

    # 对音频进行插值，以对齐视频帧
    audio = align_audio_to_video(audio, motion.shape[0]).to(device)  # [T_m, 1103]
    motion = motion.to(device)  # [T_m, 265]

    return motion, audio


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
    device = config["device"]
    seq_len = config["seq_len"]
    lr = config["learning_rate"]

    # 1️⃣ 加载预训练 LMDM
    model = DittoLMDM(motion_feat_dim=265, audio_feat_dim=1103, seq_frames=seq_len).to(device)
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

    # 3️⃣ 优化器
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config["weight_decay"])

    # 4️⃣ 学习率调度器（OneCycleLR）
    scheduler = OneCycleLR(optim, max_lr=lr, total_steps=config["epochs"] * 50, anneal_strategy='linear')

    # 5️⃣ 混合精度训练
    scaler = GradScaler()

    # 6️⃣ 启动 wandb
    wandb.init(project=config["project"], mode="offline", config=config)
    wandb.watch(model, log="all", log_freq=50)

    # 7️⃣ 开始微调
    best_loss = float("inf")

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_losses = []
        pbar = tqdm(range(50), desc=f"Epoch {epoch}")  # 每 epoch 随机取 50 个窗
        for _ in pbar:
            # 随机取一个 80 帧窗口
            start_idx = np.random.randint(0, len(motion) - seq_len + 1)
            x_start = motion[start_idx:start_idx + seq_len]
            cond = audio[start_idx:start_idx + seq_len]

            # 动态时间步（Timestep）调整
            t = adjust_timestep(epoch, model)  # 根据epoch调整时间步
            noise = torch.randn_like(x_start)

            # 计算加噪和去噪系数
            sqrt_ac = extract(model.alphas_cumprod.sqrt(), t, x_start.shape)
            sqrt_om_ac = extract((1 - model.alphas_cumprod).sqrt(), t, x_start.shape)
            x_t = sqrt_ac * x_start + sqrt_om_ac * noise

            dummy_cond_frame = torch.zeros_like(x_start[0:1, :])

            # 反向去噪预测
            with autocast():  # 开启自动混合精度训练
                pred_noise, _ = model.model_predictions(
                    x_t.unsqueeze(0), dummy_cond_frame, cond.unsqueeze(0), t
                )
                loss = F.mse_loss(pred_noise.squeeze(0), noise)

            # 反向传播
            optim.zero_grad()
            scaler.scale(loss).backward()  # 使用梯度缩放
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 动态梯度裁剪
            scaler.step(optim)  # 优化器步骤
            scaler.update()

            epoch_losses.append(loss.item())
            pbar.set_postfix(loss=loss.item())

        avg_loss = np.mean(epoch_losses)
        print(f"Epoch {epoch} - Avg Loss: {avg_loss:.6f}")
        wandb.log({"epoch": epoch, "avg_loss": avg_loss})

        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs(os.path.dirname(config["save_path"]), exist_ok=True)
            torch.save({
                "model_state_dict": model.model.state_dict(),
                "epoch": epoch,
                "loss": avg_loss,
            }, config["save_path"])
            print(f"💾 Best model saved to {config['save_path']} (loss={best_loss:.6f})")

        # 更新学习率
        scheduler.step()

    wandb.finish()
    print("🎯 Finetuning finished!")


# ======================= 动态时间步调整 =======================
def adjust_timestep(epoch, model):
    """
    动态调整时间步（timestep），帮助模型逐步学习更复杂的音频与视频同步关系。
    """
    if epoch < 100:
        # 在初期阶段，选择较小的时间步
        t = torch.randint(0, model.n_timestep // 2, (1,), device=model.device).long()
    else:
        # 在后期阶段，增加时间步范围
        t = torch.randint(0, model.n_timestep, (1,), device=model.device).long()
    return t


# ======================= 主程序 =======================
if __name__ == "__main__":
    set_seed(42)
    finetune_single_clip(config)
