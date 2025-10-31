import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import torchaudio
import librosa
import numpy as np
import cv2
import soundfile as sf
from tqdm import tqdm
from pathlib import Path

# ========================= 1️⃣ 导入 Ditto 模块 =========================
from core.models.motion_extractor import MotionExtractor

#用torchaudio HuBERT large model和官方提供的motion_extractor模型提取音频和视频的特征作为训练的输入
#ffmpeg -i video3.mp4 -ar 16000 -ac 1 audio3.wav  MP4转wav需要加参数，直接转特征提取不出来
#python prepare_ditto_sample.py  --video_path /cvlabdata2/chy/data/ditto-talkinghead/train/data/video_copy.mp4  --wav_path /cvlabdata2/chy/data/ditto-talkinghead/train/data/audio_copy.wav  --output_dir /cvlabdata2/chy/data/ditto-talkinghead/train/output_data  --motion_model_path /cvlabdata2/chy/data/checkpoints/ditto_pytorch/models/motion_extractor.pth  --device cuda
# ========================= 2️⃣ 音频特征提取 =========================
class HuBERTFeatureExtractor_TorchAudio:
    """
    目标：最终拼接后的音频特征维度固定为 1103。
    做法：HuBERT 提供 Dh 维（Large 通常 1024），我们构造基础 prosody（3维：energy/pitch/voiced），
    然后右侧零填充到 (1103 - Dh) 维，最后与 HuBERT 拼接得到 [N, 1103]。
    """
    def __init__(self, device="cuda"):
        print("🔹 Loading torchaudio HuBERT large model...")  # 使用 LARGE 模型
        self.bundle = torchaudio.pipelines.HUBERT_LARGE
        self.model = self.bundle.get_model().to(device)
        self.device = device
        self.model.eval()

    def extract(self, wav_path):
        # 读取与重采样
        wav, sr = sf.read(wav_path)
        if sr != 16000:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            sr = 16000

        # 转为 float32 并上设备
        wav_tensor = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feats, _ = self.model.extract_features(wav_tensor)
            hubert_feats = feats[-1].squeeze(0).cpu().numpy().astype(np.float32)  # [N, Dh]
        N, hubert_dim = hubert_feats.shape
        print(f"Hubert features shape: {hubert_feats.shape}")  # 例如 [N, 1024]

        # ====== 基础 prosody（3维：energy / pitch / voiced）======
        # RMS energy（全局能量复制到 N 帧）
        energy_val = float(np.sqrt(np.mean(np.square(wav)))) if len(wav) > 0 else 0.0
        energy = np.full((N, 1), energy_val, dtype=np.float32)

        # librosa.piptrack -> 频率矩阵 [n_bins, t]；取均值得到 [t]
        pitch_mat, _ = librosa.piptrack(y=wav, sr=sr)
        pitch_vec = np.mean(pitch_mat, axis=0, keepdims=True).T.astype(np.float32)  # [t, 1]

        # 对齐到 N 帧（HuBERT 帧数）
        if pitch_vec.shape[0] < N:
            pitch_vec = np.pad(pitch_vec, ((0, N - pitch_vec.shape[0]), (0, 0)), mode='edge')
        pitch_vec = pitch_vec[:N]
        voiced = (pitch_vec > 0).astype(np.float32)

        base_prosody = np.concatenate([energy, pitch_vec, voiced], axis=-1)  # [N, 3]
        print(f"Prosody features shape before padding: {base_prosody.shape}")

        # ====== 目标总维度：1103 -> 需要的 prosody 维度 ======
        TARGET_FULL_DIM = 1103
        need_prosody_dim = TARGET_FULL_DIM - hubert_dim
        if need_prosody_dim <= 0:
            raise ValueError(
                f"目标总维度 {TARGET_FULL_DIM} 小于/等于 HuBERT 维度 {hubert_dim}，无法凑齐 1103 维。"
            )

        # 把 base_prosody（3 维）右侧零填充到 need_prosody_dim 维
        if base_prosody.shape[1] < need_prosody_dim:
            pad = np.zeros((N, need_prosody_dim - base_prosody.shape[1]), dtype=np.float32)
            prosody = np.concatenate([base_prosody, pad], axis=-1)
        else:
            prosody = base_prosody[:, :need_prosody_dim]

        # ====== 拼接：得到 [N, 1103] ======
        full_feat = np.concatenate([hubert_feats, prosody], axis=-1).astype(np.float32)  # [N, 1103]
        print(f"Full feature shape after concatenation: {full_feat.shape}")  # 应为 (*, 1103)

        return torch.tensor(full_feat, dtype=torch.float32)


# ========================= 3️⃣ 视频帧运动提取 =========================
def extract_motion_from_video(video_path, model_path, output_dir, device="cuda"):
    """
    目标：每帧的运动特征**拉平成一维**并强制为 265 维，最终保存形状为 (num_frames, 265)。
    """
    print(f"🎥 Extracting motion from: {video_path}")
    motion_extractor = MotionExtractor(model_path, device=device)
    cap = cv2.VideoCapture(video_path)

    idx = 0
    motions, kps = [], []
    TARGET_MOTION_DIM = 265

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 预处理图像
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(frame_rgb, (256, 256))
        img_tensor = (frame_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        # 前向推理
        outputs = motion_extractor(img_tensor)

        # 选定需要的特征并（可能）裁剪
        selected_pitch = outputs["pitch"][:, :21]  # 只保留前 21 个 pitch（如需其它策略可调整）
        selected_yaw   = outputs["yaw"][:, :21]
        selected_roll  = outputs["roll"][:, :21]
        selected_kp    = outputs["kp"]          # 保留原始 kp，单独存
        selected_exp   = outputs["exp"]
        selected_scale = outputs["scale"]
        selected_t     = outputs["t"]

        # 将每个部分**展平为一维**向量，然后拼接
        parts = []
        for arr in [selected_pitch, selected_yaw, selected_roll,
                    selected_t, selected_exp, selected_scale, selected_kp]:
            arr_np = np.asarray(arr, dtype=np.float32).reshape(-1)  # [Di,]
            parts.append(arr_np)

        motion_vec = np.concatenate(parts, axis=0)  # [D_total,]

        # 强制到 265 维（先裁后补）
        if motion_vec.shape[0] > TARGET_MOTION_DIM:
            motion_vec = motion_vec[:TARGET_MOTION_DIM]
        elif motion_vec.shape[0] < TARGET_MOTION_DIM:
            pad = np.zeros((TARGET_MOTION_DIM - motion_vec.shape[0],), dtype=np.float32)
            motion_vec = np.concatenate([motion_vec, pad], axis=0)

        motions.append(motion_vec)  # 一帧 -> [265,]
        kps.append(np.asarray(outputs["kp"], dtype=np.float32))  # 关键点原样存（可能帧间形状不同）

        idx += 1

    cap.release()

    # 聚合与保存
    motions = torch.tensor(np.stack(motions, axis=0), dtype=torch.float32)  # (num_frames, 265)
    torch.save(motions, output_dir / "motion_sample.pt")

    # kp 可能帧间形状不一致，尝试堆叠；失败则提示
    kp_msg = ""
    try:
        kps = torch.tensor(np.stack(kps, axis=0), dtype=torch.float32)
        torch.save(kps, output_dir / "kp_sample.pt")
        kp_msg = f", kp_sample.pt ({tuple(kps.shape)})"
    except Exception as e:
        kp_msg = "（kp 形状不一致，未打包保存）"

    print(f"✅ Saved motion_sample.pt ({tuple(motions.shape)}){kp_msg}")


# ========================= 4️⃣ 主流程 =========================
def main(video_path, wav_path, output_dir, motion_model_path, device="cuda"):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Step 1: 提取 HuBERT 音频特征 -> [N_audio_frames, 1103]
    audio_extractor = HuBERTFeatureExtractor_TorchAudio(device=device)
    feat = audio_extractor.extract(wav_path)
    if feat.shape[1] != 1103:
        raise RuntimeError(f"期望音频特征最后一维为 1103，实际为 {feat.shape[1]}")
    torch.save(feat, output_dir / "audio_sample.pt")
    print(f"✅ Saved audio_sample.pt ({tuple(feat.shape)})")

    # Step 2: 提取运动和关键点 -> motion 为 (num_frames, 265)
    extract_motion_from_video(video_path, motion_model_path, output_dir, device=device)

    print("\n🎉 数据准备完成！你现在拥有：")
    print(f"- {output_dir}/audio_sample.pt  （*, 1103）")
    print(f"- {output_dir}/motion_sample.pt （num_frames, 265）")
    print(f"- {output_dir}/kp_sample.pt     （可选，若形状一致则已保存）")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True, help="输入 MP4 视频路径")
    parser.add_argument("--wav_path", type=str, required=True, help="输入音频文件路径")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--motion_model_path", type=str, required=True,
                        help="Ditto MotionExtractor 模型路径 (.pth/.onnx)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    main(args.video_path, args.wav_path, args.output_dir, args.motion_model_path, args.device)
