"""Closed-loop dual-expert policy for RoboTwin sim (LHL-ActionImages-Dex ckpt)."""

from __future__ import annotations

import os
import sys
import gc
from collections import deque
from typing import Deque, List, Optional

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

# LHL repo (train + inference code + Wan ckpt)
def _default_lhl_repo() -> str:
    rt_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    candidate = os.path.join(os.path.dirname(rt_root), "LHL-ActionImages-Dex")
    if os.path.isdir(candidate):
        return os.path.abspath(candidate)
    return "/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex"


_LHL_REPO = os.environ.get("LHL_REPO", _default_lhl_repo())
if _LHL_REPO not in sys.path:
    sys.path.insert(0, _LHL_REPO)

from inference.dual_batch_prep import prepare_dual_inference_batch  # noqa: E402
from inference_dual import resolve_ckpt_file_path  # noqa: E402
from training.models import ModelConfig  # noqa: E402
from training.utils import CenterCropToAspect, convert_intrinsics_after_center_crop_resize  # noqa: E402
from training.wan_video_action_images_dual import WanVideoActionImagesDualPipeline  # noqa: E402


def _endpose_to_8d(endpose: np.ndarray, gripper: float) -> np.ndarray:
    """RoboTwin endpose [x,y,z,qw,qx,qy,qz] + grip -> [x,y,z,qx,qy,qz,qw,grip]."""
    xyz = endpose[:3]
    qw, qx, qy, qz = endpose[3], endpose[4], endpose[5], endpose[6]
    return np.array([*xyz, qx, qy, qz, qw, float(gripper)], dtype=np.float32)


def _endpose_to_7d(endpose: np.ndarray, gripper: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation as R

    quat_xyzw = np.array([endpose[4], endpose[5], endpose[6], endpose[3]], dtype=np.float64)
    euler = R.from_quat(quat_xyzw).as_euler("xyz", degrees=False).astype(np.float32)
    return np.concatenate([endpose[:3], euler, [float(gripper)]]).astype(np.float32)


def raw16_to_sim_ee(action16: np.ndarray) -> np.ndarray:
    """Model [right_8d || left_8d] -> sim ee [left_7, lg, right_7, rg]."""
    r, l = action16[:8], action16[8:16]

    def _to7(a8: np.ndarray) -> np.ndarray:
        return np.concatenate([a8[:3], a8[6:7], a8[3:6]])

    return np.concatenate([_to7(l), [l[7]], _to7(r), [r[7]]]).astype(np.float32)


class DualSimPolicy:
    def __init__(self, usr_args: dict):
        self.height = int(usr_args.get("height", 384))
        self.width = int(usr_args.get("width", 384))
        self.num_frames = int(usr_args.get("num_frames", 48))
        self.num_inference_steps = int(usr_args.get("num_inference_steps", 30))
        self.cfg_scale = float(usr_args.get("cfg_scale", 1.0))
        self.exec_horizon = int(usr_args.get("exec_horizon", 24))
        self.seed = int(usr_args.get("seed", 42))
        self.camera_views: List[str] = list(
            usr_args.get("packed_views", ["head_camera", "left_camera", "right_camera"])
        )
        self.ckpt_path = os.path.abspath(os.path.expanduser(usr_args["ckpt_path"]))
        self.model_id = usr_args.get("model_id", "Wan-AI/Wan2.2-TI2V-5B")
        self.instruction: Optional[str] = None
        self._obs_hist: Deque[dict] = deque(maxlen=self.num_frames)
        self._action_queue: Deque[np.ndarray] = deque()
        self._frame_process = v2.Compose(
            [
                CenterCropToAspect(self.height, self.width),
                v2.Resize(size=(self.height, self.width), antialias=True),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        # 延迟加载 Wan：先让 SAPIEN/curobo 完成 warmup（需要 autograd），首次 get_action 再 load。
        self._pipe: Optional[WanVideoActionImagesDualPipeline] = None
        self._infer_count = 0

    def _ensure_pipe(self) -> WanVideoActionImagesDualPipeline:
        if self._pipe is None:
            self._pipe = self._load_pipe()
        return self._pipe

    def _load_pipe(self) -> WanVideoActionImagesDualPipeline:
        prev_cwd = os.getcwd()
        os.chdir(_LHL_REPO)
        use_offload = os.environ.get("MVVA_INFER_OFFLOAD", "0") not in ("0", "false", "False")
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[DualSimPolicy] loading Wan pipeline (MVVA_INFER_OFFLOAD={'1' if use_offload else '0'})")
            model_configs = [
                ModelConfig(
                    local_model_path="checkpoints",
                    model_id=self.model_id,
                    origin_file_pattern="diffusion_pytorch_model*.safetensors",
                    offload_device="cpu",
                    skip_download=True,
                ),
                ModelConfig(
                    local_model_path="checkpoints",
                    model_id=self.model_id,
                    origin_file_pattern="models_t5_umt5-xxl-enc-bf16*.pth",
                    offload_device="cpu",
                    skip_download=True,
                ),
                ModelConfig(
                    local_model_path="checkpoints",
                    model_id=self.model_id,
                    origin_file_pattern="Wan*_VAE.pth",
                    offload_device="cpu",
                    skip_download=True,
                ),
            ]
            tokenizer_config = ModelConfig(
                local_model_path="checkpoints",
                model_id=self.model_id,
                origin_file_pattern="google/*",
                skip_download=True,
            )
            pipe = WanVideoActionImagesDualPipeline.from_pretrained_with_dual_expert(
                torch_dtype=torch.bfloat16,
                device="cuda",
                model_configs=model_configs,
                tokenizer_config=tokenizer_config,
                redirect_common_files=False,
                action_dim=16,
                action_patch_size_t=1,
                action_inner_dim=int(os.environ.get("MVVA_ACTION_INNER_DIM", "1024")),
                action_num_heads=int(os.environ.get("MVVA_ACTION_NUM_HEADS", "8")),
                action_ffn_dim=int(os.environ.get("MVVA_ACTION_FFN_DIM", "4096")),
            )
            ckpt_file = resolve_ckpt_file_path(self.ckpt_path)
            sd = torch.load(ckpt_file, map_location="cpu")
            pipe.dit.load_state_dict(sd, strict=False)
            del sd
            gc.collect()
            if use_offload and hasattr(pipe, "enable_vram_management"):
                try:
                    pipe.enable_vram_management()
                    # DualExpert action_embedding 用 Conv1d，父类 VRAM wrapper 未覆盖，需手动上 GPU。
                    ae = getattr(pipe.dit, "action_embedding", None)
                    if ae is not None:
                        ae.to(device=pipe.device, dtype=pipe.torch_dtype)
                    print("[DualSimPolicy] enable_vram_management ok")
                except Exception as e:
                    print(f"[DualSimPolicy] enable_vram_management failed: {e}")
            elif not use_offload:
                pipe.vae.to("cuda")
                if pipe.text_encoder is not None:
                    pipe.text_encoder.to("cuda")
                pipe.dit.to("cuda")
                print("[DualSimPolicy] MVVA_INFER_OFFLOAD=0: VAE/T5/DiT on GPU")
            pipe.dit.eval()
            pipe.vae.eval()
            if pipe.text_encoder is not None:
                pipe.text_encoder.eval()
            print(f"[DualSimPolicy] loaded ckpt {ckpt_file}")
            return pipe
        finally:
            os.chdir(prev_cwd)

    def reset(self) -> None:
        self._obs_hist.clear()
        self._action_queue.clear()
        self.instruction = None
        self._infer_count = 0

    def set_instruction(self, text: str) -> None:
        self.instruction = text

    def update_obs(self, observation: dict) -> None:
        self._obs_hist.append(observation)

    def _window_for_infer(self) -> List[dict]:
        """Build ``num_frames`` obs window for i2va.

        Index 0 = **current** obs (pinned by i2va).  Following slots are recent
        history in reverse time order (t-1, t-2, …).  Short episodes pad the
        tail by repeating the oldest available frame — never episode-start
        padding at the front (that caused step-``exec_horizon`` replan resets).
        """
        hist = list(self._obs_hist)
        if not hist:
            raise RuntimeError("obs history empty")
        n = self.num_frames
        recent = hist[-n:]
        window = list(reversed(recent))
        while len(window) < n:
            window.append(window[-1])
        return window[:n]

    def _build_batch(self, hist: List[dict]) -> dict:
        stacked_video, stacked_extr, stacked_intr = [], [], []
        r8_list, l8_list, r7_list, l7_list = [], [], [], []

        for obs in hist:
            ep = obs["endpose"]
            r8_list.append(_endpose_to_8d(np.asarray(ep["right_endpose"]), ep["right_gripper"]))
            l8_list.append(_endpose_to_8d(np.asarray(ep["left_endpose"]), ep["left_gripper"]))
            r7_list.append(_endpose_to_7d(np.asarray(ep["right_endpose"]), ep["right_gripper"]))
            l7_list.append(_endpose_to_7d(np.asarray(ep["left_endpose"]), ep["left_gripper"]))

        for cam in self.camera_views:
            frames, extrs, intrs = [], [], []
            raw_res = None
            for obs in hist:
                cam_obs = obs["observation"][cam]
                img = Image.fromarray(cam_obs["rgb"]).convert("RGB")
                if raw_res is None:
                    raw_res = (img.height, img.width)
                frames.append(self._frame_process(img))
                extrs.append(np.asarray(cam_obs["cam2world_gl"], dtype=np.float32))
                intrs.append(np.asarray(cam_obs["intrinsic_cv"], dtype=np.float32))
            video_pt = torch.stack(frames, dim=0).permute(1, 0, 2, 3).contiguous()
            extr = np.stack(extrs, axis=0)
            intr = np.stack(intrs, axis=0)
            (intr_corr,) = convert_intrinsics_after_center_crop_resize(
                [intr], [raw_res], [(self.height, self.width)]
            )
            stacked_video.append(video_pt)
            stacked_extr.append(torch.from_numpy(extr))
            stacked_intr.append(torch.from_numpy(intr_corr))

        return {
            "video": torch.cat(stacked_video, dim=1).unsqueeze(0),
            "action_8d": torch.from_numpy(np.stack(r8_list, 0)).unsqueeze(0),
            "action_left_8d": torch.from_numpy(np.stack(l8_list, 0)).unsqueeze(0),
            "action_7d": torch.from_numpy(np.stack(r7_list, 0)).unsqueeze(0),
            "action_left_7d": torch.from_numpy(np.stack(l7_list, 0)).unsqueeze(0),
            "extrinsics": torch.cat(stacked_extr, dim=0).unsqueeze(0),
            "intrinsics": torch.cat(stacked_intr, dim=0).unsqueeze(0),
        }

    def _infer_chunk(self) -> None:
        if not self.instruction:
            raise RuntimeError("instruction not set")
        hist = self._window_for_infer()
        batch = self._build_batch(hist)
        dev = torch.device("cuda")
        video, raw_action, extr, intr, a7, a7_left = prepare_dual_inference_batch(
            batch,
            action_dim=16,
            layout_expand=True,
            layout_packed=True,
            dtype=torch.bfloat16,
            device=dev,
            dual_bimanual=True,
        )
        h, w = self.height, self.width
        T_tensor = int(video.shape[2])
        cur_seed = self.seed + self._infer_count
        self._infer_count += 1
        tile_h, tile_w = max(h // 16, 1), max(w // 16, 1)
        stride_h, stride_w = max(h // 32, 1), max(w // 32, 1)
        tiled_flag = h >= 64 and w >= 64
        pipe = self._ensure_pipe()
        with torch.inference_mode():
            _frames, pred_action = pipe(
                prompt=[self.instruction],
                negative_prompt=[""],
                video=video,
                action=raw_action,
                extrinsics=extr,
                intrinsics=intr,
                action_7d=a7,
                action_left_7d=a7_left,
                height=h,
                width=w,
                num_frames=T_tensor,
                cfg_scale=self.cfg_scale,
                num_inference_steps=self.num_inference_steps,
                seed=cur_seed,
                task_type="i2va",
                tiled=tiled_flag,
                tile_size=(tile_h, tile_w),
                tile_stride=(stride_h, stride_w),
            )
        pa = pred_action.float().cpu().numpy()
        if pa.ndim == 3:
            pa = pa[0]
        # i2va: index 0 = current (pinned); execute predicted actions for steps 1..
        start = 1
        max_exec = max(1, min(self.exec_horizon, pa.shape[0] - start))
        end = start + max_exec
        for t in range(start, end):
            a16 = pa[t]
            if not np.isfinite(a16).all():
                continue
            self._action_queue.append(raw16_to_sim_ee(a16))

    def get_action(self) -> List[np.ndarray]:
        if not self._action_queue:
            self._infer_chunk()
        if not self._action_queue:
            # fallback: hold current pose
            obs = self._obs_hist[-1]
            ep = obs["endpose"]
            hold = raw16_to_sim_ee(
                np.concatenate(
                    [
                        _endpose_to_8d(np.asarray(ep["right_endpose"]), ep["right_gripper"]),
                        _endpose_to_8d(np.asarray(ep["left_endpose"]), ep["left_gripper"]),
                    ]
                )
            )
            return [hold]
        return [self._action_queue.popleft()]
