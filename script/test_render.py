import sys
import warnings
import os
import traceback

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)

import gymnasium as gym
import sapien.core as sapien
import toppra as ta


class Sapien_TEST(gym.Env):
    def __init__(self):
        super().__init__()
        ta.setup_logging("CRITICAL")
        try:
            self.setup_scene()
            print("\033[32mRender Well\033[0m")
        except Exception:
            print("\033[31mRender Error\033[0m")
            traceback.print_exc()
            print(
                "\n[hint] 常见原因: Vulkan 找不到 NVIDIA GPU (failed to find a rendering device)\n"
                "  1) source script/env_uv.sh   # 会设置 VK_ICD_FILENAMES 等\n"
                "  2) bash script/archive/check_render_env.sh\n"
                "  3) 节点需安装 libnvidia-gl / vulkan-tools；Docker 需 graphics capability\n"
                "  4) export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json\n",
                file=sys.stderr,
            )
            raise SystemExit(1)

    def setup_scene(self, **kwargs):
        from sapien.render import set_global_config

        set_global_config(max_num_materials=50000, max_num_textures=50000)
        sapien.render.set_camera_shader_dir("rt")
        sapien.render.set_ray_tracing_samples_per_pixel(32)
        sapien.render.set_ray_tracing_path_depth(8)
        sapien.render.set_ray_tracing_denoiser("oidn")

        # SAPIEN 3.0: Scene() replaces Engine()+SapienRenderer()+create_scene()
        self.scene = sapien.Scene()
        self.engine = getattr(self.scene, "engine", None)


if __name__ == "__main__":
    Sapien_TEST()
