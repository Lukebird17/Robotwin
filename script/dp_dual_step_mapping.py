"""Map dual optimizer steps <-> DP training for checkpoint alignment.

Default mode ``grad_steps`` (DP_DUAL_ALIGN_MODE=grad_steps):
  Save / select DP ckpt when ``global_step`` (optimizer update count) reaches
  the same milestone as dual, e.g. step10000.ckpt at ~10000 grad updates.

  Approx epoch for reference only:
    dp_epoch ≈ round(dual_step / DP_BATCHES_PER_EPOCH)

Legacy mode ``fraction`` (DP_DUAL_ALIGN_MODE=fraction):
    dp_epoch = round(dual_step / DUAL_REF_MAX_STEPS * DP_NUM_EPOCHS)

RoboTwin 3-task aloha DP (550 episodes, batch 128, horizon 8):
  ~60394 train samples -> 471 optimizer steps / DP epoch (single-task)

Multi3t merged (3×550 episodes, batch 64, aligned with Dual global batch):
  ~2830 optimizer steps / epoch (approx; set DP_BATCHES_PER_EPOCH accordingly)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass


def _env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    return int(raw) if raw else default


def _env_steps(name: str, default: str) -> list[int]:
    raw = (os.environ.get(name) or default).strip()
    return [int(x) for x in raw.split(",") if x.strip()]


def _env_bool(name: str, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


DUAL_REF_MAX_STEPS = _env_int("DUAL_REF_MAX_STEPS", 50000)
DP_NUM_EPOCHS = _env_int("DP_NUM_EPOCHS", 600)
DUAL_MILESTONE_STEPS = _env_steps("DUAL_MILESTONE_STEPS", "10000,20000,30000,40000,50000,60000,70000,80000,90000,100000")
DP_BATCHES_PER_EPOCH = _env_int("DP_BATCHES_PER_EPOCH", 471)
DP_BATCHES_PER_EPOCH_MULTI3T = _env_int("DP_BATCHES_PER_EPOCH_MULTI3T", 2830)
DP_DUAL_ALIGN_MODE = (os.environ.get("DP_DUAL_ALIGN_MODE") or "grad_steps").strip().lower()
DP_GRAD_MILESTONE_SAVE = _env_bool("DP_GRAD_MILESTONE_SAVE", True)


def align_mode() -> str:
    mode = (os.environ.get("DP_DUAL_ALIGN_MODE") or DP_DUAL_ALIGN_MODE or "grad_steps").strip().lower()
    return mode if mode in ("grad_steps", "fraction") else "grad_steps"


def parse_milestone_grad_steps(raw: str | None = None) -> list[int]:
    steps = _env_steps("DUAL_MILESTONE_STEPS", "10000,20000,30000") if raw is None else [
        int(x) for x in raw.split(",") if x.strip()
    ]
    out = sorted({int(s) for s in steps if int(s) > 0})
    return out


def is_grad_milestone_save_enabled() -> bool:
    return _env_bool("DP_GRAD_MILESTONE_SAVE", DP_GRAD_MILESTONE_SAVE)


@dataclass(frozen=True)
class Milestone:
    dual_step: int
    dp_epoch: int
    alias: str
    dp_grad_steps_approx: int
    dual_fraction: float
    align_mode: str

    def to_dict(self) -> dict:
        return {
            "dual_step": self.dual_step,
            "dp_epoch": self.dp_epoch,
            "alias": self.alias,
            "dp_grad_steps_approx": self.dp_grad_steps_approx,
            "dual_fraction": round(self.dual_fraction, 4),
            "align_mode": self.align_mode,
        }


def dual_step_to_dp_epoch_fraction(
    dual_step: int,
    *,
    dual_ref_max: int | None = None,
    dp_num_epochs: int | None = None,
) -> int:
    ref = DUAL_REF_MAX_STEPS if dual_ref_max is None else dual_ref_max
    epochs = DP_NUM_EPOCHS if dp_num_epochs is None else dp_num_epochs
    if ref <= 0:
        raise ValueError("dual_ref_max must be > 0")
    return max(1, round(int(dual_step) / ref * epochs))


def dual_step_to_dp_epoch_grad(dual_step: int, *, batches_per_epoch: int | None = None) -> int:
    bpe = DP_BATCHES_PER_EPOCH if batches_per_epoch is None else batches_per_epoch
    if bpe <= 0:
        raise ValueError("batches_per_epoch must be > 0")
    return max(1, round(int(dual_step) / bpe))


def dual_step_to_dp_epoch(
    dual_step: int,
    *,
    mode: str | None = None,
    dual_ref_max: int | None = None,
    dp_num_epochs: int | None = None,
    batches_per_epoch: int | None = None,
) -> int:
    if (mode or align_mode()) == "fraction":
        return dual_step_to_dp_epoch_fraction(
            dual_step, dual_ref_max=dual_ref_max, dp_num_epochs=dp_num_epochs
        )
    return dual_step_to_dp_epoch_grad(dual_step, batches_per_epoch=batches_per_epoch)


def milestone_alias(dual_step: int) -> str:
    return f"step{int(dual_step)}"


def compute_milestones(
    dual_steps: list[int] | None = None,
    *,
    mode: str | None = None,
    dual_ref_max: int | None = None,
    dp_num_epochs: int | None = None,
    batches_per_epoch: int | None = None,
) -> list[Milestone]:
    steps = DUAL_MILESTONE_STEPS if dual_steps is None else dual_steps
    ref = DUAL_REF_MAX_STEPS if dual_ref_max is None else dual_ref_max
    bpe = DP_BATCHES_PER_EPOCH if batches_per_epoch is None else batches_per_epoch
    m = mode or align_mode()
    out: list[Milestone] = []
    for dual_step in steps:
        dual_step = int(dual_step)
        ep = dual_step_to_dp_epoch(
            dual_step,
            mode=m,
            dual_ref_max=ref,
            dp_num_epochs=dp_num_epochs,
            batches_per_epoch=bpe,
        )
        if m == "grad_steps":
            dp_grad = dual_step
        else:
            dp_grad = ep * bpe
        out.append(
            Milestone(
                dual_step=dual_step,
                dp_epoch=ep,
                alias=milestone_alias(dual_step),
                dp_grad_steps_approx=dp_grad,
                dual_fraction=dual_step / ref,
                align_mode=m,
            )
        )
    return out


def milestone_epoch_set(milestones: list[Milestone] | None = None) -> list[int]:
    ms = compute_milestones() if milestones is None else milestones
    return sorted({m.dp_epoch for m in ms})


def write_mapping_manifest(ckpt_dir: str, milestones: list[Milestone] | None = None) -> str:
    ms = compute_milestones() if milestones is None else milestones
    m = ms[0].align_mode if ms else align_mode()
    if m == "grad_steps":
        formula = "save when DP global_step >= dual_step; dp_epoch ≈ round(dual_step / dp_batches_per_epoch)"
    else:
        formula = "dp_epoch = round(dual_step / dual_ref_max_steps * dp_num_epochs)"
    payload = {
        "align_mode": m,
        "grad_milestone_save": is_grad_milestone_save_enabled(),
        "dual_ref_max_steps": DUAL_REF_MAX_STEPS,
        "dp_num_epochs": DP_NUM_EPOCHS,
        "dp_batches_per_epoch": DP_BATCHES_PER_EPOCH,
        "formula": formula,
        "milestones": [m.to_dict() for m in ms],
    }
    path = os.path.join(ckpt_dir, "dual_step_mapping.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


if __name__ == "__main__":
    ms = compute_milestones()
    m = align_mode()
    print(
        f"align_mode={m} grad_milestone_save={is_grad_milestone_save_enabled()} "
        f"dual_ref_max_steps={DUAL_REF_MAX_STEPS} dp_num_epochs={DP_NUM_EPOCHS} "
        f"batches/epoch={DP_BATCHES_PER_EPOCH}"
    )
    for item in ms:
        print(
            f"  dual {item.dual_step:5d} ({item.dual_fraction*100:4.0f}%) -> "
            f"DP epoch ~{item.dp_epoch:3d}  alias {item.alias}.ckpt  "
            f"(target grad steps ~{item.dp_grad_steps_approx})"
        )
