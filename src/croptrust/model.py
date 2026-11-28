"""ConvNeXt-Tiny model factory and pretrained-weight verification (Phase 2).

Decision (configs/decisions.md, 2026-11-25 / 2026-11-28): ConvNeXt-Tiny is the only model
used in this project. No other architecture is implemented or compared.

This module never silently falls back to random initialisation. If the pretrained checkpoint
cannot be downloaded or loaded, `build_convnext_tiny` raises `PretrainedWeightsUnavailable`
instead of returning a randomly-initialised model.
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"


class PretrainedWeightsUnavailable(RuntimeError):
    """Raised when the pretrained checkpoint cannot be downloaded or loaded.

    Never caught silently to fall back to random initialisation elsewhere in this project.
    """


@dataclass
class InitVerificationReport:
    model_name: str
    num_classes: int
    timm_version: str
    torch_version: str
    device_checked: str
    pretrained_source: str
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    num_params_total: int
    num_params_backbone: int
    num_params_head: int
    weights_differ_from_random_init: bool
    mean_abs_diff_from_random_init: float
    passed: bool
    checked_at: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__

    def write_markdown(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# ConvNeXt-Tiny pretrained initialisation verification",
            "",
            f"Checked at: {self.checked_at}",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Model | `{self.model_name}` |",
            f"| Number of classes (new head) | {self.num_classes} |",
            f"| timm version | {self.timm_version} |",
            f"| torch version | {self.torch_version} |",
            f"| Pretrained source | {self.pretrained_source} |",
            f"| Cached checkpoint file | `{self.checkpoint_path}` |",
            f"| Checkpoint SHA-256 | `{self.checkpoint_sha256}` |",
            f"| Total parameters | {self.num_params_total:,} |",
            f"| Backbone parameters | {self.num_params_backbone:,} |",
            f"| New head parameters | {self.num_params_head:,} |",
            f"| Backbone differs from fresh random init | {self.weights_differ_from_random_init} |",
            f"| Mean abs. difference vs. random init (sampled tensors) | {self.mean_abs_diff_from_random_init:.6f} |",
            f"| **Verification passed** | **{self.passed}** |",
        ]
        if self.notes:
            lines += ["", "## Notes", *[f"- {n}" for n in self.notes]]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def _require_torch_timm():
    try:
        import timm
        import torch
    except ImportError as e:
        raise PretrainedWeightsUnavailable(
            "torch and timm are required to build ConvNeXt-Tiny. Install them (on Kaggle these "
            "are preinstalled; locally run `pip install torch timm` in .venv) before calling "
            "build_convnext_tiny()."
        ) from e
    return torch, timm


def _cached_checkpoint_path(torch, model_name: str) -> Path | None:
    """Best-effort lookup of the local cache file timm/huggingface_hub downloaded.

    Returns None if it cannot be located (verification still proceeds; sha256 is then None).
    """
    try:
        from huggingface_hub import try_to_load_from_cache

        repo_id = f"timm/{model_name}"
        for filename in ("model.safetensors", "pytorch_model.bin"):
            hit = try_to_load_from_cache(repo_id=repo_id, filename=filename)
            if hit and isinstance(hit, str) and Path(hit).is_file():
                return Path(hit)
    except Exception:
        pass
    return None


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_convnext_tiny(num_classes: int, model_name: str = MODEL_NAME, device: str | None = None):
    """Build ConvNeXt-Tiny with pretrained ImageNet-22k->1k weights and a new head.

    Raises PretrainedWeightsUnavailable if the pretrained checkpoint cannot be downloaded or
    loaded. Never returns a randomly-initialised model under that name.
    """
    torch, timm = _require_torch_timm()

    try:
        model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    except Exception as e:
        raise PretrainedWeightsUnavailable(
            f"Failed to download/load pretrained weights for '{model_name}'. Check internet "
            f"access (Kaggle: enable internet in notebook settings) and the model name. "
            f"Original error: {e}"
        ) from e

    pretrained_cfg = getattr(model, "pretrained_cfg", {}) or {}
    if not pretrained_cfg.get("url") and not pretrained_cfg.get("hf_hub_id"):
        raise PretrainedWeightsUnavailable(
            f"'{model_name}' has no resolvable pretrained source (pretrained_cfg is empty). "
            "Refusing to proceed with what may be a randomly-initialised model."
        )

    if device:
        model = model.to(device)
    return model


def verify_pretrained_init(num_classes: int, model_name: str = MODEL_NAME, seed: int = 42) -> InitVerificationReport:
    """Build the model and verify its backbone weights are the pretrained ones, not random.

    Verification method: build the model once with pretrained=True and once with
    pretrained=False (same architecture, same num_classes). Their backbone weights must
    differ materially — if they were numerically identical, pretrained loading silently
    failed and fell back to random init, which this function treats as a failure.
    """
    torch, timm = _require_torch_timm()
    notes: list[str] = []

    model = build_convnext_tiny(num_classes=num_classes, model_name=model_name)

    torch.manual_seed(seed)
    random_model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)

    pretrained_cfg = getattr(model, "pretrained_cfg", {}) or {}
    source = pretrained_cfg.get("hf_hub_id") or pretrained_cfg.get("url") or "unknown"

    ckpt_path = _cached_checkpoint_path(torch, model_name)
    ckpt_sha256 = _sha256_of(ckpt_path) if ckpt_path else None
    if ckpt_path is None:
        notes.append(
            "Could not locate the cached checkpoint file on disk to compute a SHA-256 "
            "(cache layout may differ by timm/huggingface_hub version). Pretrained loading "
            "was still verified by comparing weights against a random-init model below."
        )

    sd_pre = model.state_dict()
    sd_rand = random_model.state_dict()
    head_keys = {k for k in sd_pre if "head" in k or "fc" in k or "classifier" in k}
    backbone_keys = [k for k in sd_pre if k not in head_keys and sd_pre[k].dtype.is_floating_point]

    diffs = []
    for k in backbone_keys:
        if k in sd_rand and sd_pre[k].shape == sd_rand[k].shape:
            diffs.append((sd_pre[k] - sd_rand[k]).abs().mean().item())
    mean_abs_diff = sum(diffs) / len(diffs) if diffs else 0.0
    weights_differ = mean_abs_diff > 1e-4

    num_params_total = sum(p.numel() for p in model.parameters())
    num_params_head = sum(p.numel() for n, p in model.named_parameters() if n.split(".")[0] in {"head", "fc", "classifier"})
    num_params_backbone = num_params_total - num_params_head

    passed = weights_differ and bool(diffs)
    if not diffs:
        notes.append("No comparable backbone tensors found between pretrained and random-init models.")
    if not weights_differ:
        notes.append(
            "Pretrained weights are numerically indistinguishable from random init — "
            "pretrained loading likely failed silently."
        )

    report = InitVerificationReport(
        model_name=model_name,
        num_classes=num_classes,
        timm_version=timm.__version__,
        torch_version=torch.__version__,
        device_checked=("cuda" if torch.cuda.is_available() else "cpu"),
        pretrained_source=str(source),
        checkpoint_path=str(ckpt_path) if ckpt_path else None,
        checkpoint_sha256=ckpt_sha256,
        num_params_total=num_params_total,
        num_params_backbone=num_params_backbone,
        num_params_head=num_params_head,
        weights_differ_from_random_init=weights_differ,
        mean_abs_diff_from_random_init=mean_abs_diff,
        passed=passed,
        checked_at=datetime.now(timezone.utc).isoformat(),
        notes=notes,
    )
    if not passed:
        raise PretrainedWeightsUnavailable(
            f"Pretrained weight verification failed for '{model_name}': "
            f"mean_abs_diff_from_random_init={mean_abs_diff:.6f}. See notes: {notes}"
        )
    return report
