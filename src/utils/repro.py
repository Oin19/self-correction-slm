"""Reproducibility, lineage hashing, and runtime manifest helpers (no heavy ML deps)."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from typing import Any, Dict, Optional


def set_global_seed(seed: int) -> None:
    """Seed python/numpy/torch for reproducible rollouts when available."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def git_commit_sha(cwd: str = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd or os.getcwd(),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return ""


def compute_file_sha256(path: Optional[str]) -> Optional[str]:
    """Return hex SHA-256 digest of ``path`` if it is an existing file, else ``None``."""
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_checkpoint_lineage(
    checkpoint_path: Optional[str],
    parent_checkpoint_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect a LoRA/model checkpoint directory and record exact file hashes and config."""
    info: Dict[str, Any] = {
        "checkpoint_path": checkpoint_path,
        "resolved_path": os.path.abspath(checkpoint_path) if checkpoint_path and os.path.exists(checkpoint_path) else None,
        "adapter_safetensors_sha256": None,
        "adapter_safetensors_bytes": None,
        "adapter_config": None,
    }
    if checkpoint_path and os.path.isdir(checkpoint_path):
        st_path = os.path.join(checkpoint_path, "adapter_model.safetensors")
        bin_path = os.path.join(checkpoint_path, "adapter_model.bin")
        weight_path = st_path if os.path.isfile(st_path) else (bin_path if os.path.isfile(bin_path) else None)
        if weight_path:
            info["adapter_weights_file"] = os.path.basename(weight_path)
            info["adapter_safetensors_sha256"] = compute_file_sha256(weight_path)
            info["adapter_safetensors_bytes"] = os.path.getsize(weight_path)
        cfg_path = os.path.join(checkpoint_path, "adapter_config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                info["adapter_config"] = {
                    "r": cfg.get("r"),
                    "lora_alpha": cfg.get("lora_alpha"),
                    "lora_dropout": cfg.get("lora_dropout"),
                    "target_modules": cfg.get("target_modules"),
                    "base_model_name_or_path": cfg.get("base_model_name_or_path"),
                }
            except Exception:
                pass
    if parent_checkpoint_path:
        info["parent_checkpoint"] = collect_checkpoint_lineage(parent_checkpoint_path, None)
    return info


def collect_environment_metadata() -> Dict[str, Any]:
    """Capture runtime Python, package, and GPU hardware details."""
    pkgs = {}
    for pkg in ("torch", "transformers", "peft", "trl", "datasets", "accelerate", "bitsandbytes"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except Exception:
            pkgs[pkg] = None
    gpu_info: Dict[str, Any] = {"cuda_available": False, "device_count": 0, "devices": []}
    try:
        import torch
        gpu_info["cuda_available"] = bool(torch.cuda.is_available())
        if gpu_info["cuda_available"]:
            cnt = torch.cuda.device_count()
            gpu_info["device_count"] = cnt
            gpu_info["devices"] = [torch.cuda.get_device_name(i) for i in range(cnt)]
    except Exception:
        pass
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": pkgs,
        "gpu": gpu_info,
    }


def write_runtime_manifest(
    manifest_path: str,
    payload: Dict[str, Any],
    commit_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a runtime-generated provenance manifest JSON file without post-hoc fabrication."""
    out_dir = os.path.dirname(os.path.abspath(manifest_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    resolved_sha = (commit_sha if commit_sha is not None else git_commit_sha()) or None
    manifest = {
        "manifest_source": "generated_at_runtime",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": resolved_sha,
        "environment": collect_environment_metadata(),
    }
    manifest.update(payload)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
