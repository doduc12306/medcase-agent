from __future__ import annotations

import gc
import logging
import threading
from typing import Any, Callable

from backend.config import get_settings

logger = logging.getLogger(__name__)


class VRAMManager:
    """
    Single shared GPU Model Registry across all 3 FastMCP servers.

    Prevents duplicated CUDA contexts across retrieval/vision/verification tools,
    enforces LOW_VRAM_MODE (16GB GPUs such as RTX 5080 WSL2), and tracks peak VRAM.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._models: dict[str, Any] = {}
        self._devices: dict[str, str] = {}
        self._peak_vram_mb: float = 0.0

    def cuda_available(self) -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def target_device(self, model_name: str, prefer_cpu_in_low_vram: bool = False) -> str:
        settings = get_settings()
        if settings.is_mock or not settings.use_gpu_vision or not self.cuda_available():
            return "cpu"
        if prefer_cpu_in_low_vram and settings.low_vram_mode:
            return "cpu"
        return "cuda"

    def get_or_load(
        self,
        model_name: str,
        loader: Callable[[str], Any],
        prefer_cpu_in_low_vram: bool = False,
    ) -> Any:
        with self._lock:
            if model_name in self._models:
                return self._models[model_name]
            device = self.target_device(model_name, prefer_cpu_in_low_vram=prefer_cpu_in_low_vram)
            logger.info("Loading model '%s' on device=%s", model_name, device)
            instance = loader(device)
            self._models[model_name] = instance
            self._devices[model_name] = device
            self.record_vram_usage()
            return instance

    def unload(self, model_name: str) -> None:
        with self._lock:
            if model_name in self._models:
                del self._models[model_name]
                self._devices.pop(model_name, None)
                self.release_cache(force=True)

    def unload_all(self, include_ollama: bool = False) -> dict[str, Any]:
        """Unload all PyTorch models from GPU/RAM and optionally evict the Ollama model from VRAM."""
        with self._lock:
            removed = list(self._models.keys())
            self._models.clear()
            self._devices.clear()
            self.release_cache(force=True)

        ollama_evicted = False
        if include_ollama:
            try:
                import httpx

                settings = get_settings()
                base = settings.llm_base_url.rstrip("/")
                if "11434" in base or settings.llm_api_key.lower() == "ollama":
                    root = base[:-3] if base.endswith("/v1") else base
                    httpx.post(
                        f"{root}/api/generate",
                        json={"model": settings.llm_model, "keep_alive": 0},
                        timeout=8.0,
                    )
                    ollama_evicted = True
            except Exception:
                pass

        return {"unloaded_models": removed, "ollama_evicted": ollama_evicted, "status": self.status()}

    def release_cache(self, force: bool = False) -> None:
        if not force and not get_settings().low_vram_mode:
            self.record_vram_usage()
            return
        gc.collect()
        if self.cuda_available():
            try:
                import torch

                torch.cuda.empty_cache()
                self.record_vram_usage()
            except Exception:
                pass

    def record_vram_usage(self) -> float:
        if not self.cuda_available():
            return self._peak_vram_mb
        try:
            import torch

            allocated_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            if allocated_mb > self._peak_vram_mb:
                self._peak_vram_mb = round(allocated_mb, 1)
        except Exception:
            pass
        return self._peak_vram_mb

    def reset_peak_stats(self) -> None:
        self._peak_vram_mb = 0.0
        if self.cuda_available():
            try:
                import torch

                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

    def status(self) -> dict[str, Any]:
        return {
            "cuda_available": self.cuda_available(),
            "loaded_models": dict(self._devices),
            "peak_vram_mb": self.record_vram_usage(),
            "low_vram_mode": get_settings().low_vram_mode,
            "runtime_mode": get_settings().runtime_mode,
        }


_SINGLETON = VRAMManager()


def get_vram_manager() -> VRAMManager:
    return _SINGLETON
