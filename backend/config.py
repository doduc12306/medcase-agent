from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="MedCase Agent", description="Configurable product display name")
    runtime_mode: Literal["mock", "colab", "local-gpu", "hybrid"] = Field(
        default="mock",
        description="mock (CPU 0 VRAM) | colab (Colab Pro L4/A100) | local-gpu (16GB WSL2) | hybrid (API orchestrator)",
    )
    low_vram_mode: bool = Field(
        default=True,
        description="Conserve VRAM for 16GB GPUs: BiomedCLIP on CPU, MedGemma 4-bit NF4, aggressive CUDA cache release",
    )
    unload_after_run: bool = Field(
        default=False,
        description="If true, unloads GPU models after each case completes (drops VRAM to ~0 GB, slower next run)",
    )

    max_agent_steps: int = Field(default=8, ge=2, le=20)
    enable_replay_cache: bool = Field(default=True)

    # Hugging Face / model identifiers
    hf_token: str = Field(default="")
    hf_home: str = Field(default="")
    medgemma_model_id: str = Field(default="google/medgemma-1.5-4b-it")
    biomedclip_model_id: str = Field(
        default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    medsam_checkpoint: str = Field(default="")

    # OpenAI-compatible Orchestrator LLM (Ollama / vLLM / Gemini / OpenAI)
    llm_base_url: str = Field(default="http://localhost:11434/v1")
    llm_api_key: str = Field(default="ollama")
    llm_model: str = Field(default="qwen3:8b")

    # Paths
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    cases_dir: Path = Field(default=PROJECT_ROOT / "data" / "cases")
    guidelines_path: Path = Field(default=PROJECT_ROOT / "data" / "guidelines" / "thoracic_guidelines.json")
    replay_cache_dir: Path = Field(default=PROJECT_ROOT / "data" / "replay_cache")
    audit_log_dir: Path = Field(default=PROJECT_ROOT / "data" / "audit_logs")

    # API
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    @property
    def is_mock(self) -> bool:
        return self.runtime_mode == "mock"

    @property
    def use_gpu_vision(self) -> bool:
        return self.runtime_mode in {"colab", "local-gpu"}

    @property
    def use_remote_llm(self) -> bool:
        return self.runtime_mode in {"colab", "local-gpu", "hybrid"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.replay_cache_dir.mkdir(parents=True, exist_ok=True)
    settings.audit_log_dir.mkdir(parents=True, exist_ok=True)
    # Propagate HF_TOKEN / HF_HOME from .env into process env so open_clip & huggingface_hub also authenticate
    if settings.hf_token and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = settings.hf_token
    if settings.hf_home and not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = settings.hf_home
    return settings
