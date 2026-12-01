"""Pinned model metadata for serving and kernel preparation. Author: Winston Cai."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelProfile:
    repository: str
    revision: str
    config_sha256: str
    directory: str
    volume: str
    shards: int
    checkpoint_bytes: int | None
    metadata_files: tuple[str, ...]
    integrations: tuple[str, ...]

    @property
    def config_url(self) -> str:
        return f"https://huggingface.co/{self.repository}/resolve/{self.revision}/config.json"


_PROFILES = {
    "dsv41": ModelProfile(
        repository="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
        config_sha256="8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
        directory="DeepSeek-V4.1-Flash-1017",
        volume="deepseek-v4-1-flash-1017",
        shards=48,
        checkpoint_bytes=510_296_708_312,
        metadata_files=(
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ),
        integrations=("v0.5.22",),
    ),
    "dsv4": ModelProfile(
        repository="deepseek-ai/DeepSeek-V4-Flash-0731",
        revision="7872f01b1d1fe23eabc4c98b48bffcef5a386062",
        config_sha256="6c8f3d2d3b48707541b88f32f22ef3f0f8a6b57d8523281e2b8d3cdb0ae9a023",
        directory="DeepSeek-V4-Flash-0731",
        volume="deepseek-v4-flash-0731",
        shards=48,
        checkpoint_bytes=None,
        metadata_files=("config.json", "model.safetensors.index.json"),
        integrations=("v0.5.18", "v0.5.22"),
    ),
    "glm53": ModelProfile(
        repository="zai-org/GLM-5.3-Flash",
        revision="46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        config_sha256="bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f",
        directory="GLM-5.3-Flash",
        volume="glm53-flash",
        shards=62,
        checkpoint_bytes=328_337_455_672,
        metadata_files=(
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ),
        integrations=("v0.5.22",),
    ),
}


def model_profile(family: str, integration: str) -> ModelProfile:
    """Resolve pinned assets without importing a runtime or accessing a service.

    V4.1 model-free tests retain their existing dsv4 configuration fixture.
    """
    if family not in _PROFILES:
        raise ValueError(f"Unsupported model family: {family!r}")
    profile = _PROFILES[family]
    if integration not in profile.integrations:
        raise ValueError(f"{family} requires an integration in {profile.integrations}")
    return profile


def check_model_cache(profile: ModelProfile, model_dir: Path) -> dict:
    """Verify the pinned shard set and Hugging Face receipts on a mounted volume."""
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    expected_shards = profile.shards
    if len(names) != expected_shards:
        raise RuntimeError(
            f"Expected {expected_shards} pinned checkpoint shards, got {len(names)}"
        )
    metadata_files = list(profile.metadata_files)
    for name in names + metadata_files:
        path = model_dir / name
        receipt = model_dir / ".cache/huggingface/download" / (name + ".metadata")
        if (
            not path.is_file()
            or path.stat().st_size == 0
            or not receipt.is_file()
            or receipt.read_text().splitlines()[:1] != [profile.revision]
        ):
            raise RuntimeError(f"missing or unpinned checkpoint file: {name}")
    size = sum((model_dir / name).stat().st_size for name in names)
    if (
        profile.checkpoint_bytes is not None
        and size != profile.checkpoint_bytes
    ):
        raise RuntimeError(
            f"Expected {profile.checkpoint_bytes} checkpoint bytes, got {size}"
        )
    raw_config = (model_dir / "config.json").read_bytes()
    config_digest = hashlib.sha256(raw_config).hexdigest()
    if config_digest != profile.config_sha256:
        raise RuntimeError(
            f"Checkpoint config digest mismatch for {profile.repository} at {profile.revision}: "
            f"expected {profile.config_sha256}, got {config_digest}"
        )
    config = json.loads(raw_config)
    result = {
        "revision": profile.revision,
        "config_sha256": config_digest,
        "shards": len(names),
        "bytes": size,
        "heads": config.get("text_config", config)["num_attention_heads"],
        "layers": config.get("text_config", config).get(
            "num_hidden_layers", len(config.get("compress_ratios", ()))
        ),
    }
    print(json.dumps(result), flush=True)
    return result
