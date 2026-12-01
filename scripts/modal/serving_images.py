"""Lazy local image recipes and kernel checks for full-model serving.

Author: Winston Cai.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shlex
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import modal

from scripts.sources import compiled_source_digest


REMOTE_REPO = Path("/opt/flash-optimizations")
SGLANG_ROOT = Path("/sgl-workspace/sglang-remnant")
BUILD_MANIFEST = Path("/opt/remnant-build.json")


def source_env(integration: dict, identities: dict, model: str) -> dict[str, str]:
    return {
        **{
            f"REMNANT_{name.upper()}_SHA": identities[name]["commit"]
            for name in ("parent", "sglang", "flashmla")
        },
        "REMNANT_SOURCE_IDENTITIES": json.dumps(identities),
        "REMNANT_INTEGRATION": integration["version"],
        "REMNANT_MODEL_FAMILY": model,
        "REMNANT_COMPILED_IMAGE": os.environ.get("REMNANT_COMPILED_IMAGE", ""),
    }


def _add_modules(image: modal.Image, repo: Path, paths: tuple[str, ...]) -> modal.Image:
    for path in paths:
        image = image.add_local_file(repo / path, str(REMOTE_REPO / path), copy=True)
    return image


def download_image(repo: Path, *, extra_modules: tuple[str, ...] = ()) -> modal.Image:
    """CPU-only checkpoint recipe, independent of the serving image and its inputs."""
    import modal

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("huggingface-hub[hf-xet]==0.34.4")
        .env({"PYTHONPATH": str(REMOTE_REPO)})
    )
    return _add_modules(image, repo, ("scripts/model_profiles.py", "scripts/sources.py", *extra_modules))


def server_image(repo: Path, integration: dict, identities: dict, model: str) -> modal.Image:
    """Build from pins or verify the compiled sources before overlaying Python."""
    import modal

    compiled_image_id = os.environ.get("REMNANT_COMPILED_IMAGE")
    sglang_source = Path(identities["sglang"]["path"])
    version = integration["version"]
    if compiled_image_id:
        expected = compiled_source_digest(
            [sglang_source / "python/sglang/kernels", repo / integration["flashmla"] / "csrc"]
        )
        roots = [str(SGLANG_ROOT / "python/sglang/kernels"), "/opt/flashmla-remnant/csrc"]
        # Make the verification source part of the image layer's cache key.
        image = _add_modules(modal.Image.from_id(compiled_image_id), repo, ("scripts/sources.py",))
        verify = (
            f"import sys; sys.path.insert(0, {str(REMOTE_REPO)!r}); "
            "from scripts.sources import verify_compiled_image_sources; "
            f"verify_compiled_image_sources({expected!r}, {roots!r}, {version!r})"
        )
        image = image.run_commands("python3 -c " + shlex.quote(verify)).add_local_dir(
            sglang_source, str(SGLANG_ROOT), copy=True,
            ignore=("python/sglang/kernels/**", ".git", "**/__pycache__/**", "**/*.pyc"),
        )
    else:
        if identities["sglang"]["override"]:
            raise ValueError("Serving from a source override requires a verified compiled image")
        image = modal.Image.from_dockerfile(
            str(repo / integration["dockerfile"]),
            context_dir=str(repo),
            build_args={
                "REMNANT_BASE_IMAGE": integration["base_image"],
                "REMNANT_INTEGRATION": version,
                "REMNANT_SGLANG_SOURCE": integration["sglang"],
                "REMNANT_FLASHMLA_SOURCE": integration["flashmla"],
                "REMNANT_SGLANG_SHA": identities["sglang"]["commit"],
                "REMNANT_FLASHMLA_SHA": identities["flashmla"]["commit"],
            },
            ignore=modal.FilePatternMatcher.from_file(repo / ".dockerignore"),
        )
    image = (
        image.env(source_env(integration, identities, model))
        .dockerfile_commands(f"ENV PYTHONPATH={REMOTE_REPO}:$PYTHONPATH")
        .pip_install(f"modal=={modal.__version__}")
        .apt_install("curl", "jq", "util-linux", "coreutils")
    )
    image = _add_modules(image, repo, (
        "scripts/model_profiles.py", "scripts/sources.py", "scripts/modal/qualification.py",
        "scripts/modal/serving_runtime.py", "scripts/modal/serving_evals.py",
        "scripts/modal/serving_images.py",
    ))
    return image.add_local_dir(
        repo / "scripts/local", str(REMOTE_REPO / "scripts/local"), copy=True,
        ignore=("**/__pycache__/**", "**/*.pyc"),
    )


def kernel_extensions_ready(integration: str) -> bool:
    """Check installed serving extensions without invoking a compiler."""
    try:
        if integration == "v0.5.22":
            from sgl_kernel.flash_mla import verify_remnant_kernels

            verify_remnant_kernels()
            return True
        spec = importlib.util.find_spec("sgl_kernel")
        if spec is None or not spec.submodule_search_locations:
            return False
        package_dir = Path(next(iter(spec.submodule_search_locations)))
        flash_mla_source = (package_dir / "flash_mla.py").read_text()
        return (
            any(package_dir.glob("flashmla_ops*.so"))
            and any(package_dir.glob("remnant_ops*.so"))
            and "remnant_buffers" in flash_mla_source
            and "remnant_sparse_decode_fwd" in flash_mla_source
        )
    except (OSError, ImportError):
        return False


def check_loaded_serving_kernels(integration: str, cache_format: str) -> None:
    """Check Torch dispatch in the serving interpreter after device assignment."""
    if integration == "v0.5.22" and cache_format == "remnant":
        from sgl_kernel.flash_mla import verify_remnant_kernels

        verify_remnant_kernels()
        return

    import torch
    from sgl_kernel import flashmla_ops  # noqa: F401 -- registers sparse attention operators.

    operations = ["sparse_prefill_fwd", "sparse_decode_fwd"]
    if integration == "v0.5.18" and cache_format == "direct":
        operations.append("remnant_sparse_decode_fwd")
    for name in operations:
        qualified = f"sgl_kernel::{name}"
        if not torch._C._dispatch_has_kernel_for_dispatch_key(qualified, "CUDA"):
            raise RuntimeError(f"{qualified} is missing its CUDA kernel")


def _verify_files(artifacts: dict[str, str] | None, label: str, *, cache_env: str = "") -> None:
    if not artifacts:
        raise RuntimeError(f"Missing CPU-precompiled {label} artifacts")
    cache_root = os.environ.get(cache_env) if cache_env else None
    if cache_env and not cache_root:
        raise RuntimeError(f"{label} artifact cache requires {cache_env}")
    for name, expected in artifacts.items():
        path = Path(name)
        if cache_root and not path.is_relative_to(Path(cache_root)):
            raise RuntimeError(f"{label} artifact is outside {cache_env}: {path}")
        if not path.is_file():
            raise RuntimeError(f"Missing {label} artifact: {path}")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise RuntimeError(f"{label} artifact hash changed: {path}")


def verified_build_manifest(integration: str, identities: dict) -> dict:
    """Bind compiled-image artifacts to the submitted forks, including source overrides."""
    manifest = json.loads(BUILD_MANIFEST.read_text())
    if manifest.get("integration") != integration or manifest.get("arch") != "sm_90a":
        raise RuntimeError("Serving build integration or target does not match this SM90 worker")
    for family in ("sglang", "flashmla"):
        built = manifest["source_identities"][family]
        expected = identities[family]
        if built["commit"] != expected["commit"] or built.get("sha256") != expected.get("sha256"):
            raise RuntimeError(f"Serving build source mismatch: {family}")
    _verify_files(manifest.get("binaries"), "serving binary")
    return manifest


def check_serving_artifacts(model: str, integration: str, cache_format: str) -> None:
    """CPU gate in the selected worker image. The Dockerfile verifies dispatch at build time."""
    from scripts.modal.serving_runtime import resolve_cache_format

    mode = resolve_cache_format(model, integration, cache_format)
    if os.environ.get("REMNANT_BUILT_INTEGRATION", "v0.5.18") != integration:
        raise RuntimeError("Serving image belongs to a different integration")
    if "stubs" in os.environ.get("LD_LIBRARY_PATH", ""):
        raise RuntimeError("CPU-only driver stubs must not enter the GPU runtime")

    # Stock serving and the V4 Remnant extension are built by the shared Dockerfile.
    # Inspect its actual installation without loading CUDA libraries on this CPU worker.
    package = importlib.util.find_spec("sgl_kernel")
    if package is None or not package.submodule_search_locations:
        raise RuntimeError("The serving interpreter has no installed sgl_kernel")
    root = Path(next(iter(package.submodule_search_locations)))
    flashmla = list(root.glob("flashmla_ops*.so"))
    if not (root / "flash_mla.py").is_file() or len(flashmla) != 1:
        raise RuntimeError(f"Expected the FlashMLA shim and one extension in {root}")
    if integration == "v0.5.18" and mode == "direct" and len(list(root.glob("remnant_ops*.so"))) != 1:
        raise RuntimeError(f"Missing v0.5.18 Remnant extension in {root}")
    if mode != "remnant" or model == "dsv4":
        return

    if not os.environ.get("REMNANT_COMPILED_IMAGE") or not BUILD_MANIFEST.is_file():
        raise RuntimeError(f"{model} Remnant requires a CPU-prepared REMNANT_COMPILED_IMAGE")
    manifest = verify_prepared_model(model, integration, json.loads(os.environ["REMNANT_SOURCE_IDENTITIES"]))
    if flashmla[0].resolve() not in {Path(path).resolve() for path in manifest["binaries"]}:
        raise RuntimeError(f"Serving interpreter selected an unverified FlashMLA binary: {flashmla[0]}")


def verify_prepared_model(model: str, integration: str, identities: dict) -> dict:
    from scripts.model_profiles import model_profile

    manifest = verified_build_manifest(integration, identities)
    if model == "dsv41":
        # The kernel builder uses its dsv4 fixture for the upstream C2 producer.
        if manifest.get("model_family") != "dsv4" or manifest.get("validation_suite") not in (
            "v41-fp4", "v41-decode",
        ):
            raise RuntimeError("V4.1 Remnant requires a V4.1 FP4 build")
        cache_files = manifest.get("fp4_precompile_artifacts") or {}
        if not any(Path(name).name == "_c2_decode_pool_kernel.cubin" for name in cache_files):
            raise RuntimeError("Missing CPU-precompiled V4.1 C2 kernel cubin")
        _verify_files(cache_files, "V4.1 C2", cache_env="TRITON_CACHE_DIR")
        return manifest

    config = manifest.get("model_config") or {}
    profile = model_profile(model, integration)
    if (manifest.get("model_family") != "glm53" or config.get("revision") != profile.revision
            or config.get("sha256") != profile.config_sha256):
        raise RuntimeError("GLM build and pinned serving checkpoint differ")
    # The fork owns the exact producer, partial and combine geometry matrix.
    # Load the CPU-only validator directly to avoid importing the CUDA stack.
    path = SGLANG_ROOT / "python/sglang/benchmark/remnant/glm_artifacts.py"
    spec = importlib.util.spec_from_file_location("remnant_glm_artifacts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compiled = manifest.get("glm_compile")
    module.validate_compile_manifest(compiled)
    _verify_files(compiled["cache_files"], "GLM TileLang", cache_env="TILELANG_CACHE_DIR")
    return manifest
