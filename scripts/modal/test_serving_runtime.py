"""CPU-only contract for the shared full-model serving launcher. Author: Winston Cai."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts.modal import serving_images as images
from scripts.modal import serving_runtime as runtime
from scripts.model_profiles import model_profile


REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = Path("/models/a pinned checkpoint")


class ServingConfigurationTest(unittest.TestCase):
    def test_worker_profiles_and_real_launcher_arguments(self):
        profiles = [
            ("dsv4", "deepseek-v4-flash", "H100!:4", "4", None),
            ("dsv41", "deepseek-v4-1-flash", "H200!:4", "4", "deepseek-v41"),
            ("glm53", "glm53-flash", "H100!:8", "8", "auto"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "sglang"
            executable.write_text("#!/bin/bash\nprintf '%s\\0' \"$@\"\n")
            executable.chmod(0o755)
            for model, served_name, gpu, tp, parser in profiles:
                for mode in ("", "baseline", "remnant"):
                    with self.subTest(model=model, mode=mode):
                        with patch.dict(os.environ, {"PATH": os.defpath}, clear=True):
                            env = runtime.server_environment(
                                model, "v0.5.22", mode, MODEL_DIR, REPO,
                            )
                        env["PATH"] = f"{tmp}:{env['PATH']}"
                        value = json.dumps({"arbitrary": "spaces;$(false)"})
                        args = runtime.server_flags(
                            "--mem-fraction-static .85 --json-model-override-args "
                            + shlex.quote(value)
                        )
                        command = [
                            "bash", str(REPO / "scripts/local/run-server.sh"), env["SERVING_MODE"],
                            env["MODEL_PATH"], "127.0.0.1", env["PORT"], *args,
                        ]
                        result = subprocess.check_output(command, env=env, timeout=5)
                        flags = result.decode().split("\0")[:-1]
                        self.assertEqual(runtime.server_resources(model), gpu)
                        self.assertEqual(flags[0], "serve")
                        for key, expected in [
                            ("--tp", tp), ("--model-path", str(MODEL_DIR)),
                            ("--served-model-name", served_name),
                            ("--kv-cache-format", mode or "baseline"),
                        ]:
                            self.assertEqual(flags.count(key), 1)
                            self.assertEqual(flags[flags.index(key) + 1], expected)
                        if parser:
                            self.assertIn("--language-model-only", flags)
                            self.assertEqual(flags[flags.index("--ep") + 1], tp)
                            self.assertEqual(flags[flags.index("--reasoning-parser") + 1], parser)
                        self.assertEqual(flags[-4:], list(args))

    def test_compiled_v4_uses_the_serving_venv(self):
        with patch.dict(os.environ, REMNANT_COMPILED_IMAGE="im-prepared"):
            env = runtime.server_environment("dsv4", "v0.5.22", "baseline", MODEL_DIR, REPO)
        self.assertEqual(env["PATH"].split(os.pathsep)[0], "/opt/sglang/bin")

    def test_legacy_cache_modes_and_invalid_combinations(self):
        for fmt, expected in (("", "native"), ("native", "native"), ("direct", "direct")):
            self.assertEqual(runtime.resolve_cache_format("dsv4", "v0.5.18", fmt), expected)
        for model, integration, mode in [
            ("dsv41", "v0.5.18", ""), ("glm53", "v0.5.18", ""), ("bad", "v0.5.22", ""),
            ("dsv4", "v0.5.22", "direct"), ("dsv4", "v0.5.22", "native"),
            ("dsv4", "v0.5.18", "remnant"),
        ]:
            with self.subTest(model=model, integration=integration, mode=mode):
                with self.assertRaises(ValueError):
                    runtime.resolve_cache_format(model, integration, mode)

    def test_protected_and_malformed_arguments_fail_locally(self):
        for flags in (
            "--host=localhost", "--mem-fraction-static .9 --tp-size=1",
            "--tensor-parallel-s 1", "--kv-cache-format remnant",
            "--model other", "--config settings.yaml", "--p 123", "-- --port=x",
            "--api-key=x", "--admin-api-key=y", "--ssl-certfile=/tmp/test",
            "--random-seed '", "positional", "--json-model-override-args '\0'",
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                runtime.server_flags(flags)


class ServerLifetimeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = Path(self.tmp.name) / "server.log"
        self.env = {"SERVING_MODE": "baseline", "MODEL_PATH": str(MODEL_DIR), "PORT": "30211"}

    def test_server_cleanup_after_readiness_and_client_failure(self):
        with (
            patch.object(runtime.socket, "socket") as socket,
            patch.object(runtime.subprocess, "Popen") as launch,
            patch.object(runtime.urllib.request, "urlopen") as health,
            patch.object(runtime, "stop_process_group") as stop,
        ):
            process = launch.return_value
            process.poll.return_value = None
            health.return_value.__enter__.return_value.status = 200
            with self.assertRaisesRegex(ValueError, "client failed"):
                with runtime.running_server(
                    self.env, self.log, time.monotonic() + 3, repo=REPO,
                    host="0.0.0.0", extra_args=("--random-seed", "42"),
                ) as ready:
                    self.assertIs(ready, process)
                    raise ValueError("client failed")
            socket.return_value.__enter__.return_value.bind.assert_called_once_with(("0.0.0.0", 30211))
            self.assertTrue(launch.call_args.kwargs["start_new_session"])
            self.assertEqual(launch.call_args.args[0][-4:], ["0.0.0.0", "30211", "--random-seed", "42"])
            self.assertLessEqual(health.call_args.kwargs["timeout"], 3)
            stop.assert_called_once_with(process)

    def test_cleanup_on_startup_exit_and_timeout(self):
        for status, deadline, error in [
            (0, time.monotonic() + 60, RuntimeError), (None, 0, TimeoutError),
        ]:
            with (
                self.subTest(status=status),
                patch.object(runtime.socket, "socket"),
                patch.object(runtime.subprocess, "Popen") as launch,
                patch.object(runtime.urllib.request, "urlopen") as health,
                patch.object(runtime, "stop_process_group") as stop,
            ):
                launch.return_value.poll.return_value = status
                with self.assertRaises(error):
                    with runtime.running_server(self.env, self.log, deadline, repo=REPO):
                        self.fail("server should never report readiness")
                health.assert_not_called()
                stop.assert_called_once_with(launch.return_value)

    def test_fragmented_fatal_log_marker(self):
        def append_error(*args, **kwargs):
            with self.log.open("ab") as stream:
                stream.write(b" of memory")
            raise urllib.error.URLError("unavailable")

        def start(*args, **kwargs):
            self.log.write_bytes(b"CUDA out")
            server = MagicMock()
            server.poll.return_value = None
            return server

        with (
            patch.object(runtime.socket, "socket"),
            patch.object(runtime.subprocess, "Popen", side_effect=start),
            patch.object(runtime.urllib.request, "urlopen", side_effect=append_error) as health,
            patch.object(runtime.time, "sleep"), patch.object(runtime, "stop_process_group") as stop,
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                with runtime.running_server(
                    self.env, self.log, time.monotonic() + 1, repo=REPO,
                    fatal_markers=("CUDA out of memory",),
                ):
                    self.fail("worker should have failed its startup")
            health.assert_called_once()
            stop.assert_called_once()

    def test_deadline_and_crash_during_serving(self):
        proc = MagicMock()
        proc.wait.side_effect = subprocess.TimeoutExpired("sglang", 2)
        runtime.wait_for_server(proc, time.monotonic() + 2, self.log)
        self.assertLessEqual(proc.wait.call_args.kwargs["timeout"], 2)
        proc.wait.side_effect = None
        proc.wait.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "status 1"):
            runtime.wait_for_server(proc, time.monotonic() + 2, self.log)


class ServingArtifactTest(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.receipt = self.root / "build.json"
        self.enterContext(patch.object(images, "BUILD_MANIFEST", self.receipt))
        self.enterContext(patch.object(
            images.importlib.util, "find_spec",
            return_value=MagicMock(submodule_search_locations=[tmp]),
        ))
        self.identities = {"sglang": {"commit": "sg"}, "flashmla": {"commit": "fm"}}
        self.enterContext(patch.dict(os.environ, {
            "REMNANT_BUILT_INTEGRATION": "v0.5.22",
            "REMNANT_COMPILED_IMAGE": "im-test",
            "REMNANT_SOURCE_IDENTITIES": json.dumps(self.identities),
            "TILELANG_CACHE_DIR": tmp, "TRITON_CACHE_DIR": tmp,
        }, clear=True))
        (self.root / "flash_mla.py").touch()
        self.binary = self.root / "flashmla_ops.test.so"
        self.binary.write_bytes(b"extension")
        self.build = {
            "arch": "sm_90a", "integration": "v0.5.22",
            "source_identities": self.identities,
            "binaries": {str(self.binary): hashlib.sha256(b"extension").hexdigest()},
        }

    def test_fresh_image_dispatch(self):
        for model in ("dsv4", "dsv41", "glm53"):
            with self.subTest(model=model):
                images.check_serving_artifacts(model, "v0.5.22", "baseline")
                if model == "dsv4":
                    images.check_serving_artifacts(model, "v0.5.22", "remnant")
                else:
                    with self.assertRaisesRegex(RuntimeError, "CPU-prepared"):
                        images.check_serving_artifacts(model, "v0.5.22", "remnant")
        with patch.dict(os.environ, REMNANT_BUILT_INTEGRATION="v0.5.18"):
            images.check_serving_artifacts("dsv4", "v0.5.18", "native")
            with self.assertRaisesRegex(RuntimeError, "Remnant extension"):
                images.check_serving_artifacts("dsv4", "v0.5.18", "direct")
            (self.root / "remnant_ops.test.so").touch()
            images.check_serving_artifacts("dsv4", "v0.5.18", "direct")

    def test_prepared_v41_requires_its_c2_artifact_and_source(self):
        cache = self.root / "_c2_decode_pool_kernel.cubin"
        cache.write_bytes(b"compiled")
        self.build.update(
            model_family="dsv4", validation_suite="v41-fp4",
            fp4_precompile_artifacts={str(cache): hashlib.sha256(b"compiled").hexdigest()},
        )
        self.receipt.write_text(json.dumps(self.build))
        images.check_serving_artifacts("dsv41", "v0.5.22", "remnant")
        with patch.dict(os.environ, TRITON_CACHE_DIR="/different/cache"):
            with self.assertRaisesRegex(RuntimeError, "outside TRITON_CACHE_DIR"):
                images.check_serving_artifacts("dsv41", "v0.5.22", "remnant")
        cache.write_bytes(b"damaged")
        with self.assertRaisesRegex(RuntimeError, "C2 artifact hash changed"):
            images.check_serving_artifacts("dsv41", "v0.5.22", "remnant")
        self.build["fp4_precompile_artifacts"] = {}
        self.receipt.write_text(json.dumps(self.build))
        with self.assertRaisesRegex(RuntimeError, "Missing CPU-precompiled V4.1 C2"):
            images.check_serving_artifacts("dsv41", "v0.5.22", "remnant")
        self.build["source_identities"]["flashmla"]["commit"] = "different"
        self.receipt.write_text(json.dumps(self.build))
        with self.assertRaisesRegex(RuntimeError, "source mismatch: flashmla"):
            images.check_serving_artifacts("dsv41", "v0.5.22", "remnant")

    def test_loaded_dispatch_uses_selected_cache_format(self):
        check = MagicMock(return_value=True)
        torch = SimpleNamespace(_C=SimpleNamespace(_dispatch_has_kernel_for_dispatch_key=check))
        verify = MagicMock()
        bindings = SimpleNamespace(verify_remnant_kernels=verify)
        with patch.dict(sys.modules, {
            "torch": torch, "sgl_kernel": SimpleNamespace(flashmla_ops=object()),
            "sgl_kernel.flash_mla": bindings,
        }):
            for version, mode in [("v0.5.18", "native"), ("v0.5.22", "baseline"), ("v0.5.18", "direct")]:
                check.reset_mock()
                images.check_loaded_serving_kernels(version, mode)
                expected = {"sgl_kernel::sparse_prefill_fwd", "sgl_kernel::sparse_decode_fwd"}
                if mode == "direct":
                    expected.add("sgl_kernel::remnant_sparse_decode_fwd")
                self.assertEqual({call.args for call in check.call_args_list}, {(name, "CUDA") for name in expected})
            check.return_value = False
            with self.assertRaisesRegex(RuntimeError, "missing its CUDA kernel"):
                images.check_loaded_serving_kernels("v0.5.22", "baseline")
            images.check_loaded_serving_kernels("v0.5.22", "remnant")
            verify.assert_called_once_with()

    def test_glm_consults_fork_validator_and_hashes_runtime_cache(self):
        cache = self.root / "device_kernel.cu"
        cache.write_bytes(b"source")
        cubin = self.root / "kernel.cubin"
        cubin.write_bytes(b"binary")
        source_digest = hashlib.sha256(b"source").hexdigest()
        binary_digest = hashlib.sha256(b"binary").hexdigest()
        compiled = {
            "schema_version": 2, "attention_scale": 0.0625,
            "tilelang": [], "tilelang_combines": [],
            "tilelang_producers": {str(k): source_digest for k in range(64, 449, 64)},
            "cache_files": {str(cache): source_digest, str(cubin): binary_digest},
        }
        geometries = [(h, i, 32) for h in (8, 16, 32, 64) for i in (1, 2, 33, 66)]
        for h, i, width in geometries + [(8, 17, 64), (16, 17, 64), (16, 9, 128)]:
            variant = dict(heads=h, inner=i, block_i=width, source_sha256=source_digest)
            compiled["tilelang_combines"].append(variant)
            for keep in [None, *range(64, 449, 64)] if width == 32 else [256]:
                compiled["tilelang"].append(dict(
                    **variant, packed=keep is not None, keep_count=keep,
                    cubin_path=str(cubin), cubin_sha256=binary_digest,
                ))
        profile = model_profile("glm53", "v0.5.22")
        self.build.update(
            model_family="glm53", model_config={"revision": profile.revision, "sha256": profile.config_sha256},
            glm_compile=compiled,
        )
        self.receipt.write_text(json.dumps(self.build))
        self.enterContext(patch.object(images, "SGLANG_ROOT", REPO / "third_party/sglang-v0.5.22"))
        images.check_serving_artifacts("glm53", "v0.5.22", "remnant")
        with patch.dict(os.environ, TILELANG_CACHE_DIR="/different/cache"):
            with self.assertRaisesRegex(RuntimeError, "outside TILELANG_CACHE_DIR"):
                images.check_serving_artifacts("glm53", "v0.5.22", "remnant")
        cubin.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "GLM TileLang artifact hash changed"):
            images.check_serving_artifacts("glm53", "v0.5.22", "remnant")
        compiled["tilelang"].pop(1)
        self.receipt.write_text(json.dumps(self.build))
        with self.assertRaisesRegex(RuntimeError, "partial variants are incomplete"):
            images.check_serving_artifacts("glm53", "v0.5.22", "remnant")
