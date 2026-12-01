"""Offline contracts for all four serving commands. Author: Winston Cai."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from scripts.modal import serve, serving_evals, serving_images, serving_runtime
from scripts.model_profiles import model_profile


REPO = Path(__file__).resolve().parents[2]


class ServingCommands(unittest.TestCase):
    def test_bad_requests_stop_before_app_or_lock(self):
        for argv in (
            ["serve_model", "--model", "unknown"],
            ["serve_model", "--model", "glm53", "--integration", "v0.5.18"],
            ["serve_model", "--integration", "v0.5.22", "--cache-format", "native"],
            ["serve_model", "--sglang-args=--port 123"],
            ["serve_model", "--timeout-minutes", "0"],
            ["longswe_replay", "--c-low", "47", "--c-high", "49"],
            ["longswe_replay", "--duration-s", "900", "--timeout-minutes", "15"],
            ["longswe_replay", "--duration-s", "1", "--timeout-minutes", "1"],
        ):
            with self.subTest(argv=argv), patch.object(serve, "_submit") as submit, patch("scripts.build_lock.acquire") as lock:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    serve.main(argv)
                submit.assert_not_called()
                lock.assert_not_called()

    def test_four_commands_select_pinned_model_and_only_requested_resources(self):
        expected_gpu = {"dsv4": "H100!:4", "dsv41": "H200!:4", "glm53": "H100!:8"}
        for model, gpu in expected_gpu.items():
            for cmd in ("download_model", "serve_model", "longbenchv2", "longswe_replay"):
                with self.subTest(model=model, cmd=cmd), ExitStack() as stack:
                    sdk = MagicMock()
                    stack.enter_context(patch.dict(sys.modules, modal=sdk))
                    recipe = stack.enter_context(patch.object(serving_images, "server_image"))
                    download_image = stack.enter_context(patch.object(serving_images, "download_image"))
                    pins = stack.enter_context(patch.object(serve, "check_sources"))
                    stack.enter_context(patch.dict(os.environ, {"REMNANT_INTEGRATION": "v0.5.22", "REMNANT_MODEL_FAMILY": "ignored"}))
                    stack.enter_context(redirect_stdout(io.StringIO()))
                    app = sdk.App.return_value
                    functions, calls = {}, []
                    def register(**options):
                        def decorate(fn):
                            functions[fn.__name__] = options
                            worker = MagicMock()
                            worker.remote.side_effect = lambda *args: calls.append(fn.__name__) or {}
                            worker.remote_gen.side_effect = lambda *args: calls.append(fn.__name__) or iter([{}])
                            return worker
                        return decorate
                    app.function.side_effect = register
                    volumes = {}
                    def volume(name, **kwargs):
                        return volumes.setdefault(name, MagicMock(name=name))
                    sdk.Volume.from_name.side_effect = volume

                    request = serve.parse_args([cmd, "--model", model])
                    serve._submit(request, REPO)
                    selected = model_profile(model, "v0.5.22")
                    self.assertEqual(request.checkpoint.name, selected.directory)
                    self.assertIn(selected.volume, volumes)
                    if cmd == "download_model":
                        pins.assert_not_called()
                        recipe.assert_not_called()
                        download_image.assert_called_once_with(REPO)
                        self.assertEqual(set(volumes), {selected.volume})
                        self.assertEqual(calls, ["_download"])
                        self.assertNotIn("gpu", functions["_download"])
                        continue
                    self.assertEqual(request.cache_format, "baseline")
                    self.assertEqual(calls, ["_prepare", "_run_model"])
                    self.assertNotIn("gpu", functions["_prepare"])
                    self.assertEqual(functions["_run_model"]["gpu"], gpu)
                    self.assertIs(functions["_run_model"]["volumes"]["/models"], volumes[selected.volume].read_only())
                    self.assertEqual("/lswb" in functions["_prepare"]["volumes"], cmd == "longswe_replay")
                    self.assertEqual("/lswb" in functions["_run_model"]["volumes"], cmd == "longswe_replay")
                    self.assertEqual(recipe.call_args.args[-1], model)
                    self.assertEqual(recipe.return_value.add_local_file.return_value.run_commands.called, cmd == "longbenchv2")
                    download_image.assert_not_called()

    def test_sdk_accepts_worker_registration_without_running_app(self):
        try:
            import modal
        except ImportError:
            self.skipTest("Modal SDK is not installed")
        # Stop after the real SDK has validated the callable, mounts and GPU spec.
        class Registered(Exception):
            pass

        with patch.object(modal.App, "run", side_effect=Registered), patch.object(
            serving_images, "server_image", return_value=modal.Image.debian_slim()
        ), patch.object(serve, "check_sources"):
            for cmd in ("download_model", "serve_model", "longbenchv2", "longswe_replay"):
                with self.subTest(cmd=cmd), self.assertRaises(Registered):
                    serve._submit(serve.Request(cmd, "dsv41", "v0.5.22", "baseline"), REPO)

    def test_failed_cpu_preflight_never_invokes_gpu(self):
        sdk = MagicMock()
        with patch.dict(sys.modules, modal=sdk), patch.object(serving_images, "server_image"), patch.object(serve, "check_sources"):
            cpu, gpu = Mock(), Mock()
            cpu.remote.side_effect = RuntimeError("incomplete checkpoint")
            sdk.App.return_value.function.side_effect = [lambda fn: cpu, lambda fn: gpu]
            with self.assertRaisesRegex(RuntimeError, "incomplete checkpoint"):
                serve._submit(serve.Request("serve_model", "dsv4", "v0.5.22", "baseline"), REPO)
            gpu.remote_gen.assert_not_called()

    def test_download_checks_selected_revision_before_committing(self):
        hub = Mock()
        volume = Mock()
        req = serve.Request("download_model", "glm53", "v0.5.22")
        profile = model_profile(req.model, req.integration)
        with patch.dict(sys.modules, huggingface_hub=hub), patch.object(serve, "check_model_cache") as verify:
            verify.side_effect = RuntimeError("revision mismatch")
            with self.assertRaisesRegex(RuntimeError, "revision mismatch"):
                serve._download(req, volume)
            volume.commit.assert_not_called()
            verify.side_effect = None
            verify.return_value = {"revision": profile.revision}
            self.assertEqual(serve._download(req, volume)["revision"], profile.revision)
            self.assertEqual(hub.snapshot_download.call_args.kwargs["repo_id"], profile.repository)
            self.assertEqual(hub.snapshot_download.call_args.kwargs["revision"], profile.revision)
            self.assertEqual(hub.snapshot_download.call_args.kwargs["local_dir"], str(req.checkpoint))
            verify.assert_called_with(profile, req.checkpoint)
            volume.commit.assert_called_once()

    def test_cpu_preflight_checks_selected_tokenizer_or_replay(self):
        for command in ("serve_model", "longbenchv2", "longswe_replay"):
            request = serve.Request(command, "glm53", "v0.5.22", "remnant")
            volume = Mock()
            with self.subTest(command=command), patch.object(serving_images, "REMOTE_REPO", REPO), patch.object(
                serve, "check_model_cache"
            ) as checkpoint, patch.object(serving_evals, "prepare_replay") as replay, patch.object(
                serve.subprocess, "run"
            ) as run:
                serve._prepare(request, volume)
                checkpoint.assert_called_once_with(model_profile("glm53", "v0.5.22"), request.checkpoint)
                argv = run.call_args_list[0].args[0]
                self.assertIn("check_serving_artifacts", argv[2])
                self.assertEqual(argv[3:], ["glm53", "v0.5.22", "remnant"])
                if command == "longbenchv2":
                    self.assertEqual(run.call_count, 2)
                    self.assertEqual(run.call_args.args[0][0], "/opt/remnant-longbench/bin/python")
                    self.assertEqual(run.call_args.args[0][-1], str(request.checkpoint))
                else:
                    self.assertEqual(run.call_count, 1)
                self.assertEqual(replay.called, command == "longswe_replay")
                self.assertEqual(volume.commit.called, command == "longswe_replay")

    def test_worker_readiness_credentials_eval_routing_and_cleanup(self):
        for cmd in ("serve_model", "longbenchv2", "longswe_replay"):
            with self.subTest(cmd=cmd), ExitStack() as stack:
                sdk = MagicMock()
                sdk.forward.return_value = nullcontext(SimpleNamespace(url="https://example.invalid"))
                stack.enter_context(patch.dict(sys.modules, modal=sdk))
                stack.enter_context(patch.dict(os.environ, {"REMNANT_SOURCE_IDENTITIES": "{}"}))
                root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                stack.enter_context(patch.object(serve, "RESULTS_ROOT", root))
                stack.enter_context(patch.object(serving_images, "REMOTE_REPO", REPO))
                stack.enter_context(patch.object(serve, "_check_runtime"))
                start = stack.enter_context(patch.object(serving_runtime, "running_server", return_value=nullcontext(Mock())))
                wait = stack.enter_context(patch.object(serving_runtime, "wait_for_server"))
                lb = stack.enter_context(patch.object(serving_evals, "run_longbenchv2"))
                swe = stack.enter_context(patch.object(serving_evals, "run_longswe_replay"))
                volume = Mock()
                req = serve.Request(cmd, "dsv41", "v0.5.22", "remnant")
                worker = serve._run_model(req, volume)
                if cmd == "serve_model":
                    ready = next(worker)
                    self.assertEqual(ready["base_url"], "https://example.invalid/v1")
                    self.assertEqual(ready["model"], "deepseek-v4-1-flash")
                    self.assertEqual(start.call_args.kwargs["extra_args"], ("--api-key", ready["api_key"]))
                    self.assertGreater(len(ready["api_key"]), 30)
                    raw_log = start.call_args.args[1]
                    raw_log.write_text(f"args --api-key={ready['api_key']}\nready\n")
                    self.assertFalse(raw_log.is_relative_to(root))
                    wait.assert_not_called()
                result, = worker
                out = root / result["directory"]
                self.assertEqual(json.loads((out / "request.json").read_text())["model"], req.model)
                volume.commit.assert_called_once()
                self.assertEqual(start.call_args.kwargs["host"], "0.0.0.0" if cmd == "serve_model" else "127.0.0.1")
                if cmd == "serve_model":
                    self.assertEqual((out / "server.log").read_text(), "args --api-key=[redacted]\nready\n")
                self.assertEqual(lb.called, cmd == "longbenchv2")
                self.assertEqual(swe.called, cmd == "longswe_replay")
                self.assertEqual(wait.called, cmd == "serve_model")
                self.assertEqual(sdk.forward.called, cmd == "serve_model")
                if cmd == "longswe_replay":
                    self.assertEqual(swe.call_args.args[1]["MAX_RUN"], "48")
                    self.assertEqual(swe.call_args.kwargs["commit_results"], volume.commit)

    def test_eval_failure_persists_server_log_and_releases_run_lock(self):
        volume = Mock()
        req = serve.Request("longbenchv2", "dsv4", "v0.5.22", "baseline")
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, modal=MagicMock()))
            stack.enter_context(patch.dict(os.environ, {"REMNANT_SOURCE_IDENTITIES": "{}"}))
            stack.enter_context(patch.object(serve, "RESULTS_ROOT", Path(stack.enter_context(tempfile.TemporaryDirectory()))))
            stack.enter_context(patch.object(serving_images, "REMOTE_REPO", REPO))
            stack.enter_context(patch.object(serve, "_check_runtime"))
            server = stack.enter_context(patch.object(serving_runtime, "running_server"))
            stack.enter_context(patch.object(serving_evals, "run_longbenchv2", side_effect=RuntimeError("scorer failed")))
            stack.enter_context(patch.object(serve, "_submit", side_effect=lambda *_: list(serve._run_model(req, volume))))
            stack.enter_context(patch("scripts.build_lock.acquire"))
            release = stack.enter_context(patch("scripts.build_lock.release"))
            with self.assertRaisesRegex(RuntimeError, "scorer failed"):
                serve.main(["longbenchv2"])
            server.return_value.__exit__.assert_called_once()
            volume.commit.assert_called_once()
            release.assert_called_once_with(REPO)
