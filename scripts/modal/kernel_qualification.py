"""GLM evidence qualification policy, independent of Modal and build setup.

Author: Winston Cai.

Consumes canonical JSON/XML/log records using the current qualification format.
Missing or changed evidence fails closed.
"""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from scripts.modal.qualification import (check_sanitizer_report,
                                         read_pytest_report, validate_run_id,
                                         verify_sanitizer_artifacts)

GLM_QUALIFICATION_SCHEMA = "remnant-glm-qualification-v2"
GLM_DECODE_REQUIRED = {
    "test_packed_loader_bytes",
    "test_decode_partial_graph[8-1]",
    "test_decode_partial_graph[8-2]",
    "test_decode_partial_graph[16-1]",
    "test_decode_partial_graph[16-2]",
}


@dataclass(frozen=True)
class QualificationContext:
    """Explicit evidence inputs; no source checkout, image or GPU side effects."""

    results_root: Path
    manifest: dict
    runtime_hashes: dict[str, str]
    sanitizer_order: tuple[str, ...]


def qualification_run_ids(run_ids: str) -> list[str]:
    ids = run_ids.split(",")
    if not run_ids:
        raise ValueError("GLM timing requires explicit --qualification-runs IDs")
    for item in ids:
        validate_run_id(item)
    return ids


def qualify_glm_timing(
    run_ids: str,
    *,
    context: QualificationContext,
    allow_incomplete: bool = False,
    phase: str = "all",
) -> dict:
    """Accept per-tool evidence only with unchanged production code/toolchains.

    A prior overall failed run may supply a completed synccheck group; its
    failed or not-run groups cannot qualify. New partial-tool runs explicitly
    remain incomplete as full qualifications until merged here.
    """
    ids = qualification_run_ids(run_ids)
    if phase not in ("all", "decode", "upstream-decode"):
        raise ValueError("GLM qualification phase must be all, decode or upstream-decode")
    manifest = context.manifest
    current = context.runtime_hashes
    groups = {}
    for run_id in ids:
        root = context.results_root / "microbench" / run_id / "validation"
        result = json.loads((root / "result.json").read_text())
        old = json.loads((root / "build-manifest.json").read_text())
        if result.get("model_family") != "glm53":
            raise RuntimeError(f"Not GLM qualification: {run_id}")
        if (
            result.get("qualification_schema") != GLM_QUALIFICATION_SCHEMA
            or old.get("glm_compile", {}).get("schema_version") != 2
            or manifest.get("glm_compile", {}).get("schema_version") != 2
        ):
            raise RuntimeError(f"Unsupported GLM qualification schema: {run_id}")
        if result.get("runtime_hashes") != current:
            raise RuntimeError(f"GLM runtime hashes changed: {run_id}")
        # The upstream control changes only benchmark/baseline sources.
        if phase in ("decode", "upstream-decode") and (
            (phase == "decode" and old.get("sources") != manifest.get("sources"))
            or old["glm_compile"].get("cache_files")
            != manifest["glm_compile"].get("cache_files")
            or old.get("nvcc") != manifest.get("nvcc")
        ):
            raise RuntimeError(
                f"GLM focused fixture/binary/source identity changed: {run_id}"
            )
        for key in (
            "torch",
            "cuda",
            "cuda_python",
            "cuda_bindings",
            "tilelang",
            "binaries",
        ):
            if old.get(key) != manifest.get(key):
                raise RuntimeError(
                    f"GLM qualification dependency changed: {run_id}/{key}"
                )
        for key in ("tilelang", "tilelang_producers", "tilelang_combines", "attention_scale"):
            if old["glm_compile"][key] != manifest["glm_compile"][key]:
                raise RuntimeError(
                    f"GLM compiled variant identity changed: {run_id}/{key}"
                )
        if old["sanitizer"]["binary_sha256"] != manifest["sanitizer"]["binary_sha256"]:
            raise RuntimeError(f"GLM sanitizer identity changed: {run_id}")
        for tool, status in result.get("sanitizer_results", {}).items():
            if status.get("status") in {"not_run", "not_selected"}:
                continue
            log = (root / f"{tool}.log").read_text()
            if status.get("status") != "passed":
                # An intentional graceful checkpoint is not a passed run. Reuse
                # only its completed cases, independently bound to raw reports.
                note = root / f"{tool}-coverage-checkpoint.json"
                if not note.is_file():
                    continue
                check_glm_interrupted_checkpoint(
                    json.loads(note.read_text()), root, run_id, tool, log
                )
            verify_sanitizer_artifacts(root, tool, status)
            check_sanitizer_report(log, tool)
            if phase in ("decode", "upstream-decode") and result.get("sanitizer_scope") in ("glm-decode", "glm-merge"):
                audit = result.get("scope_audit", {})
                audit_log = (root / "scope-audit.log").read_text()
                if (
                    audit.get("status") != "passed"
                    or audit.get("filter") != "regex=glm_packed_(partial|bytes)"
                    or audit.get("log_sha256")
                    != hashlib.sha256(audit_log.encode()).hexdigest()
                    or audit.get("entrypoints")
                    != manifest["glm_compile"].get("scope_symbol_audit")
                ):
                    raise RuntimeError(
                        f"Focused instrumentation audit changed: {run_id}"
                    )
                check_sanitizer_report(audit_log, "racecheck")
                check_glm_scope_audit(audit_log, run_id)
            if phase in ("decode", "upstream-decode"):
                tests, _ = read_pytest_report(root / f"{tool}.xml")
                names = {x.attrib["name"] for x in tests}
                if (
                    not names
                    or not names <= (GLM_DECODE_REQUIRED | ({"test_prefill_partial_graph[64]", "test_prefill_partial_graph_h8"} if phase == "upstream-decode" else set()))
                    or len(names) != len(tests)
                    or any(
                        not x.get("classname", "").endswith(
                            "attention.unittests.test_glm5_remnant"
                        )
                        for x in tests
                    )
                    or any(
                        x.find(k) is not None
                        for x in tests
                        for k in ("failure", "error", "skipped")
                    )
                ):
                    raise RuntimeError(f"Incomplete focused cases: {run_id}/{tool}")
                for node in tests:
                    name = node.attrib["name"]
                    if name.startswith("test_decode_partial_graph["):
                        heads, inner = map(
                            int, name.split("[")[1].rstrip("]").split("-")
                        )
                        props = {
                            x.get("name"): x.get("value")
                            for x in node.findall("properties/property")
                        }
                        expected_geometry = dict(
                            heads=heads,
                            inner=inner,
                            banks=2,
                            queries=1,
                            tails=[0, 1, 2, 3],
                            nondefault_stream=True,
                            launched_partitions=1,
                            binary_partitions=66 // inner,
                        )
                        cubins = {
                            str(v["packed"]): v["cubin_sha256"]
                            for v in manifest["glm_compile"]["tilelang"]
                            if v["heads"] == heads and v["inner"] == inner and v.get("block_i", 32) == 32
                            and v.get("keep_count") == (256 if v["packed"] else None)
                        }
                        if json.loads(props.get("partial_cubins", "{}")) != cubins:
                            raise RuntimeError(
                                f"Focused production cubin changed: {run_id}/{name}"
                            )
                        if (
                            json.loads(props.get("decode_geometry", "{}"))
                            != expected_geometry
                        ):
                            raise RuntimeError(
                                f"Focused decode geometry changed: {run_id}/{name}"
                            )
            else:
                names = check_glm_sanitizer_cases(
                    ET.parse(root / f"{tool}.xml"),
                    run_id,
                    historical=False,
                    allow_partial=True,
                )
            group = groups.setdefault(tool, dict(cases=set(), runs=[]))
            group["cases"].update(names)
            group["runs"].append(
                dict(
                    run_id=run_id,
                    cases=sorted(names),
                    overall_run_status=result.get("status"),
                    tool_status=status.get("status"),
                    result_sha256=hashlib.sha256(
                        (root / "result.json").read_bytes()
                    ).hexdigest(),
                )
            )
    required = (
        GLM_DECODE_REQUIRED
        if phase in ("decode", "upstream-decode")
        else required_glm_sanitizer_cases(historical=False)
    )
    missing = {
        tool: sorted(required - groups.get(tool, {}).get("cases", set()))
        for tool in context.sanitizer_order
    }
    incomplete = any(missing.values())
    if incomplete and not allow_incomplete:
        raise RuntimeError(f"GLM timing blocked by missing sanitizer gates: {missing}")
    return dict(
        status="incomplete" if incomplete else "passed",
        missing=missing,
        tools={
            tool: dict(cases=sorted(group["cases"]), runs=group["runs"])
            for tool, group in groups.items()
        },
        runtime_hashes=current,
    )


def check_glm_scope_audit(log: str, identity: str) -> None:
    """Pinned tool trace proves helper warp and handoff CTA synchronization."""
    if (
        "glm_packed_bytes" not in log
        or not re.search(r"(?i)(warp|warpsync)", log)
        or not re.search(r"(?i)(block|cta|barrier)", log)
    ):
        raise RuntimeError(
            f"Missing positive TileLang synchronization trace: {identity}"
        )


def check_glm_interrupted_checkpoint(
    note: dict, root: Path, run_id: str, tool: str, log: str
) -> None:
    if (
        note.get("schema") != "remnant-glm-sanitizer-checkpoint-v1"
        or note.get("run_id") != run_id
        or note.get("tool") != tool
        or note.get("action") != "intentional SIGINT to owned pytest"
        or "KeyboardInterrupt" not in log
    ):
        raise RuntimeError(f"Invalid intentional sanitizer checkpoint: {run_id}/{tool}")
    for suffix in ("log", "xml"):
        actual = hashlib.sha256((root / f"{tool}.{suffix}").read_bytes()).hexdigest()
        if note.get(f"{suffix}_sha256") != actual:
            raise RuntimeError(
                f"Sanitizer checkpoint report changed: {run_id}/{tool}.{suffix}"
            )


def required_glm_sanitizer_cases(*, historical: bool) -> set[str]:
    required = {
        "test_producer_reconstruction",
        "test_native_fp8_conversion" if historical else "test_store_fp8_conversion",
        "test_allocator_accounting",
        "test_invalid_attention",
        "test_partial_outputs",
        "test_attention[3-8-8]",
        "test_changing_input_graph[adapter]",
        "test_changing_input_graph[direct]",
        "test_production_backend_constructor",
        "test_attention[0-1-64]",
        "test_pool_lifecycle",
    }
    if not historical:
        required -= {"test_changing_input_graph[adapter]", "test_changing_input_graph[direct]"}
        required |= {f"test_variable_count_attention[{n}]" for n in range(64, 449, 64)}
        required |= {
            "test_store_above_2gib", "test_changing_input_graph",
            "test_benchmark_sanitizer_bank_graph[8-2-2-33]",
            "test_benchmark_sanitizer_bank_graph[16-4-2-66]",
        }
    return required


def check_glm_sanitizer_cases(
    tree: ET.ElementTree, run_id: str, *, historical: bool, allow_partial: bool = False
) -> set[str]:
    required = required_glm_sanitizer_cases(historical=historical)
    nodes = list(tree.getroot().iter("testcase"))
    names = {
        node.get("name")
        for node in nodes
        if node.get("classname", "").endswith("attention.unittests.test_glm5_remnant")
    }
    suites = list(tree.getroot().iter("testsuite"))
    if (
        not names
        or not names <= required
        or (not allow_partial and not required <= names)
        or any(
            node.find(k) is not None
            for node in nodes
            for k in ("failure", "error", "skipped")
        )
        or any(
            int(x.get(k, 0)) for x in suites for k in ("errors", "failures", "skipped")
        )
        or sum(int(x.get("tests", 0)) for x in suites) != len(names)
    ):
        raise RuntimeError(
            f"Incomplete GLM sanitizer fixture: {run_id}; missing={sorted(required - names)}"
        )
    for node in nodes:
        if node.get("name", "").startswith("test_benchmark_sanitizer_bank_graph["):
            dimensions = tuple(
                map(int, node.get("name").split("[")[1].rstrip("]").split("-"))
            )
            properties = {
                x.get("name"): x.get("value")
                for x in node.findall("properties/property")
            }
            geometry = json.loads(properties.get("probe_geometry", "{}"))
            if (
                tuple(
                    geometry.get(k)
                    for k in ("heads", "banks", "queries", "forced_inner")
                )
                != dimensions
                or geometry.get("warmup_calls") != 1
                or geometry.get("measured_warmup_calls") != 10
                or geometry.get("actual_warmup_calls_per_mode") != dimensions[1]
            ):
                raise RuntimeError(
                f"Missing focused sanitizer geometry: {run_id}/{node.get('name')}"
                )
            check_glm_path_geometry(geometry, dimensions[0], dimensions[3], run_id)
    return names


def check_glm_path_geometry(geometry: dict, heads: int, inner: int, identity: str) -> None:
    """Bind a focused probe to the arguments observed at both factories."""
    expected = dict(
        heads=heads, tile_rows=32, inner_iter=inner, partial_groups=66 // inner
    )
    if geometry.get("path_geometry") != {"baseline": expected, "remnant": expected}:
        raise RuntimeError(f"GLM baseline/Remnant dispatch geometry changed: {identity}")


def check_glm_decode_bank_geometry(report: Path, identity: str) -> None:
    """Check the observed production dispatch for every decode graph probe."""
    tests, _ = read_pytest_report(report)
    expected = {f"test_decode_bank_graph[{h}-{i}]": (h, i)
                for h in (8, 16) for i in (1, 2)}
    tests = [x for x in tests if x.get("name", "").startswith("test_decode_bank_graph[")]
    if len(tests) != len(expected) or {x.get("name") for x in tests} != expected.keys():
        raise RuntimeError(f"Incomplete GLM decode bank geometry: {identity}")
    for node in tests:
        name = node.attrib["name"]
        heads, inner = expected[name]
        properties = {
            item.get("name"): item.get("value")
            for item in node.findall("properties/property")
        }
        geometry = json.loads(properties.get("decode_geometry", "{}"))
        check_glm_path_geometry(geometry, heads, inner, f"{identity}/{name}")
