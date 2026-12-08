from pathlib import Path
import subprocess

import pytest

from wiwo_ma.platform.config import ROOT


@pytest.fixture(autouse=True)
def research_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/research"))


def test_preserved_frozen_plan_only_accepts_known_plan_and_input_hashes(monkeypatch):
    import pnwo_dynamic_corpus as corpus

    runner = "scripts/research/pnwo_dynamic_corpus.py"
    scheduler = "scripts/research/nwt_production.py"
    preflight = {
        runner: "2e0b1c10d99da3a88521965600d90303b8af3a4394c6b19f76748a9e7b2f3f35",
        scheduler: "a399804f454379d13e2f76aba9e4e788a33dee1061d45239518b15308f5b3876",
        "scene": "frozen",
    }
    current = {**preflight, runner: "new-runner", scheduler: "new-scheduler"}
    monkeypatch.setattr(corpus, "source_hashes", lambda: current.copy())
    old_plan = "3b58a0afda9f538446e5df78cdf40700bac36684cbf81ba258d5fc6633308791"
    assert corpus.plan_sources_match(preflight, old_plan)
    assert corpus.plan_sources_match(current, "new-plan")
    assert not corpus.plan_sources_match(preflight, "modified-plan")
    current["scene"] = "changed"
    assert not corpus.plan_sources_match(preflight, old_plan)


def test_smoke_requires_both_physical_cases_and_current_runtime(monkeypatch, tmp_path):
    import nwt_acquisition_admission as admission

    init = {key: "expected-source" for key in admission.REQUIRED_SMOKE_SOURCES}
    admission.write_json(tmp_path / "run.json", {"sources": init})
    admission.write_json(
        tmp_path / "completed-states.json", [{"tag": "los"}, {"tag": "slab"}]
    )
    versions = {name: "test" for name in admission.SOFTWARE}
    monkeypatch.setattr(admission.metadata, "version", versions.__getitem__)
    audit = dict(
        host=admission.platform.node(),
        versions=versions,
        run_sha256="run",
        runtime_sha256="runtime",
        commit_sha256="commits",
        sdk_backend="cuda_ad_mono_polarized",
        gpu_selection="0",
        cases={
            name: {
                "comparison": {"V1_and_V3_smoke_operator": {"nmse": 0.0}},
                "CIR_to_CFR": {"nmse": 0.0},
            }
            for name in ("los", "slab")
        },
    )
    monkeypatch.setattr(admission, "audit_smoke", lambda _: audit)
    proof = admission.smoke_binding(tmp_path)
    assert proof["commit_sha256"] == "commits"
    audit["host"] = "other-host"
    with pytest.raises(ValueError, match="worker host"):
        admission.smoke_binding(tmp_path)
    admission.write_json(tmp_path / "completed-states.json", [{"tag": "los"}])
    with pytest.raises(ValueError, match="LOS and slab"):
        admission.smoke_binding(tmp_path)
    init.pop(admission.NATIVE_SOURCE)
    admission.write_json(tmp_path / "run.json", {"sources": init})
    with pytest.raises(ValueError, match="source and fixture bindings"):
        admission.smoke_binding(tmp_path)


def test_smoke_retry_and_verified_reuse(tmp_path, monkeypatch):
    import nwt_acquisition_admission as admission

    calls = []

    def worker(args, *, env, cwd, check):
        assert env["CUDA_VISIBLE_DEVICES"] == "0" and check and cwd == ROOT
        assert args[-3] == "smoke" and args[-1] == "180"
        run = Path(args[-2])
        run.mkdir(parents=True)
        calls.append(run)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(2, args)

    monkeypatch.setattr(admission.subprocess, "run", worker)
    revision = admission.sha_file(ROOT / admission.NATIVE_SOURCE)
    monkeypatch.setattr(
        admission,
        "smoke_binding",
        lambda folder: dict(directory=str(folder), native_rt_sha256=revision),
    )
    with pytest.raises(subprocess.CalledProcessError):
        admission.ensure_smoke(tmp_path, 0, 180)
    assert not (tmp_path / admission.SMOKE_POINTER).exists()
    bound = admission.ensure_smoke(tmp_path, 0, 180)
    assert admission.ensure_smoke(tmp_path, 0, 180) == bound
    assert len(calls) == 2 and calls[0].is_dir() and calls[0] != calls[1]


def test_lane_rejects_changed_smoke_or_source_after_assignment(tmp_path, monkeypatch):
    import nwt_acquisition_admission as admission

    sources = {"native_rt": "current-native", "runner": "current-runner"}
    binding = dict(
        directory=str(tmp_path / "smoke"),
        native_rt_sha256="current-native",
        run_sha256="valid",
    )
    monkeypatch.setattr(admission, "execution_sources", lambda _: sources.copy())
    monkeypatch.setattr(admission, "smoke_binding", lambda _: binding.copy())
    runner = tmp_path / "runner.py"
    identity = admission.bind_acquisition(
        tmp_path, "frozen-plan", Path(binding["directory"]), runner
    )
    assignment = dict(native_admission_sha256=identity)
    admission.verify_lane_admission(tmp_path, assignment, "frozen-plan", runner)
    assert (
        admission.bind_acquisition(
            tmp_path, "frozen-plan", Path(binding["directory"]), runner
        )
        == identity
    )
    binding["run_sha256"] = "changed"
    with pytest.raises(ValueError, match="different CUDA smoke"):
        admission.verify_lane_admission(tmp_path, assignment, "frozen-plan", runner)
    with pytest.raises(ValueError, match="already bound"):
        admission.bind_acquisition(
            tmp_path, "frozen-plan", Path(binding["directory"]), runner
        )
    sources["runner"] = "edited"
    with pytest.raises(ValueError, match="source or frozen plan"):
        admission.verify_lane_admission(tmp_path, assignment, "frozen-plan", runner)
