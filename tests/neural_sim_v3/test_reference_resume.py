from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wiwo_ma.platform.config import ROOT


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/research"))
    import nwt_reference_isolated

    return nwt_reference_isolated


def test_partition_comparison_preserves_coincident_multiplicity(runner, monkeypatch):
    key = (0, 0, 0, ((1, "wall", 10),))
    old = [
        (np.array([[0.0, 1.0, 2.0]]), complex(0.03, 0.01), 3e-8),
        (np.array([[0.0, 1.0, 2.0]]), complex(0.01, -0.02), 3.1e-8),
    ]
    monkeypatch.setattr(runner.native, "path_rows", lambda rows: {key: rows})
    h = np.array([[[[0.04 - 0.01j]]]], dtype=np.complex64)
    matched = runner.compare_partitions((h, old), (h, old[::-1]))
    assert matched["paired_rows"] == 2
    assert matched["repeated_identities"] == 1
    with pytest.raises(ValueError, match="multiplicity"):
        runner.compare_partitions((h, old), (h, old[:1]))
    with pytest.raises(ValueError, match="CIR geometry or coefficients"):
        runner.compare_partitions((h, old), (h, [old[0], old[0]]))


def test_only_2m_allocator_failure_enters_partition_handler(
    runner, tmp_path, monkeypatch
):
    driver = runner.Campaign(SimpleNamespace(verified_tx_split=True), tmp_path, {})
    key = Path("full64/train/train-000001/seed42_2000000rays/control")
    error = runner.IsolatedFailure(
        tmp_path,
        dict(error="Dr.Jit watermark cap", allocator_limited=True, phase="path_solver"),
    )

    def launch(*_):
        raise error

    monkeypatch.setattr(driver, "launch", launch)
    monkeypatch.setattr(
        driver, "partition_acquisition", lambda *_: "validated fallback"
    )
    with pytest.raises(runner.IsolatedFailure):
        driver.acquisition(key, None, {"rays": 1_000_000}, {})
    assert (
        driver.acquisition(key, None, {"rays": 2_000_000}, {}) == "validated fallback"
    )
    assert driver.manifest["four_source_2m_limited"]["key"] == key.as_posix()


def test_resume_reuses_completed_state_directory(runner, tmp_path, monkeypatch):
    a = Path("full64/train/train-000001/seed42_2000000rays/control")
    b = a.parent / "positive"
    group = object()
    monkeypatch.setattr(
        runner,
        "cases",
        lambda _: ((a, group, {}, "control"), (b, group, {}, "positive")),
    )
    monkeypatch.setattr(runner, "verify_commits", lambda *args: None)
    monkeypatch.setattr(runner, "native_config", lambda *args: {})
    driver = runner.Campaign(
        SimpleNamespace(),
        tmp_path,
        {
            "attempts": [],
            "solves": {a.as_posix(): {"historic": True}},
        },
    )
    (tmp_path / b).mkdir(parents=True)
    runner.write_json(tmp_path / b / "state-receipt.json", {"solve_wall_s": 2})

    def unexpected(*args):
        pytest.fail(f"already acquired state was scheduled: {args}")

    monkeypatch.setattr(driver, "acquisition", unexpected)
    driver.run([group])
    assert driver.manifest["status"] == "completed"
    assert driver.manifest["solves"][a.as_posix()] == {"historic": True}
    assert driver.manifest["solves"][b.as_posix()] == {"solve_wall_s": 2}
