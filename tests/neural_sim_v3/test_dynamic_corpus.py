from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
import pytest

from wiwo_ma.platform.config import ROOT, fingerprint, frequency_offsets, load
from wiwo_ma.platform.polarized_paths import reconstruct_cfr


@pytest.fixture(autouse=True)
def research_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/research"))


def test_timeline_requires_shadow_and_reflection_birth():
    from pnwo_dynamic_corpus import timed_events

    ticks = np.arange(100, 220, 10)
    blocked = (ticks >= 140) & (ticks <= 170)
    reflected = ticks >= 160
    steps = timed_events(ticks, blocked, reflected, 5)
    assert steps == [
        (100, "clear", False, False),
        (130, "pre_entry", False, False),
        (150, "deep_block", True, False),
        (160, "specular_birth", True, True),
        (170, "pre_exit", True, True),
        (180, "recovered", False, True),
    ]
    assert timed_events(ticks, blocked, np.ones_like(blocked), 5) is None


def test_whole_route_distribution_and_resume():
    from nwt_production import available_tasks, published
    from pnwo_dynamic_corpus import assign_routes

    tasks = [
        dict(scale="full64", item=dict(route_id=f"r{i}", id=f"r{i}-{j}", split="train"))
        for i in range(8)
        for j in range(6)
    ]
    lanes = assign_routes(tasks, {}, [0, 1, 2, 3])
    assert [len(items) for items in lanes.values()] == [12, 12, 12, 12]
    assert len({t["item"]["id"] for items in lanes.values() for t in items}) == 48
    assert Counter(t["item"]["route_id"] for t in lanes[2]) == {"r2": 6, "r6": 6}

    import nwt_production
    from pathlib import Path

    done = tasks[:2]
    root = Path("/tmp/fake-dynamic-archive")
    expected = {published(root, t) for t in done}
    proof = dict(states=3)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            nwt_production,
            "verify_published",
            lambda path, task, deep=False: proof if path in expected else None,
        )
        pending, found = available_tasks(root, dict(tasks=tasks), deep=True)
    assert pending == tasks[2:]
    assert found == [proof, proof]
    recovery = assign_routes(pending, {}, [0, 1, 2, 3])
    assert not any(t in done for items in recovery.values() for t in items)


def test_unknown_support_is_neither_negative_nor_birth():
    import pnwo_dynamic_labels as label

    assert label.classify(None, (), None, None, None) == (label.NEGATIVE, 0)
    assert label.classify(None, (), {}, None, None) == (label.UNKNOWN, 0)
    assert label.classify(None, ((),), None, None, None) == (label.UNKNOWN, 0)
    assert label.transition(label.UNKNOWN, label.POSITIVE) == "unresolved"
    assert label.transition(label.NEGATIVE, label.POSITIVE) == "certified_birth"
    assert label.transition(label.POSITIVE, label.NEGATIVE) == "certified_death"


def test_dynamic_publication_all_three_cir_and_restore(tmp_path, monkeypatch):
    import nwt_group_store as store
    from nwt_production import available_tasks, published

    cfg = load(ROOT / "configs/platform/town02_strict_itu_64tx_40ue.json")
    cfg["rt"].update(
        samples_per_src=100_000,
        tx_device_chunk=4,
        seed=42,
        max_depth=3,
        los=True,
        specular_reflection=True,
        diffuse_reflection=False,
        refraction=False,
        diffraction=False,
        edge_diffraction=False,
        synthetic_array=False,
    )
    cfg["radio"].update(
        carrier_hz=2.8e9,
        num_subcarriers=64,
        subcarrier_spacing_hz=30_000,
        tx_pattern="tr38901",
        rx_pattern="iso",
        tx_polarization="V",
        rx_polarization="V",
    )
    task = dict(
        scale="full64",
        plan_sha256="fixture",
        item=dict(
            id="route-00-frame-00",
            split="train",
            tick=50,
            pair_members=["control", "joint", "opposite"],
            capture_policy="all",
        ),
    )

    def state(direction):
        return dict(
            configuration_sha256=fingerprint(cfg),
            timestamp=0.5,
            rx_port_positions=np.ones((40, 3), np.float32),
            tx_port_positions=np.full((64, 3), direction, np.float32),
            rx_port_map=[],
            rx_port_orientations_rad=[],
            actors=[{"id": "fixture"}],
        )

    class Engine:
        actors = {}
        config = None

        def solve(self, physical):
            tables = []
            for first in range(0, 64, 4):
                table = dict(
                    user=np.array([0]),
                    rx_element=np.array([0]),
                    tx_port=np.array([first]),
                    coefficient=np.array([1e-4 + 2e-5j], np.complex64),
                    delay_s=np.array([0.8e-8]),
                    vertices=np.zeros((1, 3, 3)),
                    interaction_types=np.zeros((1, 3), int),
                    object_ids=np.zeros((1, 3), int),
                    primitive_ids=np.zeros((1, 3), int),
                    object_map_json=np.array(json.dumps({})),
                    source_positions=physical["tx_port_positions"][[first]],
                    target_positions=physical["rx_port_positions"][[0]],
                )
                self.complete_path_sink(first, table)
                tables.append(table)
            return dict(
                H=reconstruct_cfr(tables, cfg).astype(np.complex64),
                frequency_offsets_hz=frequency_offsets(cfg),
                rx_valid=np.ones((40, 1), bool),
                solver_wall_seconds=0.01,
                geometry_update_seconds=0.01,
                batches=16,
                allocator_peak_bytes=1,
                scene_hash="fixture-scene",
            )

    states = {
        tag: (state(i), [], 0.1) for i, tag in enumerate(task["item"]["pair_members"])
    }
    monkeypatch.setattr(
        store, "expand_parts", lambda physical, vehicle, actors: physical.copy()
    )
    plan = dict(tasks=[task])
    stage = tmp_path / "aborted"
    stage.mkdir()
    with pytest.raises(TimeoutError):
        store.write_group(
            stage,
            task,
            cfg,
            states,
            Engine(),
            SimpleNamespace(),
            0,
            lambda: (_ for _ in ()).throw(TimeoutError("cap")),
        )
    assert available_tasks(tmp_path, plan) == ([task], [])
    assert not (stage / "receipt.json").exists()
    stage = tmp_path / "complete"
    stage.mkdir()
    proof = store.write_group(
        stage, task, cfg, states, Engine(), SimpleNamespace(), 1, lambda: None
    )
    folder = published(tmp_path, task)
    folder.parent.mkdir(parents=True)
    stage.rename(folder)
    assert proof["states"] == proof["path_labeled_states"] == 3
    assert available_tasks(tmp_path, plan, deep=True) == ([], [proof])
    merged = store.merge_fold(tmp_path, tmp_path / "merged" / "train", [task])
    assert merged["path_labeled_states"] == 3
    assert store.merge_fold(tmp_path, tmp_path / "merged" / "train", [task]) == merged
