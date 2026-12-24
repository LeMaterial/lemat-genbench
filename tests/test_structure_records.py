"""Per-structure records must stay aligned with the inputs, whatever drops out on the way."""

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import run_benchmarks  # noqa: E402
from run_benchmarks import (  # noqa: E402
    build_records,
    plain,
    save_live_records,
    save_structure_records,
)

from lemat_genbench.preprocess.base import BasePreprocessor  # noqa: E402


def crystal(element, **properties):
    structure = Structure(Lattice.cubic(4), [element, "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    structure.properties.update(properties)
    return structure


def family(**evaluators):
    results = {
        name: {"metric_results": {name: SimpleNamespace(**outcome)}} for name, outcome in evaluators.items()
    }
    return SimpleNamespace(evaluator_results=results)


def write_records(tmp_path):
    inputs = {f"{i:05d}.cif": crystal(element) for i, element in enumerate(("Na", "K", "Rb", "Cs", "Li"))}
    def checked(source, valid, **more):
        return crystal(
            inputs[source].species[0].symbol, original_source=source, overall_valid=valid, **more
        )
    relaxed = crystal("Li")
    validated = [
        checked("00000.cif", True),
        checked("00001.cif", False),
        checked("00003.cif", True),
        checked(
            "00004.cif",
            True,
            relaxed_structure_orb=relaxed,
            forces_orb=np.ones((2, 3)),
            e_above_hull_orb=np.float64("nan"),
            node_embeddings_orb=np.zeros((2, 8)),
            graph_embedding_orb=np.zeros(8),
        ),
    ]
    results = {
        "validity": family(overall=dict(individual_values=[1.0, 0.0, 1.0, 1.0])),
        "stability": family(
            stability=dict(individual_values=[{"value": -0.1, "std": 0.01}, {"value": 0.3, "std": 0.02}])
        ),
        "sun": family(sun=dict(individual_values=[1.0, float("nan")], sun_indices=[0], msun_indices=None, failed_indices=[1])),
        "diversity": family(size=dict(individual_values={"not": "per structure"})),
        "distribution": family(mmd=dict(individual_values=None)),
        "crashed": {"error": "boom"},
    }
    outcome = SimpleNamespace(failed_indices=[2], warnings=["could not check"], processed_structures=validated)
    steps = {"distribution": SimpleNamespace(failed_indices=[]), "multi_mlip": SimpleNamespace(failed_indices=[1])}
    target = tmp_path / "run.json"
    save_structure_records(
        target, inputs, {"00005.cif": "broken CIF"}, outcome, [validated[0], validated[3]], results, steps
    )
    with gzip.open(target.with_suffix(".structures.jsonl.gz"), "rt") as f:
        return [json.loads(line) for line in f], target


def test_every_input_gets_one_record_at_the_right_stage(tmp_path):
    records, _ = write_records(tmp_path)
    assert [r["source"] for r in records] == [f"{i:05d}.cif" for i in range(6)]
    assert [r["stage"] for r in records] == ["scored", "invalid", "validity_failed", "dropped", "scored", "unreadable"]
    assert records[2]["error"] == "could not check"
    assert records[3]["dropped_by"] == "multi_mlip"
    assert records[5] == {"source": "00005.cif", "stage": "unreadable", "error": "broken CIF"}


def test_metrics_land_on_the_structure_they_describe(tmp_path):
    records, _ = write_records(tmp_path)
    key = "stability.stability.stability"
    assert records[0]["metrics"][key]["value"] == -0.1
    assert records[4]["metrics"][key]["value"] == 0.3
    assert key not in records[1]["metrics"]
    assert [records[i]["metrics"]["validity.overall.overall"] for i in (0, 1, 3, 4)] == [1.0, 0.0, 1.0, 1.0]
    assert records[0]["metrics"]["sun.sun.sun.sun_indices"] == 1
    assert records[4]["metrics"]["sun.sun.sun.sun_indices"] == 0
    assert records[4]["metrics"]["sun.sun.sun"] is None
    assert "sun.sun.sun.msun_indices" not in records[0]["metrics"]
    assert not any(k.startswith("diversity") for k in records[0]["metrics"])


def test_mlip_outputs_are_kept_and_embeddings_go_to_their_own_file(tmp_path):
    records, target = write_records(tmp_path)
    properties = records[4]["properties"]
    assert properties["relaxed_structure_orb"] == plain(crystal("Li"))
    assert properties["forces_orb"] == [[1.0, 1.0, 1.0]] * 2
    assert properties["e_above_hull_orb"] is None
    assert not any("embedding" in key for key in properties)
    with np.load(target.with_suffix(".embeddings.npz")) as stored:
        assert sorted(stored) == ["00004.cif.graph_embedding_orb", "00004.cif.node_embeddings_orb"]
        assert stored["00004.cif.node_embeddings_orb"].shape == (2, 8)


def test_a_failure_writing_records_does_not_stop_the_run(tmp_path):
    outcome = SimpleNamespace(failed_indices=[], warnings=[], processed_structures=[])
    save_structure_records(tmp_path / "missing/run.json", {}, {}, outcome, [], {}, {})


def test_a_structure_advances_through_the_live_stages():
    inputs = {name: crystal(element) for name, element in (("a.cif", "Na"), ("b.cif", "K"), ("c.cif", "Rb"))}
    errors = {"d.cif": "broken CIF"}
    def build(*state):
        return build_records(inputs, errors, *state, finished=False)[0]
    def stages(*state):
        return [build(*state)[name]["stage"] for name in ("a.cif", "b.cif", "c.cif", "d.cif")]
    assert stages(None, [], {}, {}) == ["waiting", "waiting", "waiting", "unreadable"]

    checked = [
        crystal("Na", original_source="a.cif", overall_valid=True),
        crystal("K", original_source="b.cif", overall_valid=False),
        crystal("Rb", original_source="c.cif", overall_valid=True),
    ]
    outcome = SimpleNamespace(failed_indices=[], warnings=[], processed_structures=checked)
    validity = {"validity": family(overall=dict(individual_values=[1.0, 0.0, 1.0]))}
    assert stages(outcome, [], validity, {}) == ["valid", "invalid", "valid", "unreadable"]

    relaxed = crystal("Rb", original_source="c.cif", overall_valid=True, e_above_hull_mean=0.05)
    assert stages(outcome, [relaxed], validity, {}) == ["valid", "invalid", "relaxed", "unreadable"]
    assert build(outcome, [relaxed], validity, {})["c.cif"]["properties"]["e_above_hull_mean"] == 0.05

    novelty = {**validity, "novelty": family(novelty=dict(individual_values=[1.0]))}
    assert build(outcome, [relaxed], novelty, {})["c.cif"]["metrics"]["novelty.novelty.novelty"] == 1.0


def test_live_records_replace_the_file_whole_and_never_stop_the_run(tmp_path):
    inputs = {"a.cif": crystal("Na")}
    path = tmp_path / "live.jsonl.gz"
    save_live_records(path, inputs, {}, None, [], {}, {})
    with gzip.open(path, "rt") as f:
        assert [json.loads(line)["stage"] for line in f] == ["waiting"]
    assert [p.name for p in tmp_path.iterdir()] == ["live.jsonl.gz"]
    save_live_records(tmp_path / "missing/live.jsonl.gz", inputs, {}, None, [], {}, {})
    save_live_records(None, inputs, {}, None, [], {}, {})


@pytest.mark.parametrize("from_list", [False, True])
def test_cli_keeps_attempts_with_the_same_basename(tmp_path, monkeypatch, from_list):
    source_dir = tmp_path / "cifs"
    paths = []
    for subdir in ("first", "second", "third"):
        path = source_dir / subdir / "same.cif"
        path.parent.mkdir(parents=True)
        path.write_text(crystal("Li").to(fmt="cif") if subdir == "first" else "")
        paths.append(path)
    (source_dir / "metadata.json").write_text('{"tag": "generation settings"}')
    source = source_dir
    expected_labels = [f"{path.parent.name}/same.cif" for path in paths]
    if from_list:
        json_path = source_dir / "attempt.json"
        json_path.write_text(json.dumps(crystal("Na").as_dict()))
        source = tmp_path / "paths.txt"
        source.write_text("\n".join(map(str, [*paths, json_path])))
        expected_labels = ["1/same.cif", "2/same.cif", "3/same.cif", "4/attempt.json"]

    records_path = tmp_path / "live.jsonl.gz"
    monkeypatch.setattr(
        sys, "argv",
        ["run_benchmarks.py", "--cifs", str(source), "--config", "validity",
         "--name", "fixture", "--live-records", str(records_path)],
    )
    monkeypatch.setattr(run_benchmarks, "load_benchmark_config", lambda _: {})

    def stop_after_loading(*args):
        raise SystemExit("loaded attempts")

    monkeypatch.setattr(
        run_benchmarks, "run_validity_preprocessing_and_filtering", stop_after_loading
    )
    with pytest.raises(SystemExit, match="loaded attempts"):
        run_benchmarks.main()
    with gzip.open(records_path, "rt") as source:
        records = {record["source"]: record["stage"] for record in map(json.loads, source)}
    assert set(records) == set(expected_labels)
    assert sum(stage == "unreadable" for stage in records.values()) == 2
    if from_list:
        assert records["4/attempt.json"] == "waiting"


class RejectPotassium(BasePreprocessor):
    @staticmethod
    def process_structure(structure, **process_args):
        if structure.species[0].symbol == "K":
            raise ValueError("no potassium")
        return structure


def test_a_followed_preprocessor_reports_each_batch_in_input_order():
    preprocessor = RejectPotassium(n_jobs=2)
    preprocessor.batch_size = 2
    seen = []
    preprocessor.on_batch = lambda done: seen.append([s.species[0].symbol for s in done])
    result = preprocessor([crystal(element) for element in ("Na", "K", "Rb", "Cs", "Li")])
    assert seen == [["Na"], ["Na", "Rb", "Cs"], ["Na", "Rb", "Cs", "Li"]]
    assert result.failed_indices == [1]
