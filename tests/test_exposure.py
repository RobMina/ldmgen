"""RunMeta.exposure: POT runs keep schema ldmgen/1 byte for byte; other units write ldmgen/1.1; the reader takes both."""
import json

import h5py
import numpy as np
import pytest

from ldmgen import SCHEMA, SCHEMA_1_1, EventRecord, Model, RunMeta, compare, hepmc3
from ldmgen.record import EXPOSURE_UNITS

# RunMeta's fields as of ldmgen 0.1.1 (b2098f1): a POT run's `run` JSON must have exactly these keys
LEGACY_RUN_KEYS = {"generator", "generator_version", "model", "pot", "dm_sample", "production", "detector",
                   "image_sha256", "beam", "source", "card", "summary", "notes", "production_offset_m", "created",
                   "ldmgen_version"}


def _run(**kw):
    base = dict(generator="toy", generator_version="0", model=Model("vector_portal", 1e-3, 0.5, 0.01, 0.03, "scalar"),
                pot=2e20, dm_sample="scattered", detector="test", beam={"origin": "numi-target-centre"})
    return RunMeta(**(base | kw))


def _rec(run, n=20, seed=3):
    rng = np.random.default_rng(seed)
    e = rng.uniform(1, 50, n)
    p4 = np.column_stack([e, 0.01 * e, -0.02 * e, np.sqrt(e ** 2 - 5e-4 * e ** 2 - 1e-4)])
    w = rng.uniform(0.5, 2.0, n)
    dm = {"event": np.arange(n), "p4": p4, "vertex": np.zeros((n, 4)), "parent_pdg": 111, "parent_kind": 1,
          "weight": w}
    el = p4 * 0.25
    el[:, 0] = np.sqrt((el[:, 1:] ** 2).sum(1) + 0.000511 ** 2)
    sc = {"event": np.arange(n), "dm_index": np.arange(n), "vertex": np.column_stack([np.zeros((n, 2)),
          rng.uniform(620, 630, n), np.full(n, 2e-6)]), "out_p4": el, "out_mass": 0.000511,
          "chi_out_p4": p4 - el, "weight": w}
    return EventRecord.build(run, dm, sc)


def test_units():
    assert EXPOSURE_UNITS == ("POT", "fb-1")


# b2098f1's dataset descriptions (written as attributes): POT records must keep them
LEGACY_WEIGHT_DESCRIPTIONS = {
    "dm": "number of such DM per RunMeta.pot POT (meaning set by RunMeta.dm_sample)",
    "scatter": "expected signal events per RunMeta.pot POT",
}


def test_pot_run_keeps_ldmgen_1(tmp_path):
    rec = _rec(_run())
    assert rec.run.exposure == {"value": 2e20, "unit": "POT"}
    assert set(json.loads(rec.run.to_json())) == LEGACY_RUN_KEYS
    p = rec.save(tmp_path / "pot.h5")
    with h5py.File(p) as f:
        assert f.attrs["schema"] == SCHEMA == "ldmgen/1"
        assert set(json.loads(f.attrs["run"])) == LEGACY_RUN_KEYS
        assert set(f.attrs) == {"schema", "run", "generator"} and set(f) == {"dm", "scatter"}
        for g, text in LEGACY_WEIGHT_DESCRIPTIONS.items():
            assert f[g]["weight"].attrs["description"] == text
            assert set(f[g].attrs) == {"n"}
    q = EventRecord.load(p)
    assert q.run == rec.run and q.run.exposure == {"value": 2e20, "unit": "POT"}
    assert q.yield_per_pot() == q.yield_per_exposure()
    assert q.yield_per_pot()[0] == pytest.approx(rec.scatter["weight"].sum() / 2e20, rel=1e-15)


def test_legacy_ldmgen_1_file_reads_identically(tmp_path):
    """A file as ldmgen 0.1.1 wrote it (no exposure anywhere) reads with exposure (pot, POT) and its tables and run
    unchanged."""
    rec = _rec(_run())
    legacy = json.loads(rec.run.to_json())
    legacy["ldmgen_version"] = "0.1.1"
    p = tmp_path / "legacy.h5"
    with h5py.File(p, "w") as f:
        f.attrs["schema"] = "ldmgen/1"
        f.attrs["run"] = json.dumps(legacy, sort_keys=True)
        f.attrs["generator"] = "toy"
        for g, table in (("dm", rec.dm), ("scatter", rec.scatter)):
            grp = f.create_group(g)
            grp.attrs["n"] = len(table["event"])
            for k, v in table.items():
                grp.create_dataset(k, data=v)
    q = EventRecord.load(p)
    assert q.run.exposure == {"value": 2e20, "unit": "POT"} and q.run.pot == 2e20
    assert json.loads(q.run.to_json()) == legacy
    for t in ("dm", "scatter"):
        for k, v in getattr(rec, t).items():
            np.testing.assert_array_equal(getattr(q, t)[k], v)


def test_fb_run_writes_ldmgen_1_1(tmp_path):
    run = _run(pot=None, exposure={"value": 3000.0, "unit": "fb-1"}, detector="fpf-flare10",
               beam={"origin": "atlas-ip"})
    rec = _rec(run)
    p = rec.save(tmp_path / "fb.h5")
    with h5py.File(p) as f:
        assert f.attrs["schema"] == SCHEMA_1_1 == "ldmgen/1.1"
        d = json.loads(f.attrs["run"])
        assert d["pot"] is None and d["exposure"] == {"value": 3000.0, "unit": "fb-1"}
    q = EventRecord.load(p)
    assert q.run == rec.run and q.run.schema == SCHEMA_1_1
    assert q.yield_per_exposure()[0] == pytest.approx(rec.scatter["weight"].sum() / 3000.0, rel=1e-15)
    with pytest.raises(ValueError, match="yield_per_exposure"):
        q.yield_per_pot()


def test_reader_refusals(tmp_path):
    rec = _rec(_run(pot=None, exposure={"value": 150.0, "unit": "fb-1"}))
    p = rec.save(tmp_path / "fb.h5")
    with h5py.File(p, "a") as f:
        f.attrs["schema"] = "ldmgen/1"          # an ldmgen/1 file cannot hold an fb-1 exposure
    with pytest.raises(ValueError, match="exposure"):
        EventRecord.load(p)
    with h5py.File(p, "a") as f:
        f.attrs["schema"] = "ldmgen/2"
    with pytest.raises(ValueError, match="schema"):
        EventRecord.load(p)


def test_construction_checks_and_sync():
    with pytest.raises(ValueError):
        _run(exposure={"value": 1.0, "unit": "barn"})
    assert _run(pot=1e20, exposure={"value": 2e20, "unit": "POT"}).exposure == {"value": 1e20, "unit": "POT"}
    import dataclasses
    r0 = _run()
    r1 = dataclasses.replace(r0, pot=4e20)                             # pot wins over the carried exposure
    assert r1.pot == 4e20 and r1.exposure == {"value": 4e20, "unit": "POT"}
    with pytest.raises(ValueError):
        _run(pot=1e20, exposure={"value": 10.0, "unit": "fb-1"})      # pot must be None
    with pytest.raises(ValueError):
        _run(exposure={"value": 1.0})
    r = _run(pot=None, exposure={"value": 5e19, "unit": "POT"})
    assert r.pot == 5e19
    r.pot = 7e19                                                       # adapters set pot after construction
    assert r.exposure == {"value": 7e19, "unit": "POT"}
    r.exposure = {"value": 300, "unit": "fb-1"}
    assert r.pot is None and r.schema == SCHEMA_1_1
    r.exposure = {"value": 1e18, "unit": "POT"}
    assert r.pot == 1e18 and r.schema == SCHEMA
    rec = _rec(_run())
    rec.run.exposure = {"value": -1.0, "unit": "fb-1"}
    with pytest.raises(ValueError):
        rec.validate()


def test_compare_and_hepmc3_follow_the_unit(tmp_path):
    a = _rec(_run())
    b = _rec(_run(pot=None, exposure={"value": 3000.0, "unit": "fb-1"}))
    with pytest.raises(ValueError, match="units"):
        compare.compare([a, b])
    res = compare.compare([b, _rec(_run(pot=None, exposure={"value": 1500.0, "unit": "fb-1"}))])
    assert res["inputs"][1]["yields"]["signal_per_pot"] == pytest.approx(2 * res["inputs"][0]["yields"]["signal_per_pot"])
    hepmc3.write(b, tmp_path / "b.hepmc3")
    text = (tmp_path / "b.hepmc3").read_text()
    assert 'LdmHepMC.Exposure.Unit "fb-1"' in text and "LdmHepMC.POT" not in text
    assert 'LdmHepMC.Schema "ldmgen/1.1"' in text
    hepmc3.write(a, tmp_path / "a.hepmc3")
    text = (tmp_path / "a.hepmc3").read_text()
    assert 'LdmHepMC.POT "2e+20"' in text and "Exposure" not in text and 'LdmHepMC.Schema "ldmgen/1"' in text
