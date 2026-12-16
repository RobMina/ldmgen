"""Nucleon recoils in the public HEPEVT and HepMC3 sinks; a BdNMC JAX port NCE_nucleon sample through them."""
from pathlib import Path

import numpy as np
import pytest

from ldmgen import EventRecord, Model, RunMeta, hepevt, hepmc3

HERE = Path(__file__).parent
M = {11: 0.0005109989461, 2212: 0.938272, 2112: 0.939565}
CHI = 0.005


def _record(pdgs, digits=None, seed=5):
    """One scatter per row with the given recoil PDGs. `digits`: round every momentum component and energy to this
    many decimals (values a %.8g text holds exactly)."""
    rng = np.random.default_rng(seed)
    n = len(pdgs)
    pdgs = np.asarray(pdgs, dtype=np.int32)
    q = lambda a: np.round(a, digits) if digits is not None else a  # noqa: E731
    p3 = q(rng.normal(0, 0.05, (n, 3)) + [0, 0, 0.3])
    mass = np.array([M[int(k)] for k in pdgs])
    out = np.column_stack([q(np.sqrt(mass ** 2 + (p3 ** 2).sum(1))), p3])
    chi_p3 = q(rng.normal(0, 0.1, (n, 3)) + [0, 0, 4.0])
    chi_out = np.column_stack([q(np.sqrt(CHI ** 2 + (chi_p3 ** 2).sum(1))), chi_p3])
    chi_in = chi_out + out
    chi_in[:, 0] = q(np.sqrt(CHI ** 2 + (chi_in[:, 1:] ** 2).sum(1)))
    run = RunMeta("toy", "0", Model("vector_portal", 1e-3, 0.5, CHI, 3 * CHI, "scalar"), 1e20, "scattered",
                  detector="test")
    w = q(rng.uniform(0.1, 2.0, n))
    vtx = np.column_stack([q(rng.uniform(-1, 1, (n, 2))), q(rng.uniform(490, 500, n)), np.zeros(n)])
    dm = {"event": np.arange(n), "p4": chi_in, "vertex": np.zeros((n, 4)), "parent_pdg": 111, "parent_kind": 1,
          "weight": w}
    sc = {"event": np.arange(n), "dm_index": np.arange(n), "vertex": vtx, "target_pdg": pdgs.copy(), "out_pdg": pdgs,
          "out_p4": out, "out_mass": mass, "chi_out_p4": chi_out, "weight": w}
    return EventRecord.build(run, dm, sc)


def read_hepevt(path):
    """Events of a HEPEVT text: list of particle rows (status, pdg, px, py, pz, E, m, t, x, y, z)."""
    lines = Path(path).read_text().split("\n")
    ev, i = [], 0
    while i < len(lines) and lines[i]:
        k = int(lines[i].split()[0])
        rows = []
        for ln in lines[i + 1:i + 1 + k]:
            f = ln.split()
            rows.append((int(f[0]), int(f[1]), *map(float, f[6:])))
        ev.append(rows)
        i += 1 + k
    return ev


def read_hepmc3(path):
    """(events, weights, run attributes) of the writer's Asciiv3 text: per event its P lines (pdg, px, py, pz, E,
    m, status) and its LdmHepMC.Weight."""
    events, weights, run = [], [], {}
    for ln in Path(path).read_text().splitlines():
        f = ln.split()
        if f[0] == "E":
            events.append([])
        elif f[0] == "P":
            events[-1].append((int(f[3]), *map(float, f[4:9]), int(f[9])))
        elif f[0] == "A" and f[2] == "LdmHepMC.Weight":
            weights.append(float(f[3].strip('"')))
        elif f[0] == "A" and f[1] == "0":
            run[f[2]] = ln.split('"')[1]
    return events, np.array(weights), run


def test_hepevt_writes_nucleons_exactly(tmp_path):
    pdgs = [11, 2212, 2112, 2212, 11, 2112]
    rec = _record(pdgs, digits=4)
    info = hepevt.write(rec, tmp_path / "e.hepevt")
    assert info["events"] == len(pdgs)
    ev = read_hepevt(tmp_path / "e.hepevt")
    assert len(ev) == len(pdgs)
    for i, rows in enumerate(ev):
        (s_in, pdg_in, *a), (s_out, pdg_out, *b), (s_chi, pdg_chi, *c) = rows
        assert (s_in, s_out, s_chi) == (4, 1, 2) and pdg_in == pdg_chi == hepevt.CHI_PDG_HEPEVT
        assert pdg_out == pdgs[i]
        out = rec.scatter["out_p4"][i]
        # px py pz E as written equal the record's (values within the text's 8 significant digits: exact)
        np.testing.assert_allclose(b[:4], [*out[1:], out[0]], rtol=1e-12, atol=0)
        assert b[4] == float(f"{M[pdgs[i]]:.8g}")              # the mass as the text holds it
        np.testing.assert_allclose(c[:4], [*rec.scatter["chi_out_p4"][i][1:], rec.scatter["chi_out_p4"][i][0]],
                                   rtol=1e-12, atol=0)
        np.testing.assert_allclose(b[6:9], rec.scatter["vertex"][i][:3] * 100.0, rtol=1e-12, atol=0)


def test_hepevt_full_precision_within_text_digits(tmp_path):
    rec = _record([2212, 2112, 11] * 5)
    hepevt.write(rec, tmp_path / "e.hepevt")
    for i, rows in enumerate(read_hepevt(tmp_path / "e.hepevt")):
        out = rec.scatter["out_p4"][i]
        np.testing.assert_allclose(rows[1][2:6], [*out[1:], out[0]], rtol=1e-7, atol=0)


def test_hepmc3_round_trip_exact(tmp_path):
    pdgs = [2212, 2112, 11, 2112, 2212]
    rec = _record(pdgs)
    info = hepmc3.write(rec, tmp_path / "e.hepmc3")
    events, w, run = read_hepmc3(tmp_path / "e.hepmc3")
    assert info["events"] == len(events) == rec.n_scatter
    for i, parts in enumerate(events):
        (pdg_in, *_), (pdg_out, *out), (pdg_chi, *chi) = parts
        assert pdg_out == pdgs[i] and pdg_in == pdg_chi == hepmc3.CHI_PDG
        o = rec.scatter["out_p4"][i]
        assert out[:4] == [*o[1:], o[0]]                          # repr floats: exact
        assert out[4] == M[pdgs[i]] and out[5] == 1
        np.testing.assert_allclose(out[:4], [*o[1:], o[0]], rtol=1e-12, atol=0)
    np.testing.assert_array_equal(w, rec.scatter["weight"])
    assert w.sum() == pytest.approx(rec.scatter["weight"].sum(), rel=1e-15)
    assert run["LdmHepMC.POT"] == "1e+20"


def test_hdf5_round_trip_keeps_nucleons(tmp_path):
    rec = _record([2212, 2112, 11])
    q = EventRecord.load(rec.save(tmp_path / "r.h5"))
    for k in ("target_pdg", "out_pdg", "out_p4", "out_mass", "weight"):
        np.testing.assert_array_equal(q.scatter[k], rec.scatter[k])


@pytest.mark.parametrize("sink", [hepevt.write, hepmc3.write])
def test_unknown_recoils_refused(tmp_path, sink):
    for out, target in ((1000060120, 1000060120), (22, 22), (2212, 11), (211, 2212)):
        rec = _record([2212, 11])
        rec.scatter["out_pdg"][0] = out
        rec.scatter["target_pdg"][0] = target
        with pytest.raises(NotImplementedError):
            sink(rec, tmp_path / "x.txt")


def test_electron_text_unchanged(tmp_path):
    """Electron rows are formatted as before (PDG 11, the row's out_mass)."""
    rec = _record([11, 11])
    hepevt.write(rec, tmp_path / "e.hepevt")
    lines = (tmp_path / "e.hepevt").read_text().splitlines()
    o, v = rec.scatter["out_p4"][0], rec.scatter["vertex"][0]
    e, px, py, pz = (float(a) for a in o)
    x, y, z, t = (float(a) for a in np.r_[v[:3] * 100.0, v[3] * 1e9])
    assert lines[2] == (f"1 11 0 0 0 0 {px:.8g} {py:.8g} {pz:.8g} {e:.8g} {M[11]:.8g} "
                        f"{t:.8g} {x:.8g} {y:.8g} {z:.8g}")


@pytest.mark.chain
def test_bdnmc_jax_nce_nucleon_sample(tmp_path):
    """A BdNMC JAX port NCE_nucleon run on the generic card: recoils labelled proton/neutron, and the record written
    and read back (HDF5, HEPEVT, HepMC3) with its row count and summed weight."""
    pytest.importorskip("bdnmc_jax")
    from bdnmc_jax import output, pipeline
    from ldmgen.adapters import bdnmc
    text = (HERE / "data" / "generic_mb_pi0_m005.dat").read_text().replace("signal_channel NCE_electron",
                                                                           "signal_channel NCE_nucleon")
    card = tmp_path / "card.dat"
    card.write_text(text)
    res = pipeline.events(card, 4 * (1 << 16), batch=4, weighted=True)
    rec = bdnmc.from_jax_result(res)
    n, wsum = rec.n_scatter, float(rec.scatter["weight"].sum())
    assert n > 0
    assert set(np.unique(rec.scatter["out_pdg"])) <= {2212, 2112}
    np.testing.assert_array_equal(rec.scatter["target_pdg"], rec.scatter["out_pdg"])
    np.testing.assert_array_equal(rec.scatter["out_mass"],
                                  np.where(rec.scatter["out_pdg"] == 2212, 0.938272, 0.939565))
    assert rec.scatter["target_pdg"] is not rec.scatter["out_pdg"]
    m, p3 = rec.scatter["out_mass"], rec.scatter["out_p4"][:, 1:]
    np.testing.assert_allclose(rec.scatter["out_p4"][:, 0], np.sqrt(m ** 2 + (p3 ** 2).sum(1)), rtol=1e-14, atol=0)
    h5 = tmp_path / "port.h5"
    output.write_hdf5(res, h5)
    via_h5 = bdnmc.from_jax_hdf5(h5)
    for k in ("target_pdg", "out_pdg", "out_p4", "weight"):
        np.testing.assert_array_equal(via_h5.scatter[k], rec.scatter[k])
    q = EventRecord.load(rec.save(tmp_path / "rec.h5"))
    assert q.n_scatter == n and float(q.scatter["weight"].sum()) == wsum
    np.testing.assert_array_equal(q.scatter["out_p4"], rec.scatter["out_p4"])
    order = np.argsort(rec.scatter["event"], kind="stable")   # the sinks write events in event-number order
    assert hepevt.write(q, tmp_path / "e.hepevt")["events"] == n
    ev = read_hepevt(tmp_path / "e.hepevt")
    assert len(ev) == n and [r[1][1] for r in ev] == list(map(int, rec.scatter["out_pdg"][order]))
    hepmc3.write(q, tmp_path / "e.hepmc3")
    events, w, _ = read_hepmc3(tmp_path / "e.hepmc3")
    assert sum(len(p) // 3 for p in events) == n
    assert w.sum() == pytest.approx(wsum, rel=1e-12)
    for i, parts in zip(order, (p for e in events for p in zip(e[0::3], e[1::3], e[2::3]))):
        o = rec.scatter["out_p4"][i]
        np.testing.assert_allclose(parts[1][1:5], [*o[1:], o[0]], rtol=1e-12, atol=0)
