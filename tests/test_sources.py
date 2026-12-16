"""ProductionSource: the BdNMC particle_list and weighted-row adapters."""
import numpy as np
import pytest

from ldmgen.sources import (BDNMC_MESON_MASS, BdNMCParticleList, ProductionSource, WeightedRows, card_channels,
                            check_rows, parse_particle_list)

LIST = """# px py pz E x y z t
0.1 0.0 2.0 2.0050 0.01 -0.02 1.5 1e-9
0.0 0.2 3.0 3.0100 0.0 0.0 0.5
-0.1 0.1 1.0 1.0200
"""


def test_weighted_rows():
    n = 4
    src = WeightedRows(pdg=np.full(n, 221), p4=np.tile([3.0, 0.1, 0.0, 2.9], (n, 1)), vertex=np.zeros((n, 4)),
                       weight=np.arange(1.0, n + 1), exposure_={"value": 300, "unit": "fb-1"})
    assert isinstance(src, ProductionSource)
    r = src.rows()
    assert r["pdg"].dtype == np.int64 and r["p4"].shape == (n, 4) and r["weight"].sum() == 10.0
    assert src.exposure() == {"value": 300.0, "unit": "fb-1"}
    r["weight"][0] = 99.0
    assert src.rows()["weight"][0] == 1.0                       # rows() hands out copies
    with pytest.raises(ValueError):
        WeightedRows(np.zeros(2), np.zeros((2, 4)), np.zeros((2, 4)), np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        WeightedRows(np.zeros(2), np.zeros((2, 3)), np.zeros((2, 4)), np.ones(2))
    with pytest.raises(ValueError):
        WeightedRows(np.zeros(2), np.zeros((2, 4)), np.zeros((2, 4)), np.ones(2), {"value": 1, "unit": "pb-1"})
    with pytest.raises(KeyError):
        check_rows({"pdg": [1], "p4": [[1, 0, 0, 1]]})


def test_particle_list_parse_rules():
    with_pos = parse_particle_list(LIST, True)
    np.testing.assert_array_equal(with_pos[0], [0.1, 0.0, 2.0, 0.01, -0.02, 1.5, 1e-9])
    np.testing.assert_array_equal(with_pos[1], [0.0, 0.2, 3.0, 0.0, 0.0, 0.5, 0.0])     # 7 fields: t = 0
    np.testing.assert_array_equal(with_pos[2], [-0.1, 0.1, 1.0, 0.0, 0.0, 0.0, 0.0])   # 4 fields: at 0
    without = parse_particle_list(LIST, False)
    assert np.all(without[:, 3:] == 0)
    tabs = parse_particle_list("1\t2\t3\t4\n", False)
    commas = parse_particle_list("1,2,3,4\n", False)
    np.testing.assert_array_equal(tabs, commas)
    np.testing.assert_array_equal(parse_particle_list("1d0 2 3 4\n", False)[0, :3], [1, 2, 3])
    assert parse_particle_list("2.5d-3 0 1 1\n", False)[0, 0] == 2.5     # stod: the leading number
    assert parse_particle_list("1.5abc 0 1 1\n", False)[0, 0] == 1.5
    for bad in ("1 2 3\n", "1 2 x 4\n", "1  2 3 4\n", "# only a comment\n"):
        with pytest.raises(ValueError):
            parse_particle_list(bad, False)
    with pytest.raises(ValueError, match="zero momentum"):
        parse_particle_list("0 0 0 1 1 2 3\n", True)


def test_particle_list_normalisation_and_rows():
    src = BdNMCParticleList("mem", pdg=111, pot=2e20, pi0_per_pot=0.9, meson_per_pi0=1.0, position=True, text=LIST)
    assert isinstance(src, ProductionSource)
    nm = src.normalisation()
    assert nm["n_rows"] == 3 and nm["parents"] == 2e20 * 0.9 and nm["parents_per_pot"] == pytest.approx(0.9)
    r = src.rows()
    assert r["weight"].sum() == pytest.approx(2e20 * 0.9, rel=1e-15)
    assert np.all(r["weight"] == nm["row_weight"])
    m = BDNMC_MESON_MASS[111]
    np.testing.assert_allclose(r["p4"][:, 0], np.sqrt(m ** 2 + (r["p4"][:, 1:] ** 2).sum(1)), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(r["p4"][:, 1:], parse_particle_list(LIST, True)[:, :3])
    np.testing.assert_array_equal(r["vertex"][0], [0.01, -0.02, 1.5, 1e-9])
    assert src.exposure() == {"value": 2e20, "unit": "POT"}
    eta = BdNMCParticleList("mem", pdg=221, pot=1e20, pi0_per_pot=2.0, meson_per_pi0=0.1, text=LIST)
    assert eta.rows()["weight"].sum() == pytest.approx(1e20 * 2.0 * 0.1, rel=1e-15)
    with pytest.raises(ValueError):
        BdNMCParticleList("mem", pdg=211, text=LIST)


def test_particle_list_from_card(tmp_path):
    (tmp_path / "lists").mkdir()
    (tmp_path / "lists" / "eta.txt").write_text(LIST)
    card = tmp_path / "card.dat"
    card.write_text("""model Dark_Photon
POT 3e20
pi0_per_POT 1.5
production_channel pi0_decay
production_distribution pi0_sanfordwang
production_channel eta_decay
production_distribution particle_list
particle_list_file lists/eta.txt
particle_list_position true
meson_per_pi0 0.0627
signal_channel NCE_electron
""")
    glob, chans = card_channels(card.read_text())
    assert glob["POT"] == "3e20" and [c["production_channel"] for c in chans] == ["pi0_decay", "eta_decay"]
    src = BdNMCParticleList.from_card(card, "eta_decay", base_dir=tmp_path)   # stock: relative to the cwd
    assert src.pdg == 221 and src.position and src.n == 3
    assert src.normalisation()["parents"] == pytest.approx(3e20 * 1.5 * 0.0627, rel=1e-15)
    assert BdNMCParticleList.from_card(card, 1, base_dir=tmp_path).normalisation() == src.normalisation()
    with pytest.raises(ValueError, match="particle_list"):
        BdNMCParticleList.from_card(card, 0, base_dir=tmp_path)
    with pytest.raises(ValueError):
        BdNMCParticleList.from_card(card, "phi_decay", base_dir=tmp_path)


def test_card_rules_follow_stock():
    """A repeated top-level key keeps its last value; a channel block ends at the first line that is not a channel
    key, so a later meson_per_pi0 is top level."""
    glob, chans = card_channels("""POT 1e20
production_channel pi0_decay
production_distribution particle_list
# a comment inside the block
particle_list_file a.txt
signal_channel NCE_electron
meson_per_pi0 0.5
POT 2e20
""")
    assert glob["POT"] == "2e20" and glob["meson_per_pi0"] == "0.5"
    assert chans == [{"production_channel": "pi0_decay", "production_distribution": "particle_list",
                      "particle_list_file": "a.txt"}]


def test_card_matches_the_jax_port(tmp_path):
    """Channels and top-level keys as bdnmc_jax.card.parse_card reads them, where the port is installed."""
    card = pytest.importorskip("bdnmc_jax.card")
    text = """model Dark_Photon
POT 3e20
pi0_per_POT 1.5
production_channel eta_decay
production_distribution particle_list
particle_list_file lists/eta.txt
meson_per_pi0 0.0627
signal_channel NCE_electron
POT 4e20
"""
    p = tmp_path / "c.dat"
    p.write_text(text)
    c = card.parse_card(p)
    glob, chans = card_channels(text)
    assert glob == c.keymap
    assert [ch["production_channel"] for ch in chans] == [ch.production_channel for ch in c.channels]
    assert chans[0]["particle_list_file"] == c.channels[0].raw["particle_list_file"]


def test_parse_matches_the_jax_port():
    """Same rows as bdnmc_jax.particle_list.parse, where the port is installed."""
    pl = pytest.importorskip("bdnmc_jax.particle_list")
    for position in (True, False):
        np.testing.assert_array_equal(parse_particle_list(LIST, position), pl.parse(LIST, position))
