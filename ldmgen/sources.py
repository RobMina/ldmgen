"""Production sources: where the DM parents come from, with the exposure their weights are normalised to.

A `ProductionSource` gives weighted parent rows and their exposure:

- `rows()`: a dict of arrays, one row per parent
  - `pdg` (n,) int: the parent's PDG code (111 pi0, 221 eta, ...),
  - `p4` (n, 4) float64: four-momentum [E, px, py, pz], GeV, beam frame,
  - `vertex` (n, 4) float64: production point [x, y, z, t], m and s, beam frame,
  - `weight` (n,) float64: the number of such parents for the source's exposure;
- `exposure()`: {"value", "unit"}, unit "POT" or "fb-1" (`record.EXPOSURE_UNITS`), so that
  sum(weight) / exposure["value"] is parents per POT (or per fb-1).

The same convention as the record's weights (`RunMeta.exposure`), so a producer that turns parents into DM rows
keeps the source's exposure for its record.

Adapters here (over formats that exist already; no generator is run):
- `BdNMCParticleList`: BdNMC's `production_distribution particle_list` text file (stock src/Particle_List.cpp, as
  the JAX port reads it), with the normalisation BdNMC applies made explicit: the file's N rows stand for
  POT x pi0_per_POT x meson_per_pi0 parent mesons, so every row weighs that / N;
- `WeightedRows`: any weighted parent arrays with an exposure (e.g. a beamline simulation's tally, or a table
  sampled elsewhere).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import re

import numpy as np

from .record import EXPOSURE_UNITS, _exposure

ROW_KEYS = ("pdg", "p4", "vertex", "weight")
# BdNMC's meson masses (constants.h, as bdnmc_jax.constants), GeV: stock recomputes a list row's energy from the
# channel's meson mass and the row's momentum, E = sqrt(m^2 + p^2) (the file's E column is read but not used)
BDNMC_MESON_MASS = {111: 0.1349766, 221: 0.547862, 223: 0.78265, 113: 0.77527, 333: 1.019461}
BDNMC_CHANNEL_PDG = {"pi0_decay": 111, "eta_decay": 221, "omega_decay": 223, "rho_decay": 113, "phi_decay": 333}
# Stock Parameter.cpp's blocks (as bdnmc_jax.card): `material` and `production_channel` consume the following lines
# while their keys are recognised; the first other line goes back to the top level.
_MATERIAL_KEYS = {"number_density", "proton_number", "neutron_number", "electron_number", "mass"}
_CHANNEL_KEYS = {
    "production_distribution", "particle_list_file", "meson_per_pi0", "parton_V_neutron_file",
    "parton_V_proton_file", "proton_pdf_file_path", "neutron_pdf_file_path", "tolerance", "energy_bins", "zmax",
    "zmin", "ptmax", "ptmin", "qmin", "num_per_pot", "particle_list_position", "sanfordwang_file",
    "distribution_parameter_file", "dist_mod", "max_meson_momentum", "secondary_spectrum_file",
    "z_production_start", "z_production_end", "spectrum_prune_fraction", "brem_table_x_bins", "brem_table_pt_bins",
    "brem_table_pt_power", "target_Z", "target_A", "target_n_density",
    "x-offset", "y-offset", "z-offset", "t-offset",  # dist_mod's nested block
}
_NUM = re.compile(r"\s*[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


@runtime_checkable
class ProductionSource(Protocol):
    """Weighted DM parents and the exposure their weights are normalised to (module docstring)."""

    def rows(self) -> dict: ...

    def exposure(self) -> dict: ...


def check_rows(rows):
    """A checked copy of a source's rows: the four keys, one row each, finite non-negative weights."""
    missing = [k for k in ROW_KEYS if k not in rows]
    if missing:
        raise KeyError(f"source rows lack {missing} (needs {ROW_KEYS})")
    pdg = np.asarray(rows["pdg"]).astype(np.int64)
    n = len(pdg)
    out = {"pdg": pdg, "p4": np.asarray(rows["p4"], dtype=np.float64),
           "vertex": np.asarray(rows["vertex"], dtype=np.float64),
           "weight": np.asarray(rows["weight"], dtype=np.float64)}
    for k, shape in (("pdg", (n,)), ("p4", (n, 4)), ("vertex", (n, 4)), ("weight", (n,))):
        if out[k].shape != shape:
            raise ValueError(f"source rows: {k} has shape {out[k].shape}, expected {shape}")
    if not np.all(np.isfinite(out["weight"])) or np.any(out["weight"] < 0):
        raise ValueError("source rows: weights must be finite and >= 0")
    if not np.all(np.isfinite(out["p4"])):
        raise ValueError("source rows: non-finite four-momenta")
    return out


@dataclass
class WeightedRows:
    """A source from arrays: `pdg` (n,), `p4` (n, 4) GeV, `vertex` (n, 4) m and s (NaN t allowed), `weight` (n,)
    parents for `exposure_` = {"value", "unit"}."""
    pdg: np.ndarray
    p4: np.ndarray
    vertex: np.ndarray
    weight: np.ndarray
    exposure_: dict = field(default_factory=lambda: {"value": 1.0, "unit": "POT"})

    def __post_init__(self):
        r = check_rows({"pdg": self.pdg, "p4": self.p4, "vertex": self.vertex, "weight": self.weight})
        self.pdg, self.p4, self.vertex, self.weight = r["pdg"], r["p4"], r["vertex"], r["weight"]
        e = _exposure(self.exposure_)
        if e["value"] is None or not e["value"] > 0:
            raise ValueError(f"exposure {e}: value must be > 0")
        self.exposure_ = e

    def rows(self):
        return {"pdg": self.pdg.copy(), "p4": self.p4.copy(), "vertex": self.vertex.copy(),
                "weight": self.weight.copy()}

    def exposure(self):
        return dict(self.exposure_)


def _fields(line):
    """Stock parse_line's split: ' ' if the line has a space, else a tab, else a comma; each separator character
    splits a field."""
    for sep in (" ", "\t", ","):
        if sep in line:
            return line.split(sep)
    return [line]


def _num(s):
    """C++ std::stod, as stock and the JAX port read numbers: the leading floating-point number ("2.5d-3" is 2.5);
    no number raises."""
    m = _NUM.match(str(s))
    if not m:
        raise ValueError(f"stod: no number in {s!r}")
    return float(m.group())


def _split(line):
    """Stock split_string: (status, key, value); 0 skip, -1 malformed, 1 key/value. The value runs from the first
    space for a length equal to the second space's index (a stock quirk: it usually keeps later tokens)."""
    if not line or line[0] in "#\n\r":
        return 0, None, None
    sp = line.find(" ")
    if sp < 0:
        return -1, None, None
    nxt = line.find(" ", sp + 1)
    val = line[sp + 1:] if nxt < 0 else line[sp + 1:sp + 1 + nxt]
    return 1, line[:sp], val.rstrip("\r\n ")


def parse_particle_list(text, position, name="<text>"):
    """Rows (N, 7) = px, py, pz, x, y, z, t from a BdNMC particle_list file's text, with the JAX port's rules
    (bdnmc_jax.particle_list.parse): '#' and empty lines skipped; px py pz E [x y z [t]]; positions read only with
    `position` (particle_list_position true), fewer than 7 fields leave them 0 and 7 fields leave t 0; a line stock
    would skip, a line with fewer than 4 fields and a zero-momentum row with positions are refused."""
    rows = []
    for lineno, line in enumerate(text.split("\n"), 1):
        if not line or line[0] == "#":
            continue
        f = _fields(line)
        if len(f) < 4:
            raise ValueError(f"{name}:{lineno}: fewer than 4 fields: {line!r}")
        try:
            px, py, pz = _num(f[0]), _num(f[1]), _num(f[2])
            _num(f[3])
            x = y = z = t = 0.0
            if position and len(f) >= 7:
                x, y, z = _num(f[4]), _num(f[5]), _num(f[6])
                if len(f) >= 8:
                    t = _num(f[7])
        except ValueError as e:
            raise ValueError(f"{name}:{lineno}: stock would skip this line ({e}): {line!r}") from None
        if position and px == 0 and py == 0 and pz == 0:
            raise ValueError(f"{name}:{lineno}: zero momentum with particle_list_position (stock: NaN position)")
        rows.append((px, py, pz, x, y, z, t))
    if not rows:
        raise ValueError(f"{name}: no particles (stock: 'File empty')")
    return np.asarray(rows, dtype=np.float64)


def card_channels(text):
    """A BdNMC card's top-level keys and its production channels (dicts with `production_channel` and the channel
    keys of its block), with stock Parameter.cpp's rules (as bdnmc_jax.card.parse_card): a `production_channel` or
    `material` line opens a block that takes the following lines while their keys belong to it (blank and comment
    lines skipped); the first other line is top level again; a repeated top-level key keeps its last value. Values
    are stock's raw strings (numbers are read with `_num`, i.e. stod)."""
    glob, channels = {}, []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        status, key, val = _split(lines[i])
        i += 1
        if status != 1:
            continue
        if key in ("production_channel", "material"):
            block = {"production_channel": val.split(" ")[0]} if key == "production_channel" else None
            keys = _CHANNEL_KEYS if block is not None else _MATERIAL_KEYS
            while i < len(lines):
                st, k, v = _split(lines[i])
                if st == 0:
                    i += 1
                    continue
                if st != 1 or k not in keys:
                    break
                if block is not None:
                    block[k] = v
                i += 1
            if block is not None:
                channels.append(block)
        else:
            glob[key] = val
    return glob, channels


@dataclass
class BdNMCParticleList:
    """A BdNMC `particle_list` file as a production source. `pot`, `pi0_per_pot` and `meson_per_pi0` are the card's
    POT, pi0_per_POT (BdNMC default 0.9) and the channel's meson_per_pi0 (default 1): the N rows stand for
    pot x pi0_per_pot x meson_per_pi0 parents (BdNMC's Vnum before the branching ratio, Kinetic_Mixing.cpp), so each
    row's weight is that / N. `pdg` is the channel's meson (BDNMC_CHANNEL_PDG); its BdNMC mass sets E."""
    path: str
    pdg: int = 111
    pot: float = 1.0
    pi0_per_pot: float = 0.9
    meson_per_pi0: float = 1.0
    position: bool = False
    text: str | None = None     # the file's text (read from `path` when None)

    def __post_init__(self):
        if int(self.pdg) not in BDNMC_MESON_MASS:
            raise ValueError(f"pdg {self.pdg}: BdNMC particle lists feed {sorted(BDNMC_MESON_MASS)}")
        if not (self.pot > 0 and self.pi0_per_pot > 0 and self.meson_per_pi0 > 0):
            raise ValueError("pot, pi0_per_pot and meson_per_pi0 must be > 0")
        if self.text is None:
            self.text = Path(self.path).read_text()
        self._rows = parse_particle_list(self.text, self.position, str(self.path))

    @classmethod
    def from_card(cls, card, channel=0, base_dir=None):
        """The source of a card's particle_list channel. `card`: path or card text; `channel`: index among the
        card's production channels or its name; `base_dir`: where a relative particle_list_file is (default: the
        current directory, as stock and the JAX port open it)."""
        p = Path(card) if "\n" not in str(card) and Path(str(card)).is_file() else None
        text = p.read_text() if p else str(card)
        glob, chans = card_channels(text)
        if isinstance(channel, str):
            match = [c for c in chans if c["production_channel"] == channel]
            if not match:
                raise ValueError(f"no production_channel {channel!r} in the card")
            ch = match[0]
        else:
            ch = chans[channel]
        if ch.get("production_distribution") != "particle_list":
            raise ValueError(f"channel {ch['production_channel']}: production_distribution "
                             f"{ch.get('production_distribution')!r}, not particle_list")
        if ch["production_channel"] not in BDNMC_CHANNEL_PDG:
            raise ValueError(f"channel {ch['production_channel']}: not a meson decay "
                             f"({sorted(BDNMC_CHANNEL_PDG)})")
        if "particle_list_file" not in ch:
            raise ValueError("particle_list_file undefined for production_distribution particle_list")
        lst = Path(ch["particle_list_file"])
        if not lst.is_absolute():
            lst = Path(base_dir if base_dir is not None else ".") / lst
        return cls(str(lst), pdg=BDNMC_CHANNEL_PDG[ch["production_channel"]], pot=_num(glob.get("POT", 1e20)),
                   pi0_per_pot=_num(glob.get("pi0_per_POT", 0.9)),
                   meson_per_pi0=_num(ch.get("meson_per_pi0", 1.0)),
                   position=ch.get("particle_list_position", "").lower() == "true")  # Parameter.cpp:239

    @property
    def n(self):
        return len(self._rows)

    def normalisation(self):
        """BdNMC's normalisation of the list, explicit: parents for `pot` POT and the weight of each row."""
        parents = float(self.pot) * float(self.pi0_per_pot) * float(self.meson_per_pi0)
        return {"pot": float(self.pot), "pi0_per_pot": float(self.pi0_per_pot),
                "meson_per_pi0": float(self.meson_per_pi0), "n_rows": self.n, "parents": parents,
                "parents_per_pot": parents / float(self.pot), "row_weight": parents / self.n}

    def rows(self):
        r = self._rows
        m = BDNMC_MESON_MASS[int(self.pdg)]
        p3 = r[:, 0:3]
        e = np.sqrt(m * m + (p3 * p3).sum(axis=1))
        return {"pdg": np.full(self.n, int(self.pdg), dtype=np.int64), "p4": np.column_stack([e, p3]),
                "vertex": r[:, 3:7].copy(), "weight": np.full(self.n, self.normalisation()["row_weight"])}

    def exposure(self):
        return {"value": float(self.pot), "unit": "POT"}


__all__ = ["ProductionSource", "WeightedRows", "BdNMCParticleList", "check_rows", "parse_particle_list",
           "card_channels", "ROW_KEYS", "BDNMC_MESON_MASS", "BDNMC_CHANNEL_PDG", "EXPOSURE_UNITS"]
