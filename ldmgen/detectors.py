"""A registry of detectors by name: public cuboids for the LHC forward detectors, and pointers to the experiment
packages that own the fixed-target frames.

Each LHC forward entry is a box (width along the detector's x, height along y, length along z, in m) with the
public numbers it comes from. Every number is quoted from the cited paper, or derived from its quoted numbers when
the entry says so. The boxes are placed with `frames.line_of_sight` on the line of sight from IP1 (beam-frame origin
`atlas-ip`); `placement(name, distance_m, ...)` gives the frame and `cuboid(...)` the `ldmgen.detector.Cuboid` in the
beam frame (for `detector.chord_lengths` and `to_detector_sample`).

| name | box (m) | what it is | source |
|---|---|---|---|
| `fpf-flare10` | 1.0 x 1.0 x 7.0 | FLArE LArTPC fiducial region (~10 t LAr); active TPC 1.8 x 1.8 x 7.0 | FPF 2025 (arXiv:2411.04175) section VI; FPF LoI (arXiv:2510.26260) section IV.1 |
| `fpf-fasernu2` | 0.40 x 0.40 x 6.6 | FASERnu2 tungsten target (20 t, 3300 emulsion layers, 2 mm W plates) | FPF 2025 (arXiv:2411.04175) section IV |
| `faser-fortvne` | 0.25 x 0.60 x 1.0 | FORTVNE benchmark detector, W + plastic scintillator; **caricature** | arXiv:2503.19775 sections 2 and 4 |
| `fpf-formosa` | 1.9 x 1.9 x 4.8 | FORMOSA with its steel frame; scintillator 1.0 x 1.0 x 4.0 (derived) | FPF LoI (arXiv:2510.26260) section IV.4 |

The NOvA and DUNE entries hold no geometry here: their frames come from `bdnmc_nova` (private surveyed values) and
`bdnmc_dune`, through `frames.nova` and `frames.dune`, as before.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detector import Cuboid
from .frames import line_of_sight
from .record import DETECTOR_BEAM_ORIGIN

FPF_CAVERN_M = (627.0, 702.0)   # FPF cavern along the LOS from IP1 (arXiv:2411.04175 Fig. 2; 2510.26260 III.1)


@dataclass(frozen=True)
class Detector:
    name: str
    description: str
    beam_origin: str                        # record.BEAM_ORIGINS key
    size_m: tuple | None = None             # (width x, height y, length z) of the registered box, m
    material: str = ""
    composition: dict = field(default_factory=dict)   # volume fractions of the box, when stated or derived
    site: str = ""
    distance_range_m: tuple | None = None   # where along the LOS the detector sits, m (None: not public)
    nominal_distance_m: float | None = None  # a published single distance, m (None: give distance_m)
    sources: tuple = ()                     # (citation, what it gives)
    flags: tuple = ()                       # e.g. "caricature"
    frame_package: str = ""                 # experiment package that owns the frame (NOvA, DUNE)
    extra: dict = field(default_factory=dict)   # other quoted sizes (active volume, envelope, ...)

    @property
    def is_caricature(self):
        return "caricature" in self.flags


REGISTRY = {
    "fpf-flare10": Detector(
        name="fpf-flare10",
        description="FLArE, liquid-argon TPC in the FPF: the fiducial region (FLArE-10)",
        beam_origin="atlas-ip", size_m=(1.0, 1.0, 7.0), material="liquid argon",
        composition={"LAr": 1.0}, site="FPF cavern", distance_range_m=FPF_CAVERN_M,
        sources=(("arXiv:2510.26260 (FPF LoI) section IV.1",
                  "3 x 7 modules; active TPC 1.8 x 1.8 x 7.0 m3; fiducial about 1.0 x 1.0 x 7.0 m3; 10 t (30 t)"),
                 ("arXiv:2411.04175 (FPF 2025) section VI",
                  "21 TPC modules of 1.0 x 0.6 x 1.8 m in a 3 x 7 configuration; fiducial (active) mass ~10 t (30 t)")),
        extra={"active_size_m": (1.8, 1.8, 7.0), "fiducial_mass_t": 10.0, "active_mass_t": 30.0,
               "tpc_module_m_as_quoted": (1.0, 0.6, 1.8), "cryostat_m_as_quoted": (8.8, 2.0, 2.4),
               "note": "module and cryostat sizes in the paper's order, not (x, y, z): 3 modules of 0.6 m across, "
                       "1.8 m high and 7 of 1.0 m along the beam make the active 1.8 x 1.8 x 7.0"}),
    "fpf-fasernu2": Detector(
        name="fpf-fasernu2",
        description="FASERnu2, emulsion-tungsten neutrino detector in the FPF: the tungsten target",
        beam_origin="atlas-ip", size_m=(0.40, 0.40, 6.6), material="tungsten + emulsion",
        site="FPF cavern", distance_range_m=FPF_CAVERN_M,
        sources=(("arXiv:2411.04175 (FPF 2025) section IV",
                  "3300 emulsion layers, 2 mm tungsten plates; tungsten target 40 cm x 40 cm x 6.6 m, 20 tons"),),
        extra={"mass_t": 20.0, "emulsion_layers": 3300, "tungsten_plate_mm": 2.0,
               "loi_target_size_m": (0.25, 0.64, 6.6),
               "note": "the later FPF LoI (arXiv:2510.26260 section IV.2) gives the target as 25 cm x 64 cm x 6.6 m"}),
    "faser-fortvne": Detector(
        name="faser-fortvne",
        description="FORTVNE, FASER's proposed active neutrino detector in TI12 (labelled caricature of the public "
                    "benchmark: not a design)",
        beam_origin="atlas-ip", size_m=(0.25, 0.60, 1.0), material="tungsten + plastic scintillator",
        # 66 modules of 5 mm W + 5 mm horizontal + 5 mm vertical scintillator bars: 1/3 W by thickness (derived)
        composition={"W": 1.0 / 3.0, "plastic scintillator": 2.0 / 3.0},
        site="TI12, upstream of the FASER spectrometer", nominal_distance_m=480.0,
        sources=(("arXiv:2503.19775 section 2", "benchmark detector 25 cm x 60 cm x 1 m"),
                 ("arXiv:2503.19775 section 4",
                  "66 modules of 5 mm W + 5 mm horizontal bars + 5 mm vertical bars; ~1 t"),
                 ("arXiv:2503.19775 section 1", "FASER is about 480 m east of the ATLAS IP")),
        flags=("caricature",),
        extra={"modules": 66, "layer_mm": {"W": 5.0, "horizontal_bars": 5.0, "vertical_bars": 5.0},
               "note": "effective composition derived from the module structure; bar width, plastic and readout are "
                       "not in the paper"}),
    "fpf-formosa": Detector(
        name="fpf-formosa",
        description="FORMOSA, millicharged-particle scintillator-bar detector in the FPF: the detector with its steel "
                    "frame",
        beam_origin="atlas-ip", size_m=(1.9, 1.9, 4.8), material="plastic scintillator (EJ-200 or BC-408) + steel",
        site="FPF cavern", distance_range_m=FPF_CAVERN_M,
        sources=(("arXiv:2510.26260 (FPF LoI) section IV.4",
                  "bars held by a steel frame: detector 1.9 m x 1.9 m x 4.8 m"),
                 ("arXiv:2411.04175 (FPF 2025) section V",
                  "four layers of 400 bars of 5 cm x 5 cm x 100 cm (20 x 20); array 1 m x 1 m x 5 m")),
        extra={"bar_m": (0.05, 0.05, 1.0), "layers": 4, "bars_per_layer": (20, 20),
               "scintillator_size_m": (1.0, 1.0, 4.0),
               "note": "scintillator size derived from the bar count (20 x 5 cm, 4 x 100 cm); FPF 2025 quotes the "
                       "array as 1 m x 1 m x 5 m"}),
    "nova-nd": Detector(
        name="nova-nd", description="NOvA Near Detector (frame from bdnmc-nova's private configuration)",
        beam_origin="numi-target-centre", frame_package="bdnmc_nova"),
    "dune-ndlar": Detector(
        name="dune-ndlar", description="DUNE ND-LAr (frame from bdnmc-dune's configuration or a BdNMC card)",
        beam_origin="lbnf-target", frame_package="bdnmc_dune"),
}

for _k, _d in REGISTRY.items():
    if DETECTOR_BEAM_ORIGIN.get(_k) != _d.beam_origin:
        raise RuntimeError(f"registry entry {_k}: beam origin {_d.beam_origin} but record.DETECTOR_BEAM_ORIGIN has "
                           f"{DETECTOR_BEAM_ORIGIN.get(_k)}")


def get(name):
    """The registry entry `name`."""
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"detector {name!r}: one of {sorted(REGISTRY)}") from None


def placement(name, distance_m=None, offset_m=(0.0, 0.0), tilt=(0.0, 0.0)):
    """The frame of a line-of-sight detector at `distance_m` (m, its centre along the LOS; the entry's
    `nominal_distance_m` when omitted and the entry has one). See `frames.line_of_sight`."""
    d = get(name)
    if d.size_m is None:
        raise ValueError(f"{name}: its frame comes from {d.frame_package} (frames.nova / frames.dune)")
    if distance_m is None:
        distance_m = d.nominal_distance_m
    if distance_m is None:
        lo, hi = d.distance_range_m or (None, None)
        raise ValueError(f"{name}: give distance_m (the published site spans {lo}-{hi} m along the LOS)")
    return line_of_sight(d.beam_origin, distance_m, offset_m, tilt, detector=name)


def cuboid(name, frame=None, electron_density_cm3=float("nan"), **placement_kw):
    """The entry's box as an `ldmgen.detector.Cuboid` in the beam frame, placed by `frame` (a `placement` result)
    or by `placement(name, **placement_kw)`."""
    d = get(name)
    if frame is None:
        frame = placement(name, **placement_kw)
    rot = np.asarray(frame["rotation"], dtype=float)
    half = tuple(float(s) / 2 for s in d.size_m)
    return Cuboid(tuple(map(float, frame["origin_m"])), half, tuple(tuple(map(float, r)) for r in rot),
                  electron_density_cm3)
