"""Detector frames: beam frame (m, s) to a detector simulation's frame (cm, ns), taken from the experiment
integrations rather than restated here.

A frame is a plain dict {"detector", "origin_m", "rotation", "source"}: detector = rotation @ (beam - origin_m),
which is `bdnmc_jax.output.write_hepevt`'s convention.
- NOvA ND: `bdnmc_nova.config.load(<private frame json>)` (the values are NOvA-private: the JSON stays in the
  experiment's private area, and a record holding this frame must stay there too);
- DUNE ND-LAr: `bdnmc_dune.geometry` from a BdNMC card's cuboid (`frame_from_card`) or from bdnmc-dune's published
  configuration (`frame_from_config`, with optional override TOMLs such as data/frames/nd_hall_v2026.03.06.toml).
- LHC forward detectors (FASER, FPF): `line_of_sight`, a placement on the line of sight from the ATLAS interaction
  point IP1 (beam-frame origin `atlas-ip`); detector sizes are in `ldmgen.detectors`.

The transforms compute in float64 by default (the chains' path). `dtype=np.float32` runs the same arithmetic in
float32 for device-side users; the beam -> detector -> beam round trip at 627 m holds to 1e-4 m in float32 and to
1e-9 m in float64 (tests/test_frames_los.py).
"""
import numpy as np


def to_detector(vertex_m_s, frame, dtype=float):
    """Beam-frame vertices (n, 4) [x, y, z, t] in m, s to detector-frame [x, y, z, t] in cm, ns."""
    v = np.asarray(vertex_m_s, dtype=dtype)
    rot = np.asarray(frame["rotation"], dtype=dtype)
    pos = (v[:, :3] - np.asarray(frame["origin_m"], dtype=dtype)) @ rot.T * v.dtype.type(100.0)
    return np.column_stack([pos, v[:, 3] * v.dtype.type(1e9)])


def to_beam(vertex_cm_ns, frame, dtype=float):
    """The inverse of `to_detector`: detector-frame [x, y, z, t] in cm, ns to beam-frame [x, y, z, t] in m, s
    (beam = rotation^T detector + origin_m; the rotation is orthonormal)."""
    v = np.asarray(vertex_cm_ns, dtype=dtype)
    rot = np.asarray(frame["rotation"], dtype=dtype)
    pos = (v[:, :3] / v.dtype.type(100.0)) @ rot + np.asarray(frame["origin_m"], dtype=dtype)
    return np.column_stack([pos, v[:, 3] / v.dtype.type(1e9)])


def rotate(p4, frame, dtype=float):
    """Four-momenta (n, 4) [E, px, py, pz] into the detector frame's axes."""
    p = np.asarray(p4, dtype=dtype)
    return np.column_stack([p[:, 0], p[:, 1:] @ np.asarray(frame["rotation"], dtype=dtype).T])


def tilt_rotation(pitch_rad=0.0, yaw_rad=0.0):
    """The rotation R (detector = R beam) of a detector whose axes are the beam axes turned by `pitch_rad` about the
    beam x axis, then by `yaw_rad` about the beam y axis. The rows of R are the detector axes in the beam frame;
    with zero tilt R is the identity and the detector z axis is the beam z axis. Positive pitch turns the detector
    z axis towards -y, positive yaw towards +x."""
    cp, sp, cy, sy = np.cos(pitch_rad), np.sin(pitch_rad), np.cos(yaw_rad), np.sin(yaw_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    return (ry @ rx).T


def line_of_sight(origin="atlas-ip", distance_m=None, offset_m=(0.0, 0.0), tilt=(0.0, 0.0), detector=""):
    """A detector placed on the line of sight (LOS) from an LHC interaction point, as a frame dict for
    `to_detector` / `rotate` (detector = rotation (beam - origin_m), positions in cm, times in ns).

    The beam frame of `origin` ("atlas-ip": IP1) has its origin at the interaction point, +z along the LOS towards
    the detector (the LOS is the tangent to the beam at the IP; FASER in TI12 and the FPF lie on opposite sides of
    IP1, each on its own +z), +y up and x = y cross z. The detector centre is at (offset_m[0], offset_m[1],
    distance_m) and its axes are the beam axes turned by `tilt` = (pitch, yaw) in radians (`tilt_rotation`). With
    zero offset and tilt the LOS is the detector's z axis."""
    from .record import BEAM_ORIGINS
    if origin != "atlas-ip":
        known = sorted(BEAM_ORIGINS)
        raise ValueError(f"origin {origin!r}: a line-of-sight placement needs an interaction point ('atlas-ip'; "
                         f"origins known: {known})")
    if distance_m is None or not np.isfinite(distance_m) or distance_m <= 0:
        raise ValueError(f"distance_m {distance_m!r}: the detector centre's distance from the IP along the LOS (m)")
    centre = [float(offset_m[0]), float(offset_m[1]), float(distance_m)]
    rot = tilt_rotation(*tilt)
    src = (f"ldmgen.frames.line_of_sight(origin={origin!r}, distance_m={float(distance_m)!r}, "
           f"offset_m={tuple(map(float, offset_m))}, tilt={tuple(map(float, tilt))})")
    return _dict(detector, centre, rot, src) | {"beam_origin": origin}


def _dict(detector, origin, rotation, source):
    return {"detector": detector, "origin_m": np.asarray(origin, dtype=float).tolist(),
            "rotation": np.asarray(rotation, dtype=float).tolist(), "source": source}


def nova(config_path=None, channel=None):
    """The NOvA ND frame of bdnmc-nova's configuration (path or $BDNMC_NOVA_CONFIG). Returns (frame dict,
    bdnmc_nova.frame.Frame)."""
    from bdnmc_nova import config
    fr, _ = config.load(config_path)
    return _dict("nova-nd", fr.origin_for(channel), fr.rotation(), f"bdnmc_nova config {config_path}"), fr


def dune_config(*overrides):
    """bdnmc-dune's configuration with override TOMLs applied."""
    from bdnmc_dune import config
    return config.load(*overrides)


def dune(card=None, overrides=(), gdml_offset=None, off_axis_x=0.0):
    """The DUNE ND-LAr frame (detector = the GDML world when gdml_offset is the geometry's active-volume centre).
    From a BdNMC card's cuboid when `card` (path) is given, otherwise from bdnmc-dune's configuration at
    `off_axis_x` (m). Returns (frame dict, gdml_offset)."""
    from bdnmc_dune import geometry
    cfg = dune_config(*overrides)
    g = tuple(cfg.value("frame.gdml_offset") if gdml_offset is None else gdml_offset)
    if card is not None:
        origin, rot = geometry.frame_from_card(card, g)
        src = f"bdnmc_dune.geometry.frame_from_card({card})"
    else:
        p = geometry.placement(cfg, off_axis_x)
        origin, rot = geometry.frame([p["x-position"], p["y-position"], p["z-position"]],
                                     geometry.cuboid_axes(p["det-phi"], p["det-theta"], p["det-psi"]), g)
        src = f"bdnmc_dune.geometry.placement(config {list(overrides)}, off_axis_x={off_axis_x})"
    return _dict("dune-ndlar", origin, rot, src) | {"gdml_offset_m": list(map(float, g))}, g
