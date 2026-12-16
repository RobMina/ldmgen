"""ldmgen.detectors: the registry's boxes equal the cited numbers; chords on axis-aligned rays are analytic."""
import numpy as np
import pytest

from ldmgen import detectors, frames
from ldmgen.detector import chord_lengths, to_detector_sample
from ldmgen.record import BEAM_ORIGINS, DETECTOR_BEAM_ORIGIN

# the cited numbers (m), and a string each entry's source text must quote
CITED = {
    "fpf-flare10": ((1.0, 1.0, 7.0), "1.0 x 1.0 x 7.0", "arXiv:2510.26260"),
    "fpf-fasernu2": ((0.40, 0.40, 6.6), "40 cm x 40 cm x 6.6 m", "arXiv:2411.04175"),
    "faser-fortvne": ((0.25, 0.60, 1.0), "25 cm x 60 cm x 1 m", "arXiv:2503.19775"),
    "fpf-formosa": ((1.9, 1.9, 4.8), "1.9 m x 1.9 m x 4.8 m", "arXiv:2510.26260"),
}


@pytest.mark.parametrize("name", sorted(CITED))
def test_boxes_equal_the_cited_numbers(name):
    d = detectors.get(name)
    size, quote, paper = CITED[name]
    assert d.size_m == size
    assert any(paper in cite and quote in text for cite, text in d.sources), d.sources
    assert d.beam_origin == "atlas-ip" == DETECTOR_BEAM_ORIGIN[name]
    assert d.is_caricature == (name == "faser-fortvne")


def test_secondary_numbers():
    flare = detectors.get("fpf-flare10")
    assert flare.extra["active_size_m"] == (1.8, 1.8, 7.0)
    # 3 x 7 modules of 1.0 x 0.6 x 1.8 m make the active volume (FPF 2025)
    mx, my, mz = flare.extra["tpc_module_m_as_quoted"]
    assert (3 * my, mz, 7 * mx) == pytest.approx(flare.extra["active_size_m"])
    formosa = detectors.get("fpf-formosa")
    bx, by, bz = formosa.extra["bar_m"]
    nx, ny = formosa.extra["bars_per_layer"]
    assert (nx * bx, ny * by, formosa.extra["layers"] * bz) == pytest.approx(formosa.extra["scintillator_size_m"])
    fortvne = detectors.get("faser-fortvne")
    layer = sum(fortvne.extra["layer_mm"].values()) / 1000
    assert fortvne.extra["modules"] * layer == pytest.approx(fortvne.size_m[2], abs=0.011)   # 66 x 15 mm = 0.99 m
    assert sum(fortvne.composition.values()) == pytest.approx(1.0)
    assert detectors.FPF_CAVERN_M == (627.0, 702.0)


def test_fixed_target_entries_point_to_their_packages():
    assert detectors.get("nova-nd").frame_package == "bdnmc_nova"
    assert detectors.get("dune-ndlar").frame_package == "bdnmc_dune"
    for name in ("nova-nd", "dune-ndlar"):
        with pytest.raises(ValueError, match="frames"):
            detectors.placement(name, 100.0)
    assert set(detectors.REGISTRY) <= set(DETECTOR_BEAM_ORIGIN)
    assert set(DETECTOR_BEAM_ORIGIN.values()) <= set(BEAM_ORIGINS)
    with pytest.raises(KeyError):
        detectors.get("nope")


def test_placement_needs_a_distance_unless_published():
    with pytest.raises(ValueError, match="627"):
        detectors.placement("fpf-flare10")
    f = detectors.placement("faser-fortvne")
    assert f["origin_m"] == [0.0, 0.0, 480.0] and f["detector"] == "faser-fortvne"
    g = detectors.placement("fpf-formosa", 650.0, (0.1, 0.2), (0.001, 0.0))
    assert g == frames.line_of_sight("atlas-ip", 650.0, (0.1, 0.2), (0.001, 0.0), detector="fpf-formosa")


@pytest.mark.parametrize("name", sorted(CITED))
def test_axis_aligned_chords_are_analytic(name):
    d = detectors.get(name)
    w, h, length = d.size_m
    dist = 480.0 if name == "faser-fortvne" else 640.0
    cub = detectors.cuboid(name, distance_m=dist, offset_m=(0.02, -0.01))
    c = np.asarray(cub.center)
    big = 50.0
    vtx = np.array([
        [0.02, -0.01, 0.0, 0.0],                     # from IP1 along the LOS through the centre: the length
        [0.02 + w / 4, -0.01 + h / 4, 0.0, 0.0],     # parallel, off centre, inside the face: the length
        [c[0] - big, c[1], c[2], 0.0],               # along +x through the centre: the width
        [c[0], c[1] - big, c[2] + length / 3, 0.0],  # along +y: the height
        [c[0] + w, c[1], 0.0, 0.0],                  # parallel to z outside the box: 0
        [c[0], c[1], c[2], 0.0],                     # from the centre along -z: half the length
    ])
    p = np.array([[1, 0, 0, 1.0], [1, 0, 0, 1.0], [1, 1.0, 0, 0], [1, 0, 1.0, 0], [1, 0, 0, 1.0], [1, 0, 0, -1.0]])
    L = chord_lengths(cub, vtx, p)
    np.testing.assert_allclose(L, [length, length, w, h, 0.0, length / 2], rtol=0, atol=1e-12)


def test_tilted_cuboid_axes_and_sample():
    f = detectors.placement("fpf-fasernu2", 660.0, tilt=(0.0, 0.01))
    cub = detectors.cuboid("fpf-fasernu2", frame=f)
    np.testing.assert_array_equal(np.asarray(cub.axes), np.asarray(f["rotation"]))
    # a ray along the tilted detector z axis through the centre crosses the full length
    ax = np.asarray(cub.axes)[2]
    vtx = (np.asarray(cub.center) - 10 * ax)[None]
    L = chord_lengths(cub, np.c_[vtx, [0.0]], np.r_[1.0, ax][None])
    assert L[0] == pytest.approx(6.6, abs=1e-12)

    from ldmgen import EventRecord, Model, RunMeta
    n = 4
    p4 = np.array([[10.0, 0, 0, 10.0], [10.0, 10.0, 0, 0], [10.0, 0, 0, 10.0], [10.0, 0, 0, -10.0]])
    run = RunMeta("toy", "0", Model("vector_portal", 1e-3, 0.5, 0.01, 0.03, "any"), None, "produced",
                  exposure={"value": 3000.0, "unit": "fb-1"}, beam={"origin": "atlas-ip"})
    rec = EventRecord.build(run, {"event": np.arange(n), "p4": p4, "vertex": np.zeros((n, 4)), "weight": np.ones(n)})
    straight = detectors.cuboid("fpf-fasernu2", distance_m=660.0)
    sub = to_detector_sample(rec, straight, detector="fpf-fasernu2")
    assert sub.n_dm == 2 and sub.run.detector == "fpf-fasernu2"
    np.testing.assert_allclose(sub.dm_extra["L_det"], 6.6, rtol=0, atol=1e-12)
    assert sub.yield_per_exposure()[1] == pytest.approx(2 / 3000.0)
