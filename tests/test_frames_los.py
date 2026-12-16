"""frames.line_of_sight: the IP1 line-of-sight placement, and the frame transform in float64 and float32."""
import numpy as np
import pytest

from ldmgen import frames

TILTS = [(0.0, 0.0), (0.01, 0.0), (0.0, -0.02), (0.003, 0.0015), (0.4, -0.7)]


@pytest.mark.parametrize("tilt", TILTS)
def test_rotation_orthonormal(tilt):
    f = frames.line_of_sight("atlas-ip", 627.0, (0.1, -0.2), tilt)
    r = np.asarray(f["rotation"])
    np.testing.assert_allclose(r @ r.T, np.eye(3), rtol=0, atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-12)


def test_line_of_sight_is_the_detector_z_axis():
    f = frames.line_of_sight("atlas-ip", 627.0, detector="fpf-flare10")
    assert f["origin_m"] == [0.0, 0.0, 627.0] and f["beam_origin"] == "atlas-ip" and f["detector"] == "fpf-flare10"
    z = np.array([600.0, 627.0, 650.0])
    pts = np.column_stack([np.zeros((3, 2)), z, np.zeros(3)])
    det = frames.to_detector(pts, f)
    np.testing.assert_allclose(det[:, :2], 0.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(det[:, 2], (z - 627.0) * 100.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(frames.rotate(np.array([[5.0, 0.0, 0.0, 5.0]]), f), [[5.0, 0.0, 0.0, 5.0]],
                               rtol=0, atol=1e-12)
    # tilted: the detector's own z axis (row 2 of R, in the beam frame) maps to (0, 0, 1), and an offset moves
    # the centre off the LOS but keeps the axes
    g = frames.line_of_sight("atlas-ip", 480.0, (0.05, -0.03), (0.002, -0.004))
    r = np.asarray(g["rotation"])
    np.testing.assert_allclose(frames.rotate(np.r_[1.0, r[2]][None], g)[0], [1.0, 0, 0, 1.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(frames.to_detector(np.array([[0.05, -0.03, 480.0, 0.0]]), g), 0.0, rtol=0,
                               atol=1e-9)


def test_tilt_signs():
    r = frames.tilt_rotation(0.1, 0.0)
    assert r[2, 1] < 0 and abs(r[2, 0]) < 1e-15             # positive pitch: detector z towards -y
    r = frames.tilt_rotation(0.0, 0.1)
    assert r[2, 0] > 0 and abs(r[2, 1]) < 1e-15             # positive yaw: detector z towards +x
    np.testing.assert_array_equal(frames.tilt_rotation(), np.eye(3))


def _points(rng, centre, n=2000, half=5.0):
    p = np.column_stack([centre[0] + rng.uniform(-half, half, n), centre[1] + rng.uniform(-half, half, n),
                         centre[2] + rng.uniform(-half, half, n), rng.uniform(0, 3e-6, n)])
    return p


@pytest.mark.parametrize("tilt", TILTS)
@pytest.mark.parametrize("dtype,tol_m", [(np.float64, 1e-9), (np.float32, 1e-4)])
def test_round_trip_at_627_m(tilt, dtype, tol_m):
    f = frames.line_of_sight("atlas-ip", 627.0, (0.3, -0.4), tilt)
    beam = _points(np.random.default_rng(7), f["origin_m"]).astype(dtype)
    det = frames.to_detector(beam, f, dtype=dtype)
    back = frames.to_beam(det, f, dtype=dtype)
    assert det.dtype == dtype and back.dtype == dtype
    err = np.abs(back[:, :3].astype(np.float64) - beam[:, :3].astype(np.float64)).max()
    assert err <= tol_m, err
    # times: s -> ns -> s, two roundings
    np.testing.assert_allclose(back[:, 3], beam[:, 3], rtol=4 * np.finfo(dtype).eps, atol=0)


def test_default_transform_is_the_float64_one():
    """dtype defaults to float64 and gives the arithmetic used before (the chains' vertex_det)."""
    f = frames.line_of_sight("atlas-ip", 627.0, (0.3, -0.4), (0.01, 0.02))
    v = _points(np.random.default_rng(1), f["origin_m"], n=50)
    rot, org = np.asarray(f["rotation"]), np.asarray(f["origin_m"])
    old = np.column_stack([(v[:, :3] - org) @ rot.T * 100.0, v[:, 3] * 1e9])
    new = frames.to_detector(v, f)
    assert new.dtype == np.float64
    np.testing.assert_array_equal(new, old)
    p4 = np.column_stack([np.full(50, 10.0), v[:, :3] / 100])
    np.testing.assert_array_equal(frames.rotate(p4, f), np.column_stack([p4[:, 0], p4[:, 1:] @ rot.T]))


def test_refusals():
    with pytest.raises(ValueError, match="interaction point"):
        frames.line_of_sight("numi-target-centre", 100.0)
    for d in (None, 0.0, -5.0, float("nan")):
        with pytest.raises(ValueError):
            frames.line_of_sight("atlas-ip", d)
