"""D1 parity: the same inputs through the baseline ldmgen and this branch (criteria.json, fixed in advance).

Steps (each a separate process, with the ldmgen under test first on PYTHONPATH):

  prepare  --card CARD --out PORT.h5           run the bdnmc-jax port on a card and write its HDF5 (any ldmgen)
  produce  --cases CASES.json --out DIR        records, chain exports and public sinks with the ldmgen on the path
  readback --dir DIR --out DIGEST.json         load every record in DIR and digest it (run JSON, columns, frame)
  extras   --card CARD --out EXTRAS.json       branch only: frame round trip and an NCE_nucleon sample
  compare  --old DIR --new DIR --readback-old J --readback-new J --extras J --out SUMMARY.json   (no ldmgen)

CASES.json: [{"name", "kind": "bdnmc-stock" | "bdnmc-jax-h5", "input", "card" (stock only), "detector",
"export": "nova" | "dune" | "none", "nova_config" (nova only)}]. Paths stay outside the repository; the summary
holds only pass/fail, counts and digests.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

CREATED = "2026-12-16T00:00:00+00:00"   # the same `created` in both runs, so records can be compared whole
BASELINE_VERSION, BRANCH_VERSION = "0.1.1", "0.2.0"   # criteria.json "baseline" and this branch
N_CASES, N_NOVA, N_DUNE = 4, 2, 1                    # criteria.json "inputs": four cases, two NOvA and one DUNE export


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def _arr_digest(a):
    a = np.ascontiguousarray(a)
    return {"dtype": str(a.dtype), "shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


# ---- prepare ------------------------------------------------------------------------------------------------------
def cmd_prepare(a):
    from bdnmc_jax import output, pipeline
    res = pipeline.events(a.card, a.trials, batch=4, weighted=a.weighted)
    output.write_hdf5(res, a.out)
    print(json.dumps({"prepare": str(a.out), "accepted": int(res["accepted"])}))


# ---- produce ------------------------------------------------------------------------------------------------------
def _record(case):
    from ldmgen.adapters import bdnmc
    if case["kind"] == "bdnmc-stock":
        rec = bdnmc.from_stock(case["input"], case["card"], detector=case.get("detector", ""))
    elif case["kind"] == "bdnmc-jax-h5":
        rec = bdnmc.from_jax_hdf5(case["input"], detector=case.get("detector", ""))
    else:
        raise ValueError(case["kind"])
    rec.run.created = CREATED
    return rec


def cmd_produce(a):
    import ldmgen
    from ldmgen import EventRecord, export, hepevt, hepmc3
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {"ldmgen_version": ldmgen.__version__, "ldmgen_file": ldmgen.__file__, "cases": {}}
    for case in json.loads(Path(a.cases).read_text()):
        t0 = time.time()
        name = case["name"]
        rec = _record(case)
        p = rec.save(out / f"{name}.h5")
        rec = EventRecord.load(p)          # the chains' path: convert, save, load, export
        c = {"n_dm": rec.n_dm, "n_scatter": rec.n_scatter, "sum_weight_scatter": float(rec.scatter["weight"].sum()),
             "pot": rec.run.pot}
        if case.get("export") == "nova":
            c["nova"] = export.to_nova(rec, out / f"{name}.nova.txt", case["nova_config"])["events"]
        elif case.get("export") == "dune":
            c["dune"] = export.to_dune(rec, out / f"{name}.dune.hepevt").get("events")
        c["pub_hepevt"] = hepevt.write(rec, out / f"{name}.pub.hepevt")["events"]
        c["pub_hepmc3"] = hepmc3.write(rec, out / f"{name}.pub.hepmc3")["events"]
        c["seconds"] = round(time.time() - t0, 1)
        info["cases"][name] = c
        print(name, json.dumps(c), flush=True)
    (out / "produce.json").write_text(json.dumps(info, indent=1, default=str))


# ---- readback -----------------------------------------------------------------------------------------------------
def cmd_readback(a):
    import ldmgen
    from ldmgen import EventRecord
    dig = {"ldmgen_version": ldmgen.__version__, "records": {}}
    for p in sorted(Path(a.dir).glob("*.h5")):
        rec = EventRecord.load(p)
        dig["records"][p.name] = {
            "run_json": rec.run.to_json(),
            "dm": {k: _arr_digest(v) for k, v in sorted(rec.dm.items())},
            "scatter": {k: _arr_digest(v) for k, v in sorted(rec.scatter.items())},
            "dm_extra": {k: _arr_digest(v) for k, v in sorted(rec.dm_extra.items())},
            "frame": json.dumps(rec.frame, sort_keys=True)}
    Path(a.out).write_text(json.dumps(dig, indent=1))


# ---- extras (branch only) -----------------------------------------------------------------------------------------
def cmd_extras(a):
    from ldmgen import EventRecord, frames, hepevt, hepmc3
    ex = {"frames": {}}
    rng = np.random.default_rng(20261216)
    worst = {"float64": 0.0, "float32": 0.0}
    orth = 0.0
    for tilt in [(0.0, 0.0), (0.01, 0.0), (0.0, -0.02), (0.003, 0.0015), (0.4, -0.7)]:
        f = frames.line_of_sight("atlas-ip", 627.0, (0.3, -0.4), tilt)
        r = np.asarray(f["rotation"])
        orth = max(orth, float(np.abs(r @ r.T - np.eye(3)).max()))
        c = np.asarray(f["origin_m"])
        pts = np.column_stack([c + rng.uniform(-5, 5, (20000, 3)), rng.uniform(0, 3e-6, 20000)])
        for name, dt in (("float64", np.float64), ("float32", np.float32)):
            b = pts.astype(dt)
            back = frames.to_beam(frames.to_detector(b, f, dtype=dt), f, dtype=dt)
            worst[name] = max(worst[name], float(np.abs(back[:, :3].astype(float) - b[:, :3].astype(float)).max()))
    ex["frames"] = {"max_err_m": worst, "orthonormality": orth,
                    "pass": worst["float64"] <= 1e-9 and worst["float32"] <= 1e-4 and orth <= 1e-12}

    from bdnmc_jax import pipeline
    from ldmgen.adapters import bdnmc
    text = Path(a.card).read_text().replace("signal_channel NCE_electron", "signal_channel NCE_nucleon")
    work = Path(a.out).parent / "nce_nucleon"
    work.mkdir(parents=True, exist_ok=True)
    card = work / "card.dat"
    card.write_text(text)
    res = pipeline.events(card, 4 * (1 << 16), batch=4, weighted=True)
    rec = bdnmc.from_jax_result(res)
    n, wsum = rec.n_scatter, float(rec.scatter["weight"].sum())
    q = EventRecord.load(rec.save(work / "rec.h5"))
    n_hepevt = hepevt.write(q, work / "e.hepevt")["events"]
    hepmc3.write(q, work / "e.hepmc3")
    w_hepmc3 = sum(float(ln.split('"')[1]) for ln in (work / "e.hepmc3").read_text().splitlines()
                   if ln.startswith("A ") and " LdmHepMC.Weight " in ln)
    pdgs = sorted(set(map(int, rec.scatter["out_pdg"])))
    ex["nce_nucleon"] = {"rows": n, "recoil_pdgs": pdgs, "loaded_rows": q.n_scatter,
                         "loaded_sum_weight_equal": float(q.scatter["weight"].sum()) == wsum,
                         "hepevt_events": n_hepevt, "hepmc3_sum_weight_rel_diff": abs(w_hepmc3 - wsum) / wsum,
                         "pass": bool(n > 0 and set(pdgs) <= {2212, 2112} and q.n_scatter == n
                                      and float(q.scatter["weight"].sum()) == wsum and n_hepevt == n
                                      and abs(w_hepmc3 - wsum) <= 1e-12 * wsum)}
    Path(a.out).write_text(json.dumps(ex, indent=1))


# ---- compare (no ldmgen import) -----------------------------------------------------------------------------------
def _h5_diff(pa, pb):
    """Differences between two record files, ldmgen_version excepted. Returns a list of strings (empty: equal)."""
    import h5py
    diffs = []
    with h5py.File(pa, "r") as fa, h5py.File(pb, "r") as fb:
        ra, rb = json.loads(fa.attrs["run"]), json.loads(fb.attrs["run"])
        va, vb = ra.pop("ldmgen_version"), rb.pop("ldmgen_version")
        if ra != rb:
            diffs.append("run JSON differs beyond ldmgen_version: " + str(sorted(k for k in set(ra) | set(rb)
                                                                                if ra.get(k) != rb.get(k))))
        raw_a = fa.attrs["run"].replace(f'"ldmgen_version": "{va}"', "V")
        raw_b = fb.attrs["run"].replace(f'"ldmgen_version": "{vb}"', "V")
        if raw_a != raw_b:
            diffs.append("run attribute text differs beyond ldmgen_version")
        for k in set(fa.attrs) | set(fb.attrs):
            if k != "run" and (k not in fa.attrs or k not in fb.attrs or fa.attrs[k] != fb.attrs[k]):
                diffs.append(f"root attribute {k}")

        def walk(ga, gb, prefix):
            if set(ga) != set(gb):
                diffs.append(f"{prefix}: members {sorted(set(ga) ^ set(gb))}")
            for k in set(ga.attrs) | set(gb.attrs):
                if prefix == "" and k == "run":
                    continue  # compared above, ldmgen_version excepted
                if k not in ga.attrs or k not in gb.attrs or np.any(ga.attrs[k] != gb.attrs[k]):
                    diffs.append(f"{prefix}: attribute {k}")
            for k in sorted(set(ga) & set(gb)):
                a, b = ga[k], gb[k]
                if isinstance(a, h5py.Group):
                    walk(a, b, f"{prefix}/{k}")
                    continue
                if a.dtype != b.dtype or a.shape != b.shape or a.compression != b.compression:
                    diffs.append(f"{prefix}/{k}: dtype/shape/compression")
                    continue
                if np.ascontiguousarray(a[()]).tobytes() != np.ascontiguousarray(b[()]).tobytes():
                    diffs.append(f"{prefix}/{k}: values")
                for x in set(a.attrs) | set(b.attrs):
                    if x not in a.attrs or x not in b.attrs or np.any(a.attrs[x] != b.attrs[x]):
                        diffs.append(f"{prefix}/{k}: attribute {x}")
        walk(fa, fb, "")
        versions = (va, vb)
    return diffs, versions


def cmd_compare(a):
    old, new = Path(a.old), Path(a.new)
    po, pn = json.loads((old / "produce.json").read_text()), json.loads((new / "produce.json").read_text())
    s = {"baseline_version": po["ldmgen_version"], "branch_version": pn["ldmgen_version"], "cases": {},
         "checks": {}}
    rec_ok, nova_ok, dune_ok, pub_info = True, True, True, True
    n_nova = n_dune = 0
    # the run is only valid with the intended code on each side and the full case set fixed in criteria.json
    setup = {"baseline_version": po["ldmgen_version"] == BASELINE_VERSION,
             "branch_version": pn["ldmgen_version"] == BRANCH_VERSION,
             "same_cases": set(po["cases"]) == set(pn["cases"]) and len(po["cases"]) == N_CASES}
    for name, co in po["cases"].items():
        cn = pn["cases"].get(name)
        if cn is None:
            continue
        diffs, versions = _h5_diff(old / f"{name}.h5", new / f"{name}.h5")
        rec_ok &= versions == (BASELINE_VERSION, BRANCH_VERSION)
        c = {"n_dm": co["n_dm"], "n_scatter": co["n_scatter"], "counts_equal": {k: co[k] == cn[k] for k in co
                                                                                if k != "seconds"},
             "record_identical": not diffs, "record_diffs": diffs[:10], "ldmgen_versions": versions}
        rec_ok &= not diffs
        for ext, key in ((".nova.txt", "nova"), (".dune.hepevt", "dune"), (".dune.hepevt.index.csv", "dune_index")):
            fo, fn = old / f"{name}{ext}", new / f"{name}{ext}"
            if fo.exists() or fn.exists():
                same = fo.exists() and fn.exists() and sha(fo) == sha(fn)
                c[f"{key}_byte_identical"] = same
                c[f"{key}_bytes"] = fo.stat().st_size if fo.exists() else None
                if key == "nova":
                    nova_ok &= same
                    n_nova += 1
                else:
                    dune_ok &= same
                    n_dune += key == "dune"
        if "dune" in co:   # a DUNE export must have written its index as well
            dune_ok &= (old / f"{name}.dune.hepevt.index.csv").exists() and \
                (new / f"{name}.dune.hepevt.index.csv").exists()
        c["pub_hepevt_identical"] = sha(old / f"{name}.pub.hepevt") == sha(new / f"{name}.pub.hepevt")
        lo = [ln for ln in (old / f"{name}.pub.hepmc3").read_text().splitlines() if "LdmgenVersion" not in ln]
        ln_ = [ln for ln in (new / f"{name}.pub.hepmc3").read_text().splitlines() if "LdmgenVersion" not in ln]
        c["pub_hepmc3_identical_but_version"] = lo == ln_
        pub_info &= c["pub_hepevt_identical"] and c["pub_hepmc3_identical_but_version"]
        s["cases"][name] = c
    ro, rn = json.loads(Path(a.readback_old).read_text()), json.loads(Path(a.readback_new).read_text())
    read_ok = (ro["records"] == rn["records"] and len(ro["records"]) == N_CASES
               and (ro["ldmgen_version"], rn["ldmgen_version"]) == (BASELINE_VERSION, BRANCH_VERSION))
    ex = json.loads(Path(a.extras).read_text())
    s["setup"] = setup
    s["checks"] = {
        "records_identical": rec_ok and all(setup.values()),
        "ldmgen_1_reads_back_identically": read_ok,
        "nova_hepevt_byte_identical": nova_ok and n_nova == N_NOVA,
        "dune_hepevt_byte_identical": dune_ok and n_dune == N_DUNE,
        "frame_round_trip": ex["frames"]["pass"],
        "nce_nucleon_sample": ex["nce_nucleon"]["pass"],
    }
    s["informational"] = {"public_sinks_identical": pub_info}
    s["readback_records"] = len(ro["records"])
    s["extras"] = ex
    s["verdict"] = "identical" if all(s["checks"].values()) else "DIFFERENT"
    Path(a.out).write_text(json.dumps(s, indent=1))
    print(json.dumps({"verdict": s["verdict"], "setup": setup, "checks": s["checks"],
                      "informational": s["informational"]}, indent=1))
    return 0 if s["verdict"] == "identical" else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--card", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--trials", type=int, default=4 * (1 << 16))
    p.add_argument("--weighted", action="store_true")
    p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("produce")
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_produce)
    p = sub.add_parser("readback")
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_readback)
    p = sub.add_parser("extras")
    p.add_argument("--card", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_extras)
    p = sub.add_parser("compare")
    for k in ("--old", "--new", "--readback-old", "--readback-new", "--extras", "--out"):
        p.add_argument(k, required=True)
    p.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
