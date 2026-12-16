# D1 parity (ldmgen 0.2.0 against 0.1.1)

`criteria.json` fixes the checks before any output. `parity.py` runs the same inputs through the baseline (b2098f1)
and this branch, each in its own process with that ldmgen first on `PYTHONPATH`, then compares the outputs without
importing ldmgen. The inputs are private experiment campaign outputs; they and every record or export made from them
stay in private storage. Only the verdict, pass/fail per check and counts are reported.

```bash
python parity.py prepare  --card ../../tests/data/generic_mb_pi0_m005.dat --out WORK/generic_port.h5
PYTHONPATH=<baseline>:<chains> python parity.py produce --cases CASES.json --out WORK/old
PYTHONPATH=<branch>:<chains>   python parity.py produce --cases CASES.json --out WORK/new
PYTHONPATH=<baseline>:<chains> python parity.py readback --dir WORK/old --out WORK/readback_old.json
PYTHONPATH=<branch>:<chains>   python parity.py readback --dir WORK/old --out WORK/readback_new.json
PYTHONPATH=<branch>:<chains>   python parity.py extras --card ../../tests/data/generic_mb_pi0_m005.dat --out WORK/extras.json
python parity.py compare --old WORK/old --new WORK/new --readback-old WORK/readback_old.json \
    --readback-new WORK/readback_new.json --extras WORK/extras.json --out WORK/summary.json
```

`<chains>`: bdnmc-nova, bdnmc-dune and the bdnmc-jax port at the commits pinned in `pyproject.toml`'s `chains` extra.

`compare` also checks that the run is the intended one: the baseline reports ldmgen 0.1.1 and the branch 0.2.0 (in
`produce`, `readback` and every record's `ldmgen_version`), both sides have the same four cases, two NOvA exports and
one DUNE export, and each DUNE export wrote its index file. The `extras` step builds its NCE_nucleon record with
`bdnmc.from_jax_result`, so the in-memory adapter path is covered as well as the HDF5 one.
