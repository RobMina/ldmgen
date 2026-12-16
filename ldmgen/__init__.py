"""ldmgen: the light-dark-matter source -> flux -> interaction layer. A generator-neutral LDM event record
(ldmgen/1 HDF5; ldmgen/1.1 for exposures in fb-1), production sources, beam frames and line-of-sight placements, a
detector registry, adapters, HepMC3/LdmHepMC public interchange, HEPEVT sinks, and comparisons across BdNMC,
MadDump, PETITE, G4DarkBreM, DMG4."""
__version__ = "0.2.0"

from .record import SCHEMA, SCHEMA_1_1, SCHEMAS, EventRecord, Model, RunMeta  # noqa: E402,F401
