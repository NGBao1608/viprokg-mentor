"""Repository-level paths shared by every module (single place to change the data location)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
# MKG-W / MKG-Y / DB15K in the MyGO layout (<dataset>/entity2id.tsv, train.txt, ...; tokens/<dataset>-textual.json)
# are not redistributed; place them here or pass the folders on the command line.
EXTERNAL_DIR = ROOT / "data" / "external"
RESULTS_DIR = ROOT / "results"  # small saved results used to build the tables
TABLES_OUT = ROOT / "build" / "tables"  # generated tables
RANKS_DIR = RESULTS_DIR / "ranks"  # per-key rank / dump files of every run (release archive mentor_results.zip)
VIPROKG_INPUTS = RESULTS_DIR / "viprokg_inputs"  # MENTOR input files of ViProKG (release archive mentor_results.zip)
MENTION_EDGES_DIR = ROOT / "data" / "mention_edges"
DATA_DIR = ROOT / "data"
