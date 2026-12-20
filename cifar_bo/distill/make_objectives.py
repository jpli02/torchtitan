"""Objective classes of the cells, by name (import after the boptim checkout is on sys.path)."""
from cells import CELLS
from glue import GlueObjective
from lm import LMObjective
from vision import VisionObjective

FAMILY = {"vision": VisionObjective, "lm": LMObjective, "glue": GlueObjective, "superglue": GlueObjective}
OBJECTIVES = {name: type(f"Distill_{name}", (FAMILY[c.family],), {"cell": c}) for name, c in CELLS.items()}
