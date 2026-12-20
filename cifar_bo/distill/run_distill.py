"""One optimizer on one cell of the diverse data (cells.py), through boptim-agent's own main.py: the six LLM arms, the
warm-started GP-hedge, the trajectory format and the reasoning log are those of the CIFAR runs (cifar_bo/hd/run_hd.py).
Use launch_distill.sh."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hd"))
import run_hd  # noqa: E402  (boptim checkout on sys.path, "openrouter" and "gp_warm" registered, both factories wrapped)

sys.path.insert(0, HERE)
import objective  # noqa: E402
from cells import CELLS  # noqa: E402
from make_objectives import OBJECTIVES  # noqa: E402

run_hd.OBJECTIVES.update(OBJECTIVES)
run_hd.DEFAULT_POINT.update({name: c.default for name, c in CELLS.items()})
objective.OBJECTIVE_REGISTRY.update(OBJECTIVES)

if __name__ == "__main__":
    run_hd.boptim_main.main()
