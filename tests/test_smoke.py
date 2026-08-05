import tempfile
from pathlib import Path

import networkx as nx
import torch

from runcsp.csp import CSP_Instance, Constraint_Language
from runcsp.models import RUN_CSP


def test_baseline_forward() -> None:
    with tempfile.TemporaryDirectory(prefix="runcsp_smoke_") as directory:
        graph = nx.Graph([(0, 1), (1, 2), (0, 2)])
        language = Constraint_Language.get_coloring_language(2)
        instance = CSP_Instance.graph_to_csp_instance(graph, language, "NEQ")
        model = RUN_CSP(str(Path(directory) / "model"), language, state_size=16, device="cpu")
        clauses, degrees = model._instance_to_tensors(instance, model._device)
        output = model.forward(clauses, degrees, instance.n_variables, instance.n_clauses, 3)
        assert output["phi"].shape == (3, 3, 2)
        assert torch.allclose(output["phi"].sum(dim=2), torch.ones((3, 3)), atol=1e-5)
        assert torch.isfinite(output["conflict_ratio"])


if __name__ == "__main__":
    test_baseline_forward()
    print("Baseline smoke test passed.")
