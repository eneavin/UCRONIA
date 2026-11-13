import ast
import os
import pathlib
import random
import subprocess
import sys

from ucronia.backends import MockBackend, ScoringRequest
from ucronia.context import ContextReader
from ucronia.decision import render_prompt
from ucronia.sims.hello import HelloWorkload
from ucronia.sims.registry import REGISTRY
from ucronia.types import DecisionKey, Intervention, PartitionRead, PointRead

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "ucronia"


def test_mock_backend_is_deterministic_and_batch_invariant():
    b = MockBackend()
    reqs = [ScoringRequest(f"prompt {i}", ("A", "B", "C")) for i in range(20)]
    one_by_one = [b.score([r])[0] for r in reqs]
    shuffled = reqs[:]
    random.Random(0).shuffle(shuffled)
    batched = dict(zip(shuffled, b.score(shuffled)))
    assert one_by_one == [batched[r] for r in reqs]
    for res in one_by_one:
        assert abs(sum(2.718281828459045 ** x for x in res.logprobs) - 1) < 1e-9


def test_hello_workload_contract(dict_view):
    w = HelloWorkload({"num_agents": 5, "seed": 1})
    view = dict_view(w.tables(), w.initial_rows())
    reader = ContextReader(view)
    req = w.prepare(DecisionKey(0, 2, "main"), reader)
    assert req.option_ids == ("left", "right")
    assert reader.close() == {PointRead("agent", (2,)), PartitionRead("crowd", None)}
    writes = w.transition(0, {DecisionKey(0, a, "main"): "left" for a in w.agents()}, view)
    assert {(x.table, x.key) for x in writes} >= {("crowd", ("left",)), ("agent", (0,))}
    assert isinstance(w.sample_intervention(random.Random(0), 3), Intervention)


_RENDER_SNIPPET = """
from ucronia.context import ContextReader
from ucronia.decision import render_prompt
from ucronia.sims.hello import HelloWorkload
from ucronia.types import DecisionKey
import sys; sys.path.insert(0, {tests!r})
from conftest import DictView
w = HelloWorkload({{"num_agents": 7, "seed": 3}})
v = DictView(w.tables(), w.initial_rows())
print(render_prompt(w.prepare(DecisionKey(0, 4, "main"), ContextReader(v))))
"""


def test_rendering_is_stable_across_processes():
    tests = str(pathlib.Path(__file__).parent)
    outs = set()
    for hashseed in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hashseed}
        out = subprocess.run(
            [sys.executable, "-c", _RENDER_SNIPPET.format(tests=tests)],
            env=env, capture_output=True, text=True, check=True,
        ).stdout
        outs.add(out)
    assert len(outs) == 1 and "Options:" in outs.pop()


def test_engine_does_not_import_concrete_workloads():
    allowed = {"base"}
    for path in (SRC / "engine").glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "sims" in node.module:
                mod = node.module.split(".")[-1]
                assert mod in allowed, f"{path.name} imports sims.{mod}"


def test_registry_lists_all_workloads():
    assert set(REGISTRY) == {"hello", "commute", "opinion", "market", "memory"}
