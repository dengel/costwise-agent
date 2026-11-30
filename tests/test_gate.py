import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from gate import case_hash, compare_costs, dataset_hash  # noqa: E402


def task(name, cost, inp=None, tools=None, hashed=True):
    c = {"name": name, "input": inp or f"question {name}", "expected_tools": tools or [{"name": "lookup_order"}]}
    row = {"name": name, "input": c["input"], "cost_usd": cost}
    if hashed:
        row["hash"] = case_hash(c)
    return row


def run(*cases):
    return {"git_sha": "abc1234", "cases": list(cases)}


def test_added_tasks_do_not_trip_the_gate():
    base = run(task("a", 0.001), task("b", 0.001))
    now = run(task("a", 0.001), task("b", 0.001), task("hard", 0.05), task("harder", 0.05))
    r = compare_costs(base, now)
    assert r["passed"] and r["matched"] == 2 and r["change"] == 0
    assert {u["name"] for u in r["unmatched"]} == {"hard", "harder"}


def test_summed_regression_fails():
    r = compare_costs(run(task("a", 0.010), task("b", 0.010)), run(task("a", 0.013), task("b", 0.013)))
    assert not r["passed"] and "+30%" in r["failures"][0]


def test_single_task_regression_fails_even_when_sum_is_fine():
    base = run(task("big", 0.100), task("small", 0.001))
    now = run(task("big", 0.098), task("small", 0.0035))  # sum +0.5%, small task 3.5x and +$0.0025
    r = compare_costs(base, now)
    assert not r["passed"] and r["failures"] == ["task small cost 3.5x baseline ($0.001000 -> $0.003500)"]


def test_tiny_task_doubling_under_floor_passes():
    base = run(task("big", 0.100), task("tiny", 0.0002))
    now = run(task("big", 0.100), task("tiny", 0.0006))  # 3x but only +$0.0004
    assert compare_costs(base, now)["passed"]


def test_changed_task_definition_is_excluded():
    base = run(task("a", 0.001), task("b", 0.001))
    now = run(task("a", 0.001), task("b", 0.050, inp="a different question"))
    r = compare_costs(base, now)
    assert r["passed"] and r["matched"] == 1
    assert r["unmatched"] == [{"name": "b", "why": "task definition changed, no baseline"}]


def test_baseline_without_hashes_matches_on_input():
    base = run(task("a", 0.001, hashed=False), task("b", 0.001, hashed=False))
    now = run(task("a", 0.001), task("b", 0.001, inp="  QUESTION   b "))
    r = compare_costs(base, now)
    assert r["matched"] == 2 and r["passed"]


def test_hash_ignores_whitespace_and_case_but_not_tools():
    a = {"input": "Where is ORD-1?", "expected_tools": [{"name": "lookup_order"}]}
    assert case_hash(a) == case_hash({**a, "input": "  where IS   ord-1? "})
    assert case_hash(a) != case_hash({**a, "expected_tools": [{"name": "search_kb"}]})
    assert dataset_hash([{"name": "x", **a}]) != dataset_hash([{"name": "y", **a}])


def test_movers_sorted_by_absolute_change():
    base = run(task("a", 0.010), task("b", 0.010), task("c", 0.010), task("d", 0.010))
    now = run(task("a", 0.011), task("b", 0.006), task("c", 0.0105), task("d", 0.010))
    assert [m["name"] for m in compare_costs(base, now)["movers"]] == ["b", "a", "c"]
