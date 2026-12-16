from src.knapsack import ITEMS, CAPACITY, greedy, brute_force, dynamic_programming, totals

def test_exact_algorithms_agree():
    brute = brute_force(ITEMS, CAPACITY)
    dp = dynamic_programming(ITEMS, CAPACITY)
    assert brute[1:] == dp[1:]

def test_capacity_constraint_for_all_greedy_strategies():
    for strategy in ("value", "lightest", "density"):
        indices, weight, value = greedy(ITEMS, CAPACITY, strategy)
        assert weight <= CAPACITY
        assert totals(ITEMS, indices) == (weight, value)

def test_selected_items_are_unique():
    indices, _, _ = dynamic_programming(ITEMS, CAPACITY)
    assert len(indices) == len(set(indices))

def test_zero_capacity():
    assert brute_force(ITEMS, 0)[1:] == (0, 0)
    assert dynamic_programming(ITEMS, 0)[1:] == (0, 0)

def test_capacity_larger_than_total_weight():
    total_weight = sum(x.weight for x in ITEMS)
    indices, weight, value = dynamic_programming(ITEMS, total_weight + 1)
    assert len(indices) == len(ITEMS)
    assert weight == total_weight
    assert value == sum(x.value for x in ITEMS)
