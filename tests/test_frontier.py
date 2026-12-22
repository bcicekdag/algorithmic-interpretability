from a5frontier.evaluate import frontier, frontiers, plateau_status


def test_all_above_threshold_gives_L():
    assert frontier([1.0] * 16, 16, 0.99) == 16
    assert frontier([0.995] * 64, 32, 0.99) == 32


def test_dip_at_position_5_gives_4():
    acc = [1.0] * 16
    acc[4] = 0.98  # position 5
    assert frontier(acc, 16, 0.99) == 4


def test_failing_at_position_1_gives_0():
    acc = [1.0] * 16
    acc[0] = 0.5
    assert frontier(acc, 16, 0.99) == 0


def test_recovery_after_dip_does_not_count():
    acc = [1.0, 1.0, 0.9, 1.0, 1.0, 1.0]
    assert frontier(acc, 6, 0.99) == 2


def test_positions_past_L_are_ignored():
    acc = [1.0] * 8 + [0.0] * 8
    assert frontier(acc, 8, 0.99) == 8
    acc2 = [1.0] * 8 + [1.0] * 8
    assert frontier(acc2, 8, 0.99) == 8


def test_threshold_is_inclusive_and_three_thresholds():
    acc = [1.0, 0.999, 0.99, 0.95, 0.85]
    assert frontiers(acc, 5, [0.9, 0.99, 0.999]) == {"0.9": 4, "0.99": 3, "0.999": 2}


def test_plateau_rule():
    flat = [(2000 * i, 9, 0.95) for i in range(12)]
    assert plateau_status(flat, window=10, acc_tol=0.002) == ("plateaued", 0)
    # Frontier moved inside the window.
    moved = flat[:-1] + [(22000, 10, 0.95)]
    assert plateau_status(moved, window=10, acc_tol=0.002) == ("rising", 22000)
    # Accuracy still drifting.
    drift = [(2000 * i, 9, 0.95 + 0.001 * i) for i in range(12)]
    assert plateau_status(drift, window=10, acc_tol=0.002)[0] == "rising"
    # Too few evaluations to call it.
    assert plateau_status(flat[:5], window=10, acc_tol=0.002)[0] == "rising"
    # Last change is the start of the final constant run.
    hist = [(0, 0, 0.1), (2000, 3, 0.5), (4000, 3, 0.5), (6000, 5, 0.6)] + \
           [(6000 + 2000 * i, 5, 0.6) for i in range(1, 11)]
    assert plateau_status(hist, window=10, acc_tol=0.002) == ("plateaued", 6000)
