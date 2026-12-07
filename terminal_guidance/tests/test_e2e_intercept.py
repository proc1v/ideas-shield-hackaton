"""End-to-end closed-loop intercept tests (terminal-only & full ground launch)."""

from pathlib import Path

from sim.world import load_yaml, run_simulation


ROOT = Path(__file__).resolve().parent.parent


def test_terminal_only_molniya_intercept():
    cfg = load_yaml(ROOT / "configs/scenarios/molniya_terminal_only.yaml")
    res = run_simulation(cfg)
    assert res.optical_lock_pct_terminal >= 85.0
    assert res.cpa_m <= 1.2, f"Terminal CPA too large: {res.cpa_m:.3f} m"
    assert res.hit


def test_full_ground_to_echelon_molniya_intercept():
    cfg = load_yaml(ROOT / "configs/scenarios/molniya_perp_350.yaml")
    res = run_simulation(cfg)
    assert res.max_speed_kmh >= 300.0
    assert res.optical_lock_pct_terminal >= 80.0
    assert res.cpa_m <= 1.2, f"Full mission CPA too large: {res.cpa_m:.3f} m"
    assert res.hit
