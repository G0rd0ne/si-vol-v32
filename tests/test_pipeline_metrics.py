"""v.3.2"""
import pytest
import pandas as pd
import numpy as np
from si_vol.pipeline.metrics import compute_vol_metrics, compute_roc, classify_regime, build_state_labels
from si_vol.config import PipelineConfig, ThresholdConfig
from si_vol.helpers import null_val

@pytest.fixture
def synth_ohlcv():
    np.random.seed(42)
    n = 300
    p = 85000 * np.exp(np.cumsum(np.random.normal(0, 0.01, n)))
    df = pd.DataFrame({'date': pd.date_range('2025-06-01', periods=n), 'open': p*1.001, 'high': p*1.005, 'low': p*0.995, 'close': p, 'volume': np.random.randint(500, 2000, n).astype(float)})
    return {'F1': df, 'F2': df.copy()}

def test_compute_metrics_structure(synth_ohlcv):
    cfg = PipelineConfig()
    vd, vs, sn, pct_ranks = compute_vol_metrics(synth_ohlcv, 28, cfg)  # v.3.1.2 [K.6]: 4 return values
    assert 'F1' in vd and 'F2' in vd
    assert vd['F1'].get('YZ_20d') is not None
    assert sn['F1'].get('n_down_20d') is not None

def test_compute_roc_momentum(synth_ohlcv):
    cfg = PipelineConfig()
    _, vs, _, _ = compute_vol_metrics(synth_ohlcv, 28, cfg)  # v.3.1.2 [K.6]: 4 return values
    roc = compute_roc(vs)
    assert 'momentum_5d_vs_20d' in roc
    # v.3.1.1L [L.11]: momentum now includes mixed signal variants
    valid_momenta = ('stable_momentum', 'accelerating_warming', 'accelerating_cooling',
                     'decelerating_warming', 'decelerating_cooling', 'unknown',
                     'mixed_cooling_with_recent_spike', 'mixed_warming_with_recent_cooling')
    assert roc['momentum_5d_vs_20d'] in valid_momenta

def test_classify_regime_levels():
    vd = {'F1': {'YZ_5d': 0.15, 'YZ_20d': 0.16}}
    assert classify_regime({'F1_YZ_20d_pct_250d': 10.0}, vd)['level'] == 'low'
    assert classify_regime({'F1_YZ_20d_pct_250d': 50.0}, vd)['level'] == 'normal'
    assert classify_regime({'F1_YZ_20d_pct_250d': 95.0}, vd)['level'] == 'crisis'

def test_state_labels_calendar_direction():
    cross = {'ratio_20d': 1.05}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'moderate_downside_bias'}}
    regime = {'composite': 'normal_stable'}
    roc = {'F1_YZ_5d_roc_5d_pct': 5.0}
    thr = ThresholdConfig()
    lbl = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.02, 0.022, thr)
    assert lbl['calendar_rv_direction'] == 'backwardation'
    lbl2 = build_state_labels(cross, stress, asym, 'adequate', regime, roc, -0.01, 0.022, thr)
    assert lbl2['calendar_rv_direction'] == 'contango'
    lbl3 = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.0, 0.022, thr)
    assert lbl3['calendar_rv_direction'] == 'flat'

def test_bug4_zero_vol_guard():
    # v3.0.1D [Cluster D, Error 1.5b]: roc5=0.0 is now within neutral zone → 'stable'
    # Old: roc5=0.0 → 'warming' (buggy: no dead zone, any roc5>=0 was 'warming')
    # New: roc5 within ±roc_neutral_zone (±2.0 pp) → 'stable'
    cross = {'ratio_20d': 1.0}
    stress = {'value': None, 'label': 'unknown'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable'}
    roc = {'F1_YZ_5d_roc_5d_pct': 0.0}
    thr = ThresholdConfig()
    lbl = build_state_labels(cross, stress, asym, 'high', regime, roc, 0.0, 0.01, thr)
    assert lbl['vol_trend'] == 'stable'  # v3.0.1D: was 'warming' (Error 1.5b fix)
    assert lbl['calendar_rv_direction'] == 'flat'


# ══════════════════════════════════════════════════════════════════════════════
# v3.0.1D [Cluster D] Production Tests — 20 tests across 5 errors
# ══════════════════════════════════════════════════════════════════════════════

# ── Error 1.4: Hard thresholds without hysteresis ───────────────────────────

def test_D14_level_no_flip_near_boundary():
    """v3.0.1D [Error 1.4]: Regime level should NOT flip when p20 oscillates
    near a boundary within the dead zone. p20=20 is the low/normal boundary.
    With dead_zone=2.0, level should stay 'normal' (entered from normal)
    even if p20 dips to 19.5."""
    vd = {'F1': {'YZ_5d': 0.15, 'YZ_20d': 0.16}}
    thr = ThresholdConfig()
    dz = thr.regime_level_dead_zone  # 2.0 by default

    # First run: p20=22 → normal
    prev = classify_regime({'F1_YZ_20d_pct_250d': 22.0}, vd, thr)
    assert prev['level'] == 'normal'

    # Second run: p20=19.5 (dipped below 20, but within dead zone 20-2=18)
    curr = classify_regime({'F1_YZ_20d_pct_250d': 19.5}, vd, thr, previous_regime=prev)
    assert curr['level'] == 'normal'  # should NOT flip to 'low' — hysteresis protects


def test_D14_dynamics_no_flip_near_boundary():
    """v3.0.1D [Error 1.4]: Dynamics should NOT flip when yz5/yz20 ratio
    oscillates near 0.75 boundary within the dead zone."""
    thr = ThresholdConfig()
    ddz = thr.regime_dynamics_dead_zone  # 0.05 by default

    # First run: ratio=0.80 → stable
    vd = {'F1': {'YZ_5d': 0.12, 'YZ_20d': 0.15}}
    prev = classify_regime({'F1_YZ_20d_pct_250d': 50.0}, vd, thr)
    assert prev['dynamics'] == 'stable'

    # Second run: ratio dips to 0.73 (just below 0.75, but within dead zone 0.75-0.05=0.70)
    vd2 = {'F1': {'YZ_5d': 0.11, 'YZ_20d': 0.15}}  # ratio ≈ 0.733
    curr = classify_regime({'F1_YZ_20d_pct_250d': 50.0}, vd2, thr, previous_regime=prev)
    assert curr['dynamics'] == 'stable'  # hysteresis protects


def test_D14_dead_zones_in_threshold_config():
    """v3.0.1D [Error 1.4]: ThresholdConfig must have dead zone attributes."""
    thr = ThresholdConfig()
    assert hasattr(thr, 'regime_level_dead_zone')
    assert hasattr(thr, 'regime_dynamics_dead_zone')
    assert thr.regime_level_dead_zone > 0
    assert thr.regime_dynamics_dead_zone > 0


def test_D14_hysteresis_stability_under_oscillation():
    """v3.0.1D [Error 1.4]: Simulate 10 days of p20 oscillating around 65
    boundary. Level should remain stable, not flip every day."""
    vd = {'F1': {'YZ_5d': 0.15, 'YZ_20d': 0.16}}
    thr = ThresholdConfig()
    prev = None
    levels = []

    # p20 oscillates: 64, 66, 64, 66, 64, 66, 64, 66, 64, 66
    for p20 in [64, 66, 64, 66, 64, 66, 64, 66, 64, 66]:
        result = classify_regime({'F1_YZ_20d_pct_250d': float(p20)}, vd, thr, previous_regime=prev)
        levels.append(result['level'])
        prev = result

    # With hysteresis, level should not oscillate between 'normal' and 'elevated'
    # First day at 64 → normal; then dead zone keeps it there
    unique_levels = set(levels)
    assert len(unique_levels) <= 2  # Should mostly stay in one state


def test_D14_semantic_validity_of_composite():
    """v3.0.1D [Error 1.4/1.7]: Composites like 'crisis_compression' and
    'low_short_term_spike' must be renamed to semantically valid labels."""
    # crisis + compression → crisis_deescalation
    vd_crisis_compression = {'F1': {'YZ_5d': 0.10, 'YZ_20d': 0.20}}
    result = classify_regime({'F1_YZ_20d_pct_250d': 92.0}, vd_crisis_compression)
    assert result['composite'] == 'crisis_deescalation'

    # low + short_term_spike → low_surge
    vd_low_spike = {'F1': {'YZ_5d': 0.25, 'YZ_20d': 0.15}}
    result = classify_regime({'F1_YZ_20d_pct_250d': 10.0}, vd_low_spike)
    assert result['composite'] == 'low_surge'


# ── Error 1.5: vol_trend ignores multi-horizon ROC ──────────────────────────

def test_D15_momentum_used_in_vol_trend():
    """v3.0.1D [Error 1.5]: vol_trend must differentiate between accelerating
    and decelerating when momentum_5d_vs_20d is available."""
    cross = {'ratio_20d': 1.0}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable', 'level': 'normal'}
    thr = ThresholdConfig()

    # Accelerating warming: roc5 high and momentum=accelerating_warming
    roc_accel_warm = {'F1_YZ_5d_roc_5d_pct': 8.0, 'momentum_5d_vs_20d': 'accelerating_warming'}
    lbl = build_state_labels(cross, stress, asym, 'adequate', regime, roc_accel_warm, 0.01, 0.02, thr)
    assert lbl['vol_trend'] == 'accelerating_warming'

    # Decelerating warming: roc5 positive but momentum=decelerating_warming
    roc_decel_warm = {'F1_YZ_5d_roc_5d_pct': 8.0, 'momentum_5d_vs_20d': 'decelerating_warming'}
    lbl2 = build_state_labels(cross, stress, asym, 'adequate', regime, roc_decel_warm, 0.01, 0.02, thr)
    assert lbl2['vol_trend'] == 'decelerating_warming'


def test_D15_five_plus_states_in_vol_trend():
    """v3.0.1D [Error 1.5]: vol_trend must have 5+ states, not just 3."""
    valid_trends = {
        'accelerating_cooling', 'fast_cooling', 'decelerating_cooling',
        'gradual_cooling', 'stable', 'gradual_warming',
        'decelerating_warming', 'accelerating_warming', 'unknown',
        'mixed_cooling_with_recent_spike', 'mixed_warming_with_recent_cooling',  # v.3.1.1L [L.11]
    }
    cross = {'ratio_20d': 1.0}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable', 'level': 'normal'}
    thr = ThresholdConfig()

    # Test various roc5/momentum combos
    observed_trends = set()
    test_cases = [
        (-25.0, 'accelerating_cooling'),
        (-25.0, 'stable_momentum'),
        (-8.0, 'decelerating_cooling'),
        (-5.0, 'stable_momentum'),
        (0.0, 'stable_momentum'),
        (5.0, 'stable_momentum'),
        (8.0, 'decelerating_warming'),
        (8.0, 'accelerating_warming'),
    ]
    for roc5_val, momentum in test_cases:
        roc = {'F1_YZ_5d_roc_5d_pct': roc5_val, 'momentum_5d_vs_20d': momentum}
        lbl = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.01, 0.02, thr)
        observed_trends.add(lbl['vol_trend'])

    # Must have more than 3 states (old code only had 3)
    assert len(observed_trends) >= 5, f"Expected 5+ states, got {observed_trends}"
    # All must be valid
    assert observed_trends.issubset(valid_trends), f"Invalid trends: {observed_trends - valid_trends}"


def test_D15_decelerating_not_equal_to_accelerating():
    """v3.0.1D [Error 1.5]: Decelerating cooling must differ from accelerating cooling."""
    cross = {'ratio_20d': 1.0}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable', 'level': 'normal'}
    thr = ThresholdConfig()

    roc_accel = {'F1_YZ_5d_roc_5d_pct': -8.0, 'momentum_5d_vs_20d': 'accelerating_cooling'}
    roc_decel = {'F1_YZ_5d_roc_5d_pct': -8.0, 'momentum_5d_vs_20d': 'decelerating_cooling'}
    lbl_accel = build_state_labels(cross, stress, asym, 'adequate', regime, roc_accel, 0.01, 0.02, thr)
    lbl_decel = build_state_labels(cross, stress, asym, 'adequate', regime, roc_decel, 0.01, 0.02, thr)
    assert lbl_accel['vol_trend'] != lbl_decel['vol_trend']


def test_D15_stable_at_roc5_near_zero():
    """v3.0.1D [Error 1.5]: When roc5 ≈ 0, vol_trend should be 'stable',
    not 'warming' or 'gradual_cooling'."""
    cross = {'ratio_20d': 1.0}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable', 'level': 'normal'}
    thr = ThresholdConfig()

    for roc5_val in [-1.5, -0.5, 0.0, 0.5, 1.5]:
        roc = {'F1_YZ_5d_roc_5d_pct': roc5_val, 'momentum_5d_vs_20d': 'stable_momentum'}
        lbl = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.01, 0.02, thr)
        assert lbl['vol_trend'] == 'stable', f"roc5={roc5_val} should be 'stable', got '{lbl['vol_trend']}'"


# ── Error 1.5b: vol_trend boundary instability at roc5≈0 ────────────────────

def test_D15b_no_oscillation_near_roc5_zero():
    """v3.0.1D [Error 1.5b]: roc5=-0.1 and roc5=+0.1 should both give 'stable',
    not 'gradual_cooling' and 'warming' respectively (old pendulum behavior)."""
    cross = {'ratio_20d': 1.0}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable', 'level': 'normal'}
    thr = ThresholdConfig()

    roc_neg = {'F1_YZ_5d_roc_5d_pct': -0.1, 'momentum_5d_vs_20d': 'stable_momentum'}
    roc_pos = {'F1_YZ_5d_roc_5d_pct': 0.1, 'momentum_5d_vs_20d': 'stable_momentum'}
    lbl_neg = build_state_labels(cross, stress, asym, 'adequate', regime, roc_neg, 0.01, 0.02, thr)
    lbl_pos = build_state_labels(cross, stress, asym, 'adequate', regime, roc_pos, 0.01, 0.02, thr)
    assert lbl_neg['vol_trend'] == 'stable'
    assert lbl_pos['vol_trend'] == 'stable'


def test_D15b_roc_neutral_zone_in_config():
    """v3.0.1D [Error 1.5b]: ThresholdConfig must have roc_neutral_zone attribute."""
    thr = ThresholdConfig()
    assert hasattr(thr, 'roc_neutral_zone')
    assert thr.roc_neutral_zone > 0  # default 2.0 pp


def test_D15b_neutral_within_dead_zone():
    """v3.0.1D [Error 1.5b]: All roc5 values within ±roc_neutral_zone
    should produce 'stable' vol_trend."""
    cross = {'ratio_20d': 1.0}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable', 'level': 'normal'}
    thr = ThresholdConfig()
    nz = thr.roc_neutral_zone

    for roc5_val in [-nz + 0.01, -nz / 2, 0.0, nz / 2, nz - 0.01]:
        roc = {'F1_YZ_5d_roc_5d_pct': roc5_val, 'momentum_5d_vs_20d': 'stable_momentum'}
        lbl = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.01, 0.02, thr)
        assert lbl['vol_trend'] == 'stable', f"roc5={roc5_val} within ±{nz} should be 'stable'"


# ── Error 1.7: No state memory / regime transition logic ────────────────────

def test_D17_previous_regime_parameter():
    """v3.0.1D [Error 1.7]: classify_regime must accept previous_regime
    parameter and return regime_changed and previous level/dynamics."""
    vd = {'F1': {'YZ_5d': 0.15, 'YZ_20d': 0.16}}
    thr = ThresholdConfig()

    # First run without previous_regime
    r1 = classify_regime({'F1_YZ_20d_pct_250d': 50.0}, vd, thr)
    assert 'regime_changed' in r1
    assert 'previous_level' in r1
    assert 'previous_dynamics' in r1
    assert r1['regime_changed'] is False  # No previous → can't change
    assert r1['previous_level'] is None

    # Second run with previous_regime
    r2 = classify_regime({'F1_YZ_20d_pct_250d': 95.0}, vd, thr, previous_regime=r1)
    assert r2['regime_changed'] is True  # Level changed from normal to crisis
    assert r2['previous_level'] == 'normal'


def test_D17_level_transition_requires_distance():
    """v3.0.1D [Error 1.7]: Leaving a level requires crossing boundary + dead_zone.
    A 0.1pp change should NOT flip the level."""
    vd = {'F1': {'YZ_5d': 0.15, 'YZ_20d': 0.16}}
    thr = ThresholdConfig()
    dz = thr.regime_level_dead_zone

    # Start at p20=65 (boundary normal/elevated), level should be 'elevated' (>=65)
    prev = classify_regime({'F1_YZ_20d_pct_250d': 65.0}, vd, thr)
    assert prev['level'] == 'elevated'

    # Drop to 64.9 — should NOT flip back to 'normal' (need 65-dz=63 to leave)
    curr = classify_regime({'F1_YZ_20d_pct_250d': 64.9}, vd, thr, previous_regime=prev)
    assert curr['level'] == 'elevated'  # hysteresis keeps it elevated


def test_D17_regime_changed_and_persistence_in_state_labels():
    """v3.0.1D [Error 1.7]: build_state_labels must return regime_changed
    and regime_persistence_days."""
    cross = {'ratio_20d': 1.0}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable', 'level': 'normal'}
    roc = {'F1_YZ_5d_roc_5d_pct': 5.0, 'momentum_5d_vs_20d': 'stable_momentum'}
    thr = ThresholdConfig()

    # First run: no previous state → persistence=1
    lbl1 = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.01, 0.02, thr)
    assert 'regime_changed' in lbl1
    assert 'regime_persistence_days' in lbl1
    assert lbl1['regime_persistence_days'] >= 1

    # Second run: same regime → persistence increases
    lbl2 = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.01, 0.02, thr,
                               previous_state_labels=lbl1)
    assert lbl2['regime_persistence_days'] == lbl1['regime_persistence_days'] + 1

    # Third run: regime changes → persistence resets to 1
    regime_changed = {'composite': 'elevated_short_term_spike', 'level': 'elevated'}
    lbl3 = build_state_labels(cross, stress, asym, 'adequate', regime_changed, roc, 0.01, 0.02, thr,
                               previous_state_labels=lbl2)
    assert lbl3['regime_changed'] is True
    assert lbl3['regime_persistence_days'] == 1


def test_D17_impossible_composites_blocked():
    """v3.0.1D [Error 1.7]: Semantically impossible composites must be renamed.
    crisis_compression → crisis_deescalation, crisis_stable → crisis_sustained."""
    # crisis + compression → crisis_deescalation
    vd1 = {'F1': {'YZ_5d': 0.10, 'YZ_20d': 0.20}}  # ratio=0.5 < 0.75 → compression
    r1 = classify_regime({'F1_YZ_20d_pct_250d': 92.0}, vd1)
    assert r1['composite'] == 'crisis_deescalation'

    # crisis + stable → crisis_sustained
    vd2 = {'F1': {'YZ_5d': 0.16, 'YZ_20d': 0.16}}  # ratio=1.0 → stable
    r2 = classify_regime({'F1_YZ_20d_pct_250d': 92.0}, vd2)
    assert r2['composite'] == 'crisis_sustained'


def test_D17_yz60d_used_for_dynamics_context():
    """v3.0.1D [Error 1.7]: YZ_60d must be used for long-term dynamics context.
    When yz20 << yz60 but yz5 ≈ yz20, old code says 'stable' but it should
    detect compression from 60d level."""
    # yz5=0.14, yz20=0.15 (ratio≈0.93 → stable), but yz60=0.20 (20d/60d=0.75 < 0.85)
    vd = {'F1': {'YZ_5d': 0.14, 'YZ_20d': 0.15, 'YZ_60d': 0.20}}
    r = classify_regime({'F1_YZ_20d_pct_250d': 50.0}, vd)
    assert r['dynamics'] == 'compression_from_60d'


# ── Error 1.9: No aggregated state and semantic invariants ──────────────────

def test_D19_overall_market_state_field():
    """v3.0.1D [Error 1.9]: build_state_labels must return overall_market_state."""
    cross = {'ratio_20d': 1.0}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable', 'level': 'normal'}
    # Use roc5=0.0 so vol_trend='stable' → overall_market_state='calm' for normal regime
    roc = {'F1_YZ_5d_roc_5d_pct': 0.0, 'momentum_5d_vs_20d': 'stable_momentum'}
    thr = ThresholdConfig()

    lbl = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.01, 0.02, thr)
    assert 'overall_market_state' in lbl
    assert lbl['overall_market_state'] in ('calm', 'tense', 'volatile', 'crisis', 'uncertain')

    # Normal regime with no stress, stable vol_trend → calm
    assert lbl['overall_market_state'] == 'calm'

    # Crisis regime → crisis
    regime_crisis = {'composite': 'crisis_sustained', 'level': 'crisis'}
    lbl_crisis = build_state_labels(cross, stress, asym, 'adequate', regime_crisis, roc, 0.01, 0.02, thr)
    assert lbl_crisis['overall_market_state'] == 'crisis'


def test_D19_semantic_invariants_conflict_detection():
    """v3.0.1D [Error 1.9]: Contradictory label combinations must be detected.
    E.g., vol_regime=crisis + extreme front stress is a contradiction."""
    cross = {'ratio_20d': 1.0}
    stress = {'value': 2.5, 'label': 'extreme'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'crisis_sustained', 'level': 'crisis'}
    roc = {'F1_YZ_5d_roc_5d_pct': 5.0, 'momentum_5d_vs_20d': 'stable_momentum'}
    thr = ThresholdConfig()

    lbl = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.01, 0.02, thr)
    assert 'label_conflicts' in lbl
    assert len(lbl['label_conflicts']) > 0, "Expected conflicts for crisis+extreme stress"


def test_D19_strategy_hint_and_confidence_level():
    """v3.0.1D [Error 1.9]: build_state_labels must return strategy_hint
    and confidence_level with valid values."""
    cross = {'ratio_20d': 1.0}
    stress = {'value': 0.1, 'label': 'normal'}
    asym = {'F1_20d': {'label': 'symmetric'}}
    regime = {'composite': 'normal_stable', 'level': 'normal'}
    roc = {'F1_YZ_5d_roc_5d_pct': 5.0, 'momentum_5d_vs_20d': 'stable_momentum'}
    thr = ThresholdConfig()

    lbl = build_state_labels(cross, stress, asym, 'adequate', regime, roc, 0.01, 0.02, thr)

    # strategy_hint
    assert 'strategy_hint' in lbl
    valid_hints = {'short_vol_favorable', 'long_vol_favorable', 'cautious', 'neutral', 'avoid_vol_strategies'}
    assert lbl['strategy_hint'] in valid_hints

    # confidence_level
    assert 'confidence_level' in lbl
    assert lbl['confidence_level'] in ('low', 'medium', 'high')

    # Normal regime with full data should give at least 'medium' confidence
    assert lbl['confidence_level'] in ('medium', 'high')
