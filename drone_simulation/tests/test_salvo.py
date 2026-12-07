"""Phase A salvo: paired multi-target engagements."""

import dataclasses

import numpy as np
import pytest

from config import DEFAULT_CONFIG, SALVO_CONFIG, SalvoConfig, TargetConfig
from simulation.salvo import run_salvo


def test_salvo_engages_every_pair():
    res = run_salvo(SALVO_CONFIG, DEFAULT_CONFIG)
    assert len(res.engagements) == 2
    for eng in res.engagements:
        assert eng.interceptor.intercept
        assert eng.interceptor.miss_distance_m <= eng.interceptor.config.capture_radius_m


def test_salvo_targets_are_independent():
    res = run_salvo(SALVO_CONFIG, DEFAULT_CONFIG)
    t1, t2 = res.engagements
    assert not np.allclose(t1.truth.positions[0], t2.truth.positions[0])
    # each target runs its own radar chain: independent noise realisations
    assert not np.allclose(t1.track.states[10], t2.track.states[10])


def test_salvo_launches_are_staggered():
    res = run_salvo(SALVO_CONFIG, DEFAULT_CONFIG)
    t1 = res.engagements[0].interceptor.trajectory.times[0]
    t2 = res.engagements[1].interceptor.trajectory.times[0]
    assert t2 > t1


def test_salvo_config_validates_pairing():
    with pytest.raises(ValueError):
        SalvoConfig(targets=(TargetConfig(),), interceptors=())
    with pytest.raises(ValueError):
        SalvoConfig(targets=(), interceptors=())


def test_salvo_run_is_deterministic():
    a = run_salvo(SALVO_CONFIG, DEFAULT_CONFIG)
    b = run_salvo(SALVO_CONFIG, DEFAULT_CONFIG)
    for ea, eb in zip(a.engagements, b.engagements):
        np.testing.assert_array_equal(ea.interceptor.trajectory.states, eb.interceptor.trajectory.states)


def test_salvo_honours_guidance_source():
    """Phase A works in realistic mode too: track-guided pairs still hit."""
    realistic = dataclasses.replace(DEFAULT_CONFIG,
        interceptor=dataclasses.replace(DEFAULT_CONFIG.interceptor, guidance_source="track"))
    res = run_salvo(SALVO_CONFIG, realistic)
    for eng in res.engagements:
        assert eng.interceptor.intercept
