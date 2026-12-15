import random

import pytest

from asciivid import styles
from asciivid.config import StylesCfg


def test_enough_presets_ship():
    assert len(styles.presets()) >= 10
    assert {"neon-pink-blue", "matrix-green", "sunset-duotone", "ice", "vhs-glitch", "mono-paper", "blocks", "binary",
            "dense-classic", "lyric-letters"} <= set(styles.presets())


def test_seeds_vary_a_preset_reproducibly():
    a, b, c = (styles.resolve("neon-pink-blue", n) for n in (1, 1, 2))
    assert a == b and a != c
    assert a.effects["pulse"]["amount"] != c.effects["pulse"]["amount"]
    assert styles.presets()["neon-pink-blue"].seed == 0  # the preset itself is never changed


def test_auto_avoids_recent_styles():
    names = list(styles.presets())
    cfg, rng = StylesCfg(avoid_last=5), random.Random(0)
    for _ in range(50):
        assert styles.choose(cfg, names[:5], rng=rng)[0] not in names[:5]
    picks = styles.choose(cfg, names[:5], rng=rng, count=3)
    assert len(set(picks)) == 3
    everything = StylesCfg(avoid_last=50)
    assert len(styles.choose(everything, names, rng=rng, count=3)) == 3


def test_learning_favours_views_but_still_explores():
    cfg, rng = StylesCfg(learn_from_views=True, epsilon=0.3, avoid_last=0), random.Random(1)
    picks = [styles.choose(cfg, [], {"ice": 10.0, "blocks": 999.0}, rng)[0] for _ in range(300)]
    assert 0.6 < picks.count("blocks") / 300 < 0.85
    assert len(set(picks)) > 5


def test_unknown_style():
    with pytest.raises(ValueError, match="available"):
        styles.resolve("nope", 1)
