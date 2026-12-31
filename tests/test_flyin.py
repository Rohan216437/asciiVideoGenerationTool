"""The fly-in intro: characters start large and fly into place."""

import numpy as np

from asciivid import styles
from asciivid.render.ascii import AsciiRenderer
from asciivid.render.flyin import FlyIn
from tests.test_ascii import frame, gradient


def test_characters_fly_in_until_the_picture_stands():
    s = styles.resolve("neon-pink-blue", 1)
    r = AsciiRenderer(s, 540, 500, 70)
    cells = r.to_cells(gradient(r), frame(s))
    fly, still = FlyIn(r, s.seed), r.compose(cells)
    start, middle = fly.compose(cells, 0.0), fly.compose(cells, 1.2)
    assert (np.abs(start.astype(int) - still).max(-1) > 40).mean() > 0.3  # nothing has landed yet
    assert 0.05 < (np.abs(middle.astype(int) - still).max(-1) > 40).mean() < 0.6
    assert (fly.compose(cells, fly.seconds) == still).all() and not fly.active(fly.seconds)  # all landed
    assert (FlyIn(r, s.seed).compose(cells, 1.2) == middle).all()  # the same every time: frame number and seed
