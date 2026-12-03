"""Static terrain: LearningRLlab's boxes field (``BOXES_TERRAIN_CFG``) as MuJoCo box geoms.

0.5 m square boxes, each top at a uniform random height in +-5 cm, over +-HALF_SIZE in x and y, with the MJCF's ground
plane lowered to the lowest box top so walking off the field is a curb, not a fall. Box geoms rather than a height
field: exact vertical edges, and MJWarp collides mesh feet with them several times faster. Kept free of LearningRLsim
imports: LearningRLjax's training scene loads this file by path, so both build the same field from the same seed.
"""

from __future__ import annotations

import numpy as np

TERRAINS = ("flat", "boxes")
BOX_WIDTH = 0.5
MAX_HEIGHT = 0.05
HALF_SIZE = 10.0
BOX_DEPTH = 0.5


def boxes_heights(seed: int = 0) -> np.ndarray:
    """(n, n) box top heights in m; box [i, j] spans y in -HALF_SIZE + BOX_WIDTH * [i, i + 1], x likewise with j."""
    n = round(2 * HALF_SIZE / BOX_WIDTH)
    return np.random.default_rng(seed).uniform(-MAX_HEIGHT, MAX_HEIGHT, (n, n))


def add_terrain(spec, terrain: str, seed: int = 0) -> None:
    """Add ``terrain`` to the MJCF's worldbody ("flat": no-op); its geoms copy the ground plane's contact params."""
    if terrain == "flat":
        return
    if terrain != "boxes":
        raise ValueError(f"terrain {terrain!r}: expected one of {TERRAINS}")
    import mujoco

    planes = [g for g in spec.worldbody.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]
    if len(planes) != 1:
        raise ValueError(f"expected one ground plane in the MJCF, found {len(planes)}")
    plane = planes[0]
    plane.pos = [plane.pos[0], plane.pos[1], -MAX_HEIGHT]
    h = boxes_heights(seed)
    half = BOX_WIDTH / 2
    for i, j in np.ndindex(h.shape):
        shade = 0.3 + 0.4 * (h[i, j] + MAX_HEIGHT) / (2 * MAX_HEIGHT)
        spec.worldbody.add_geom(
            name=f"box_{i}_{j}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[half, half, BOX_DEPTH / 2],
            pos=[-HALF_SIZE + (j + 0.5) * BOX_WIDTH, -HALF_SIZE + (i + 0.5) * BOX_WIDTH, h[i, j] - BOX_DEPTH / 2],
            contype=plane.contype,
            conaffinity=plane.conaffinity,
            condim=plane.condim,
            friction=plane.friction,
            solref=plane.solref,
            solimp=plane.solimp,
            rgba=[shade, shade, shade, 1.0],
        )


def ground_z(heights: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Terrain top under world xy (..., 2): the box's height, or the lowered plane outside the field."""
    ij = np.floor((np.asarray(xy)[..., ::-1] + HALF_SIZE) / BOX_WIDTH).astype(int)
    inside = ((ij >= 0) & (ij < heights.shape[0])).all(-1)
    ij = np.clip(ij, 0, heights.shape[0] - 1)
    return np.where(inside, heights[ij[..., 0], ij[..., 1]], -MAX_HEIGHT)
