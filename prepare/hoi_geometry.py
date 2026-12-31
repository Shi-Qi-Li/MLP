"""Per-link object geometry shared by every HOI dataset: surface keypoints and BPS.

Everything is expressed in the object's rest pose, in the base link's axes and in meters.
"""
import numpy as np
from scipy.spatial import cKDTree

NUM_BASIS = 512
NUM_SURFACE = 20000


def basis_points(num=NUM_BASIS, seed=0):
    """Fixed basis: points uniformly distributed in the unit ball."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(num, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return direction * rng.random((num, 1)) ** (1 / 3)


def sample_surface(verts, faces, num=NUM_SURFACE, seed=0):
    """Area-weighted random points on a triangle mesh."""
    rng = np.random.default_rng(seed)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    f = rng.choice(len(faces), size=num, p=area / area.sum())
    u, v = np.sqrt(rng.random((num, 1))), rng.random((num, 1))
    return (1 - u) * a[f] + u * (1 - v) * b[f] + u * v * c[f]


def link_bps(points):
    """Distance from each basis point to the link's surface, the link scaled to the unit ball.

    The scaling keeps small links as detailed as large ones. The link's real size and place are
    not lost: its surface keypoints are metric.
    """
    points = points - points.mean(0)
    points = points / np.linalg.norm(points, axis=1).max()
    return cKDTree(points).query(basis_points())[0].astype(np.float32)


def link_keypoints(verts, num=3):
    """Farthest point sampling on the link's vertices in the rest pose, as in "Surface Keypoint
    Representation for Multi-Object and Articulated Human-Object Interaction Generation"
    (arXiv 2608.03158). Three non-collinear points determine the pose of a rigid link.

    The paper leaves the first point open; here it is the vertex farthest from the centroid.
    """
    keypoints = [verts[np.argmax(np.linalg.norm(verts - verts.mean(0), axis=1))]]
    dist = np.full(len(verts), np.inf)
    while len(keypoints) < num:
        dist = np.minimum(dist, np.linalg.norm(verts - keypoints[-1], axis=1))
        keypoints.append(verts[np.argmax(dist)])
    return np.stack(keypoints).astype(np.float32)
