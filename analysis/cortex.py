import matplotlib
import mne
import numpy as np
import pyvista as pv
from PIL import Image
from scipy.spatial import cKDTree

from spatta.config import GRID

pv.OFF_SCREEN = True
VIEWS = {"lateral": {0: (-1, 0, 0), 1: (1, 0, 0)}, "medial": {0: (1, 0, 0), 1: (-1, 0, 0)},
         "ventral": {0: (0, 0, -1), 1: (0, 0, -1)}}
_cache = {}


def hemisphere(h):
    if h not in _cache:
        fs = mne.datasets.fetch_fsaverage().parent / "fsaverage"
        src = mne.read_source_spaces(fs / "bem/fsaverage-ico-5-src.fif", verbose="error")
        hemi = ("lh", "rh")[h]
        rr, tri = mne.read_surface(fs / f"surf/{hemi}.inflated")
        sph, _ = mne.read_surface(fs / f"surf/{hemi}.sphere")
        curv = mne.surface.read_curvature(fs / f"surf/{hemi}.curv", binary=False)
        n5 = len(src[0]["vertno"])
        sel = GRID[(GRID >= n5) == bool(h)] - (n5 if h else 0)
        dist, nn = cKDTree(sph[src[h]["vertno"][sel]]).query(sph, k=12)
        idx = np.where((GRID >= n5) == bool(h))[0]
        w = np.exp(-(dist / 9.0) ** 2)
        _cache[h] = (rr, tri, curv, idx[nn], w / w.sum(1, keepdims=True))
    return _cache[h]


def render(values, hemi, view, cmap="YlOrRd", vmin=0.0, vmax=1.0, thr=0.0, size=(800, 600)):
    rr, tri, curv, nn, w = hemisphere(hemi)
    v = (values[nn] * w).sum(1)
    base = np.where(curv > 0, 0.55, 0.78)[:, None] * np.ones(3)
    t = np.clip((v - vmin) / (vmax - vmin), 0, 1)
    col = np.where((v > thr)[:, None], matplotlib.colormaps[cmap](t)[:, :3], base)
    mesh = pv.PolyData(rr, np.c_[np.full(len(tri), 3), tri].ravel())
    mesh["c"] = (col * 255).astype(np.uint8)
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    p.add_mesh(mesh, scalars="c", rgb=True, smooth_shading=True, specular=0.15, ambient=0.25)
    d, c = np.array(VIEWS[view][hemi], float), rr.mean(0)
    p.camera_position = [tuple(c + 400 * d), tuple(c), (-1, 0, 0) if view == "ventral" else (0, 0, 1)]
    p.reset_camera()
    p.camera.zoom(1.45)
    img = Image.fromarray(p.screenshot(None, transparent_background=True, return_img=True))
    p.close()
    return img.crop(img.getbbox())
