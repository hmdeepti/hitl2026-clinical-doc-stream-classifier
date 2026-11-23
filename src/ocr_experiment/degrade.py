"""Make fake scans from clean digital pages, matched to the measured real scans."""
import cv2, io, numpy as np
from PIL import Image
PROFILES = {
    # measured on real pages: specks/MP, background, skew spread, JPEG quality
    "fake_200dpi": dict(dpi=200, specks=(350, 680), bg=(238, 255), ink=(15, 60), blur=(0.5, 0.9), noise=(2, 5),
                        skew_p=0.5, skew=(0.5, 2.7), jpeg=(60, 80)),
    "fake_300dpi": dict(dpi=300, specks=(0, 1), bg=(246, 255), ink=(0, 45), blur=(0.3, 0.6), noise=(1, 3),
                        skew_p=0.15, skew=(0.2, 0.4), jpeg=(83, 95)),
}
def degrade(gray_clean, profile, seed):
    """gray_clean: uint8 array rendered at the profile's dpi. Returns (uint8 array, params)."""
    P = PROFILES[profile]; r = np.random.default_rng(seed)
    g = gray_clean.astype(np.float32)
    bg, ink = r.uniform(*P["bg"]), r.uniform(*P["ink"])
    g = ink + (g / 255.0) * (bg - ink)                       # lower contrast, grey paper
    s = r.uniform(*P["blur"]); g = cv2.GaussianBlur(g, (0, 0), s)
    ang = 0.0
    if r.random() < P["skew_p"]:
        ang = r.uniform(*P["skew"]) * r.choice([-1, 1])
        h, w = g.shape; M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1)
        g = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=float(bg))
    g += r.normal(0, r.uniform(*P["noise"]), g.shape)
    n = int(r.uniform(*P["specks"]) * g.size / 1e6)      # salt-and-pepper style dark specks, 1-6 px
    ys, xs = r.integers(0, g.shape[0] - 3, n), r.integers(0, g.shape[1] - 3, n)
    for y, x in zip(ys, xs):
        hh, ww = r.integers(1, 3, 2); g[y:y + hh, x:x + ww] = r.uniform(ink, ink + 80)
    g = np.clip(g, 0, 255).astype(np.uint8)
    q = int(r.uniform(*P["jpeg"]))
    ok, enc = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, q])
    g = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return g, {"bg": bg, "ink": ink, "blur": s, "skew": ang, "specks": n, "jpeg": q}
