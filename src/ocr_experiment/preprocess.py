"""Cleanup steps tested one by one. All take and return a uint8 grayscale array."""
import cv2, numpy as np

def to_pipeline_300(img, dpi):
    """What the current pipeline does: put the scan in an A4 PDF page and render it at 300 dpi gray."""
    import pymupdf as fitz
    ok, png = cv2.imencode(".png", img)
    doc = fitz.open(); page = doc.new_page(width=595.28, height=841.89)
    page.insert_image(page.rect, stream=png.tobytes())
    pm = page.get_pixmap(dpi=300, colorspace=fitz.csGRAY)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width).copy()

def denoise_median(g):
    return cv2.medianBlur(g, 3)

def despeckle(g, max_area=None):
    """Remove small isolated dark blobs (noise dots) but keep letters, i-dots and punctuation that sit near text."""
    if max_area is None: max_area = 30
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    small = np.zeros(n, bool); small[1:] = st[1:, cv2.CC_STAT_AREA] <= max_area
    # keep small blobs that have other ink close by (i-dots, umlaut dots, commas)
    big = bw.copy(); big[small[lab]] = 0
    near = cv2.dilate(big, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))) > 0
    remove = small[lab] & ~near
    out = g.copy(); bgv = int(np.percentile(g, 90)); out[remove] = bgv
    return out

def remove_lines(g):
    """Remove long horizontal/vertical rules and box borders."""
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (120, 1)))
    v = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 120)))
    lines = cv2.dilate(h | v, np.ones((3, 3), np.uint8)) > 0
    out = g.copy(); out[lines] = int(np.percentile(g, 90)); return out

def estimate_skew(g):
    b = (g < 128).astype(np.uint8)
    small = cv2.resize(b, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape; best, ba = -1, 0.0
    for a in np.arange(-4, 4.01, 0.1):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
        s = np.var(cv2.warpAffine(small, M, (w, h)).sum(1))
        if s > best: best, ba = s, a
    return ba

def deskew(g):
    a = estimate_skew(g)
    if abs(a) < 0.15: return g
    h, w = g.shape; M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
    return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=int(np.percentile(g, 90)))

def binarize_otsu(g):
    _, bw = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); return bw

def binarize_sauvola(g):
    from skimage.filters import threshold_sauvola
    t = threshold_sauvola(g, window_size=31, k=0.2); return ((g > t) * 255).astype(np.uint8)

def contrast(g):
    """Stretch so paper = white and ink = black (CLAHE-free, global)."""
    lo, hi = np.percentile(g, 1), np.percentile(g, 90)
    return np.clip((g.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)

def upscale(g, f=1.5):
    return cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)

STEPS = {"median": denoise_median, "despeckle": despeckle, "lines": remove_lines, "deskew": deskew,
         "otsu": binarize_otsu, "sauvola": binarize_sauvola, "contrast": contrast, "upscale": upscale}
def apply(g, recipe):
    for s in recipe: g = STEPS[s](g)
    return g
