import numpy as np, cv2
from PIL import Image

def preprocess_letter(pil_img, margin=0.15, debug=False):
    """Foto/scan kertas -> array 28x28 float [0,1], huruf putih di latar hitam.
    Langkah: grayscale -> Otsu (tinta = putih) -> buang garis kertas & bintik
    -> crop bounding box huruf -> pad jadi persegi + margin -> resize 28x28."""
    g = np.asarray(pil_img.convert("L"))
    h, w = g.shape
    s = 1000 / max(h, w)
    if s < 1:
        g = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    # tinta lebih gelap dari kertas; adaptif supaya tahan bayangan/pencahayaan
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 51, 12)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    H, W = bw.shape
    comps = []
    for i in range(1, n):
        x, y, cw, ch, a = st[i]
        elong = max(cw, ch) / max(1, min(cw, ch))
        if a < 0.0003 * H * W:            # bintik / titik garis putus-putus
            continue
        if elong > 12 and min(cw, ch) < 0.03 * max(H, W):  # garis kertas
            continue
        comps.append(i)
    if not comps:
        raise ValueError("Huruf tidak ditemukan")
    # ambil komponen terbesar + yang dekat dengannya (goresan satu huruf)
    big = max(comps, key=lambda i: st[i, 4])
    bx, by, bw_, bh = st[big, :4]
    cx, cy, R = bx + bw_ / 2, by + bh / 2, max(bw_, bh)
    keep = [i for i in comps if abs(st[i, 0] + st[i, 2] / 2 - cx) < 1.2 * R
            and abs(st[i, 1] + st[i, 3] / 2 - cy) < 1.2 * R]
    mask = np.isin(lab, keep).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = mask[y0:y1, x0:x1]
    side = int(max(crop.shape) * (1 + 2 * margin))
    canvas = np.zeros((side, side), np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    canvas = cv2.GaussianBlur(canvas, (0, 0), side / 90)   # goresan agak halus seperti data asli
    small = cv2.resize(canvas, (28, 28), interpolation=cv2.INTER_AREA)
    out = small.astype(np.float32) / 255
    out = out / max(out.max(), 1e-6)
    return (out, canvas) if debug else out
