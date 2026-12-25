"""Raw passes -> the finished picture of one look. Everything here is a function of the geometry of the frame
(no random strokes; the only noise is one fixed paper grain), so a film does not flicker."""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from scene import J_, NAMES

WHITE = np.array([255.0, 255.0, 255.0])


def rgb(h):
    return np.array(list(bytes.fromhex(h)), float)


GROUND, SHADOW = rgb("F4EFE6"), rgb("B8AD9B")


def smooth(x, a, b):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def load(sc, base):
    code = np.array(Image.open(base + ".id.png")).astype(int)
    z = np.array(Image.open(base + ".z.png")).astype(np.float32) / 65535 * sc.zr + sc.z0
    fg = code > 0
    part = np.where(fg, (code - 1) // 8, -1)
    mat = np.where(fg, (code - 1) % 8, -1)
    z = np.where(fg, z, sc.z0)
    return fg, part, mat, z


def shift(a, dy, dx, fill):
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[max(-dy, 0):h + min(-dy, 0),
                                                                 max(-dx, 0):w + min(-dx, 0)]
    return out


def line_art(fg, mat, z, k, outline=2.7, occl=2.3, seam=1.5, fold=1.5, material=True):
    """-> (alpha of the ink, alpha of the outer silhouette only). Half widths are pixels at a 3200 px render."""
    d = max(1, int(round(2.5 * k)))
    jump, valley = np.zeros_like(z), np.zeros_like(z)
    for dy, dx in ((0, d), (d, 0), (d, d), (d, -d)):
        a, b = shift(z, dy, dx, -99), shift(z, -dy, -dx, -99)
        inside = fg & shift(fg, dy, dx, False) & shift(fg, -dy, -dx, False)
        s = np.where(inside, 2 * z - a - b, 0)
        jump = np.maximum(jump, s)
        valley = np.maximum(valley, -s)
        # a step to a part behind, where the other side is background or slopes
        for n in (a, b):
            jump = np.maximum(jump, np.where(fg & (n > -90) & (z - n > 0.018 * max(1.0, d / 3)), z - n, 0))
    edge = fg & ~ndi.binary_erosion(fg, np.ones((3, 3)))
    g = ndi.gaussian_filter(fg.astype(np.float32), 8 * k)
    gy, gx = np.gradient(g)
    n = np.hypot(gx, gy) + 1e-9
    away = np.clip((-gx * 0.6 - gy * 0.8) / n, 0, 1)  # outward normal pointing down-right: the side away from light
    width = np.zeros_like(z)

    def put(mask, w):
        width[:] = np.maximum(width, np.where(mask, w, 0))

    s = smooth(jump, 0.007, 0.05)
    put(s > 0.04, (0.5 + occl * s) * k)
    v = smooth(valley, 0.0035, 0.016)
    put((v > 0.25) & ndi.binary_erosion(fg, iterations=max(1, int(4 * k))), (0.3 + fold * v) * k)
    if material:
        border = np.zeros(fg.shape, bool)
        for dy, dx in ((0, 1), (1, 0)):
            m = shift(mat, dy, dx, -1)
            border |= fg & (m >= 0) & (m != mat)
        put(border, seam * k)
    put(edge, outline * k * (0.82 + 0.55 * away))
    dist, (iy, ix) = ndi.distance_transform_edt(width == 0, return_indices=True)
    ink = np.clip(width[iy, ix] - dist + 0.5, 0, 1)
    sil = np.clip(outline * k * (0.82 + 0.55 * away[iy, ix]) - dist + 0.5, 0, 1) * edge[iy, ix]
    ink = smooth(ndi.gaussian_filter(ink, 1.6 * k), 0.22, 0.78)  # take the pixel steps out of the line
    return ink.astype(np.float32), sil.astype(np.float32)


def draw_face(sc, C, z, canvas, k, colour, width=2.6, lines=None):
    """eyes, brows, mouth, nose: only the stretches the camera can see."""
    h, w = z.shape
    P = sc.px(C, w, h)
    d = ImageDraw.Draw(canvas)
    for line in sc.face_lines() if lines is None else lines:
        for a, b in zip(line[:-1], line[1:]):
            m = (P[a] + P[b]) / 2
            x, y = int(np.clip(m[0], 0, w - 1)), int(np.clip(m[1], 0, h - 1))
            if (C[a, 2] + C[b, 2]) / 2 > z[y, x] - 0.016:
                d.line([tuple(P[a]), tuple(P[b])], fill=colour, width=max(1, int(round(width * k))))


def contact(sc, C, X, w, h, k):
    """soft shadow exactly where the body touches the floor."""
    touch = X[:, 1] < 0.03
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    foot = X[touch] * [1, 0, 1]
    P = sc.px(sc.cam(foot), w, h)
    rx, ry = 0.022 * w / sc.width, 0.011 * w / sc.width
    for x, y in P[::2]:
        d.ellipse([x - rx, y - ry, x + rx, y + ry], fill=255)
    return ndi.gaussian_filter(np.array(img, np.float32) / 255, 7 * k)


def over(dst, colour, alpha):
    a = alpha[..., None]
    return dst * (1 - a) + colour * a


def mat_quad(sc, w, h, k):
    """the book's mat: a flat rectangle on the floor with one dark stripe near one end."""
    f = sc.R.T @ np.array([1.0, 0, 0])
    f[1] = 0
    f /= np.linalg.norm(f)
    side = np.cross(f, [0, 1.0, 0])  # to the near side
    s0, s1 = sc.along
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)

    def P(s, t, y=0.0):
        # the far edge is drawn shifted to the right, as the book draws its mat
        return tuple(sc.px(sc.cam((f * (s - 0.55 * (t - 0.33)) + side * t + [0, y, 0])[None] + sc.across), w, h)[0])

    lw = max(1, int(round(4 * k)))
    d.polygon([P(s0 + 0.10, -0.33), P(s0 + 0.18, -0.33), P(s0 + 0.18, 0.33), P(s0 + 0.10, 0.33)], fill=(12, 12, 12))
    d.line([P(s0, -0.33), P(s1, -0.33), P(s1, 0.33), P(s0, 0.33), P(s0, -0.33)], fill=(12, 12, 12), width=lw,
           joint="curve")
    d.line([P(s0, 0.33), P(s0, 0.33, -0.018), P(s1, 0.33, -0.018), P(s1, 0.33)], fill=(12, 12, 12), width=lw)
    return np.array(img, float)


def book(sc, base, C, X, k, mat_on=True):
    fg, part, mat, z = load(sc, base)
    h, w = z.shape
    ink, sil = line_art(fg, mat, z, k)
    pic = mat_quad(sc, w, h, k) if mat_on else np.full((h, w, 3), 255.0)
    black = (mat == 1) | (mat == 2)
    pic[fg] = 255
    pic[black] = 12
    inner = black & ndi.binary_erosion(black, iterations=max(1, int(4 * k)))
    pic = over(pic, np.where(inner[..., None], 235.0, 12.0), np.where(inner, ink * (sil < 0.5), ink))
    img = Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8))
    draw_face(sc, C, z, img, k, (12, 12, 12), 3.6)
    draw_face(sc, C, z, img, k, (12, 12, 12), 2.2, sc.strands())
    return img


def near_side(sc, part, J):
    """-> boolean per pixel: this limb is on the far side of the body."""
    Z = sc.cam(J)[:, 2]
    far = np.zeros(part.shape, bool)
    for a, joint in ((2, "arm"), (8, "leg")):
        r, l = Z[J_(f"right_{joint}")], Z[J_(f"left_{joint}")]
        worse = 0 if r < l else 1
        for base in ((2, 4) if a == 2 else (8, 10, 12)):
            far |= part == base + worse
    return far


def flats(sc, fg, part, mat, J):
    far = near_side(sc, part, J)
    col = np.tile(GROUND, part.shape + (1,))
    col[mat == 0] = rgb("A8724E")
    col[(mat == 0) & far] = rgb("966342")
    col[mat == 1] = rgb("CBD5CC")
    arm = (part >= 2) & (part <= 5)
    col[(mat == 1) & arm] = rgb("D6DED6")
    col[(mat == 1) & arm & far] = rgb("AEBBB2")
    col[mat == 2] = rgb("1F5566")
    col[(mat == 2) & far] = rgb("12323D")
    col[mat == 3] = rgb("17120F")
    return col


def grain(shape, amount=5.0):
    n = np.random.default_rng(7).standard_normal(shape).astype(np.float32)
    return ndi.gaussian_filter(n, 0.8)[..., None] * amount * 2


def paper(sc, base, C, X, k, J):
    fg, part, mat, z = load(sc, base)
    h, w = z.shape
    col = flats(sc, fg, part, mat, J)
    pic = over(np.tile(GROUND, (h, w, 1)), SHADOW, contact(sc, C, X, w, h, k))
    pic[fg] = col[fg]
    # each nearer piece throws a small soft shadow on what lies behind (light from the upper left)
    piece = np.where(mat == 3, 20, np.where(part >= 0, part * 4 + mat, -1))
    cast = np.zeros((h, w), np.float32)
    for off in (6, 12, 18, 24):
        dy, dx = int(off * k), int(off * 0.7 * k)
        zz, pp = shift(z, dy, dx, -99), shift(piece, dy, dx, -1)
        cast += (fg & (pp >= 0) & (pp != piece) & (zz > z + 0.022)) * 0.25
    cast = ndi.gaussian_filter(cast, 4 * k) * fg
    pic = pic * (1 - 0.42 * cast[..., None])
    ground = shift(fg.astype(np.float32), int(16 * k), int(12 * k), 0)
    ground = ndi.gaussian_filter(ground, 7 * k) * ~fg
    pic = pic * (1 - 0.13 * ground[..., None])
    pic += grain((h, w))
    img = Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8))
    draw_face(sc, C, z, img, k, (52, 30, 20), 4)
    return img


def contour(sc, base, C, X, k, J):
    fg, part, mat, z = load(sc, base)
    h, w = z.shape
    col = flats(sc, fg, part, mat, J)
    lvl = np.array(Image.open(base + ".lvl.png")).astype(np.float32) / 65535 * 4 - 1
    band = np.floor(lvl / 0.032).astype(int)
    core = np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (1, 0)):
        core |= fg & (shift(part, dy, dx, -1) == part) & (shift(band, dy, dx, -999) != band)
    same = ndi.minimum_filter(part, int(9 * k) | 1) == ndi.maximum_filter(part, int(9 * k) | 1)
    core &= same & (mat != 3)
    lv = np.clip(1.9 * k - ndi.distance_transform_edt(~core) + 0.5, 0, 1) * fg
    pic = over(np.tile(GROUND, (h, w, 1)), SHADOW, contact(sc, C, X, w, h, k))
    light = np.where((mat == 1)[..., None], rgb("6F8A78"), np.where((mat == 0)[..., None], rgb("5E3720"),
                                                                    rgb("8FBCC4")))
    pic[fg] = col[fg]
    pic = over(pic, light, (lv * 0.85).astype(np.float32))
    ink, sil = line_art(fg, mat, z, k, outline=0.1, occl=4.0, seam=2.2, fold=0)
    pic = over(pic, GROUND, ink * fg)
    img = Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8))
    draw_face(sc, C, z, img, k, (52, 30, 20), 4)
    return img


def lit(sc, base, C, X, k, name):
    """clay and painted: Blender's own light; here ground, contact shadow and (painted) a brush-like filter."""
    im = Image.open(f"{base}.{name}.png").convert("RGBA")
    w, h = im.size
    a = np.array(im, np.float32) / 255
    col, al = a[..., :3] * 255, a[..., 3]
    k1 = w / 3200
    if name == "painted":
        r = max(2, int(round(9 * k1)))
        col = kuwahara(col, r)
    pic = over(np.tile(GROUND, (h, w, 1)), SHADOW, contact(sc, C, X, w, h, k1))
    pic = over(pic, col, al)
    pic += grain((h, w), 4.0 if name == "painted" else 1.5)
    return Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8))


def kuwahara(a, r):
    lum = a.mean(-1)
    best, out = np.full(lum.shape, np.inf), a.copy()
    size, o = r + 1, (r + 1) // 2
    m = ndi.uniform_filter(lum, size)
    var = ndi.uniform_filter(lum * lum, size) - m * m
    mean = ndi.uniform_filter(a, (size, size, 1))
    for dy in (-o, o):
        for dx in (-o, o):
            v = shift(var, dy, dx, np.inf)
            take = v < best
            best = np.where(take, v, best)
            out = np.where(take[..., None], shift(mean, dy, dx, 0), out)
    return out


def xray(sc, base, C, X, k, J):
    fg, part, mat, z = load(sc, base)
    h, w = z.shape
    zs = ndi.gaussian_filter(np.where(fg, z, 0), 4 * k) / np.maximum(ndi.gaussian_filter(fg.astype(np.float32), 4 * k),
                                                                     1e-6)
    gy, gx = np.gradient(zs)
    s = w / sc.width
    facing = 1 / np.sqrt(1 + (gx * s) ** 2 + (gy * s) ** 2)
    body = np.where(((mat == 1) | (mat == 2))[..., None], rgb("8FAFD0"), rgb("B4CCE4"))
    pic = np.full((h, w, 3), 255.0)
    pic = over(pic, rgb("DCE3EA"), contact(sc, C, X, w, h, k))
    pic = over(pic, body, (fg * (0.30 + 0.55 * (1 - facing) ** 1.5)).astype(np.float32))
    bones = Image.open(base + ".bones.png").convert("RGBA").resize((w, h), Image.LANCZOS)
    b = np.array(bones, np.float32) / 255
    pic = over(pic, b[..., :3] * 255, b[..., 3] * 0.93)
    ink, sil = line_art(fg, mat, z, k, outline=2.4, occl=2.0, seam=1.0, fold=1.0)
    pic = over(pic, rgb("4F6F93"), ink * 0.8)
    img = Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8))
    draw_face(sc, C, z, img, k, (79, 111, 147), 2.6)
    return img


POSE = [None, "neck", "right_arm", "right_elbow", "right_hand", "left_arm", "left_elbow", "left_hand", "right_leg",
        "right_knee", "right_foot", "left_leg", "left_knee", "left_foot"]
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0),
         (0, 14), (14, 16), (0, 15), (15, 17)]
HUES = ("FF0000 FF5500 FFAA00 FFFF00 AAFF00 55FF00 00FF00 00FF55 00FFAA 00FFFF 00AAFF 0055FF 0000FF 5500FF AA00FF "
        "FF00FF FF00AA FF0055").split()


def control(sc, base, C, X, J, size):
    """plain helper pictures for a style model: depth, outline, skeleton (OpenPose layout)."""
    fg, part, mat, z = load(sc, base)
    h, w = z.shape
    lo, hi = z[fg].min(), z[fg].max()
    dep = np.where(fg, 60 + 195 * (z - lo) / max(hi - lo, 1e-6), 0)
    Image.fromarray(dep.astype(np.uint8)).resize(size, Image.LANCZOS).save(base + ".depth.png")
    ink, _ = line_art(fg, mat, z, w / 3200)
    Image.fromarray((255 - ink * 255).astype(np.uint8)).resize(size, Image.LANCZOS).save(base + ".outline.png")
    V, e = sc.V, sc.eyes
    head = np.where((sc.vpart == 1) & ~sc.knot)[0]
    front = head[np.abs(V[head, 0]) < 0.006]
    band = front[np.abs(V[front, 1] - (e[:, 1].mean() - 0.035)) < 0.02]
    nose = band[V[band, 2].argmax()]
    side = head[np.abs(V[head, 1] - (e[:, 1].mean() - 0.01)) < 0.012]
    ears = [side[V[side, 0].argmin()], side[V[side, 0].argmax()]]
    eyes = [head[np.linalg.norm(V[head] - p - [0, 0, 0.012], axis=1).argmin()] for p in sorted(e, key=lambda p: p[0])]
    pts = [C[nose]] + [sc.cam(J[NAMES.index(n)][None])[0] for n in POSE[1:]] + [C[i] for i in eyes + ears]
    P = sc.px(np.array(pts), *size)
    img = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, (a, b) in enumerate(LIMBS):
        col = tuple(int(c * 0.6) for c in rgb(HUES[i]))
        d.line([tuple(P[a]), tuple(P[b])], fill=col, width=max(5, size[1] // 80))
    r = size[1] / 150
    for i, (x, y) in enumerate(P):
        d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(c) for c in rgb(HUES[i])))
    img.save(base + ".skeleton.png")
