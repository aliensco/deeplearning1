"""从 CTSpine1K 原始影像 + 掩膜出带中文标注的解剖示意图（三个视角）。

为什么分三张：
  · 轴位（经椎体中部）：椎体、椎管、椎弓根、横突都在同一平面，最清楚；
  · 轴位（经棘突最发达层）：棘突在这一层才切得出来，椎体层往往切不到；
  · 矢状位：整段椎骨像柱子一样叠起来，椎间盘、椎管、棘突的方向关系最直观。

所有标注点由掩膜几何自动推算，前后/左右方向由 NIfTI 的 direction cosines 决定（LPS 约定），
不靠肉眼猜，因此不会把前标成后。

用法：
    python ctspine1k/scripts/anatomy_figure.py --case MSD-T10/liver_14 --label 18 \
        --out ctspine1k/docs/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

FONTS = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]
WIN = (-200.0, 1000.0)
YELLOW = (255, 230, 0)
U_AP = np.array([0.0, 1.0, 0.0])      # LPS +y = 后方
U_LR = np.array([1.0, 0.0, 0.0])      # LPS +x = 患者左侧
U_SI = np.array([0.0, 0.0, 1.0])      # LPS +z = 上方


def font(size: int):
    for p in FONTS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def to_u8(a: np.ndarray) -> np.ndarray:
    lo, hi = WIN
    return (np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def overlay(img_u8: np.ndarray, mask: np.ndarray, color, alpha=0.55) -> np.ndarray:
    rgb = np.stack([img_u8] * 3, -1).astype(np.float32)
    rgb[mask] = rgb[mask] * (1 - alpha) + np.asarray(color, np.float32) * alpha
    return rgb.astype(np.uint8)


def arrow(dr, p_from, p_to, color=YELLOW, width=2):
    dr.line([tuple(p_from), tuple(p_to)], fill=color, width=width)
    vx, vy = p_to[0] - p_from[0], p_to[1] - p_from[1]
    n = max((vx * vx + vy * vy) ** 0.5, 1e-6)
    ux, uy = vx / n, vy / n
    dr.polygon([tuple(p_to),
                (p_to[0] - 13 * ux + 6 * uy, p_to[1] - 13 * uy - 6 * ux),
                (p_to[0] - 13 * ux - 6 * uy, p_to[1] - 13 * uy + 6 * ux)], fill=color)


def tag(dr, xy, text, f, color=YELLOW):
    x, y = xy
    bb = dr.textbbox((0, 0), text, font=f)
    dr.rectangle([x - 5, y - 4, x + bb[2] + 5, y + bb[3] + 7], fill=(0, 0, 0))
    dr.text((x, y), text, font=f, fill=color)


CIRCLED = "①②③④⑤⑥⑦⑧⑨"


def annotate(im, items, f, title, up, legend_w=430):
    """在结构位置画编号圆点，右侧加图例。items: [(文字, (row,col) 画布坐标)]"""
    src = im.convert("RGB")
    W, H = src.size
    canvas = Image.new("RGB", (W + legend_w, H), (18, 18, 18))
    canvas.paste(src, (0, 0))
    dr = ImageDraw.Draw(canvas)
    r = 17
    for n, (text, target) in enumerate(items):
        cy, cx = float(target[0]), float(target[1])
        cx = min(max(cx, r), W - r)
        cy = min(max(cy, r), H - r)
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 0, 0), outline=YELLOW, width=3)
        num = CIRCLED[n]
        bb = dr.textbbox((0, 0), num, font=f)
        dr.text((cx - (bb[2] - bb[0]) / 2 - bb[0], cy - (bb[3] - bb[1]) / 2 - bb[1]), num, font=f, fill=YELLOW)
    # 图例
    y = 16
    dr.text((W + 16, y), "图例", font=f, fill=(255, 255, 255))
    y += 34
    for n, (text, _) in enumerate(items):
        line = f"{CIRCLED[n]} {text}"
        # 手动折行：每行约 11 个汉字
        while line:
            take = 11
            dr.text((W + 16, y), line[:take], font=f, fill=YELLOW)
            line = line[take:]
            y += 28
        y += 10
    dr.text((10, H - 30), title, font=f, fill=(255, 255, 255))
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("ctspine1k/dataset/raw/raw_data"))
    ap.add_argument("--case", default="MSD-T10/liver_14")
    ap.add_argument("--label", type=int, default=18)
    ap.add_argument("--out", type=Path, default=Path("ctspine1k/docs/figures"))
    ap.add_argument("--up", type=int, default=3)
    args = ap.parse_args()

    src, case = args.case.split("/")
    lab_img = sitk.ReadImage(str(args.raw / "labels" / src / f"{case}_seg.nii.gz"))
    vol_img = sitk.ReadImage(str(args.raw / "volumes" / src / f"{case}.nii.gz"))
    L = sitk.GetArrayFromImage(lab_img)          # (k=SI, j, i)
    V = sitk.GetArrayFromImage(vol_img)
    mask = (L == args.label)
    assert mask.any(), "该病例没有这个标签值"

    D = np.array(lab_img.GetDirection()).reshape(3, 3)
    d_i, d_j, d_k = D[:, 0], D[:, 1], D[:, 2]

    # 数组坐标下的方向向量（P 的列顺序是 (j, i)）
    ap_dir = np.array([np.dot(U_AP, d_j), np.dot(U_AP, d_i)])
    lr_dir = np.array([np.dot(U_LR, d_j), np.dot(U_LR, d_i)])
    si_sign = float(np.dot(U_SI, d_k))           # >0：k 增大朝上

    # 轴位翻转规则：前在上、患者左在右
    flip_j = bool(d_j[1] < 0)                    # j 增大朝前 → 翻行使前在上
    flip_i = bool(d_i[0] > 0)                    # i 增大朝左 → 翻行使左在右
    args.out.mkdir(parents=True, exist_ok=True)
    f = font(20)

    def axial_panel(k: int, items, title: str, fname: str, margin: int = 95, zoom: int = 4):
        """items 里的靶点用未翻转的 (j,i)；这里负责裁剪、放大、翻转到显示坐标。"""
        sl = mask[k]
        img = to_u8(V[k])
        disp, mdisp = img, sl
        if flip_j:
            disp, mdisp = disp[::-1], mdisp[::-1]
        if flip_i:
            disp, mdisp = disp[:, ::-1], mdisp[:, ::-1]
        rows = np.nonzero(mdisp.any(1))[0]
        cols = np.nonzero(mdisp.any(0))[0]
        r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin, disp.shape[0])
        c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin, disp.shape[1])
        crop, mcrop = disp[r0:r1, c0:c1], mdisp[r0:r1, c0:c1]
        rgb = overlay(crop, mcrop, (255, 45, 45))
        im = Image.fromarray(rgb).resize((rgb.shape[1] * zoom, rgb.shape[0] * zoom), Image.LANCZOS)
        Hc = disp.shape[0]
        Wc = disp.shape[1]

        def tf(p):                                # (j,i) → 裁剪画布像素
            j, i = p
            if flip_j:
                j = (Hc - 1) - j
            if flip_i:
                i = (Wc - 1) - i
            return ((j - r0) * zoom, (i - c0) * zoom)

        im = annotate(im, [(t, tf(p)) for t, p in items], f, title, zoom)
        im.save(args.out / fname)
        print("写出", args.out / fname, im.size)
        return im

    # ---- 面板 1：经椎体中部 ---------------------------------------------
    edt = ndi.distance_transform_edt(mask)
    k_body = int(np.unravel_index(np.argmax(edt), edt.shape)[0])
    sl = mask[k_body]
    hole = ndi.binary_fill_holes(sl) & ~sl
    if hole.sum() < 20:                           # 该层没切到椎管，向下找一层
        for kk in range(mask.shape[0]):
            h = ndi.binary_fill_holes(mask[kk]) & ~mask[kk]
            if h.sum() > 60:
                k_body, sl, hole = kk, mask[kk], h
                break
    ys, xs = np.nonzero(hole)
    canal = np.array([ys.mean(), xs.mean()])
    P = np.argwhere(sl).astype(float)
    proj_ap = (P - canal) @ ap_dir
    proj_lr = (P - canal) @ lr_dir
    body_pt = np.array(np.unravel_index(np.argmax(edt[k_body]), edt[k_body].shape), dtype=float)
    lateral_l = P[np.argmax(proj_lr)]
    lateral_r = P[np.argmin(proj_lr)]
    pedicle = canal + ap_dir * 4 + lr_dir * 20
    lamina = canal + ap_dir * 12

    axial_panel(k_body, [
        ("椎体：承重块，上下接椎间盘", body_pt),
        ("椎管：装脊髓/神经的管道", canal),
        ("椎弓根：椎弓连到椎体的两根“腿”", pedicle),
        ("椎板：两侧椎弓根向后合拢的板", lamina),
        ("横突：左右各一，胸段与肋骨相连", lateral_l),
    ], f"{case}  轴位 A：经椎体中部（层 {k_body}）", "anatomy_axial_body_zh.png")

    # ---- 面板 2：棘突最发达的那一层面 ----------------------------------
    ext = []
    for k in range(mask.shape[0]):
        pk = np.argwhere(mask[k]).astype(float)
        if len(pk) < 30:
            ext.append(-1.0)
            continue
        pr = (pk - pk.mean(0)) @ ap_dir
        ext.append(float(pr.max() - pr.min()))
    k_sp = int(np.argmax(ext))
    sl2 = mask[k_sp]
    # 该层可能被切成"椎体残端 + 椎弓/棘突"两块，用连通域分别定位，避免标错
    cc, ncc = ndi.label(sl2)
    comps = []
    for cid in range(1, ncc + 1):
        idx = np.argwhere(cc == cid).astype(float)
        if len(idx) < 20:
            continue
        proj = (idx.mean(0) - idx.mean(0)) @ ap_dir  # 占位，下面用整体方向重算
        comps.append(idx)
    P2all = np.argwhere(sl2).astype(float)
    c2 = P2all.mean(0)
    comps.sort(key=lambda a: len(a), reverse=True)
    body_comp = comps[0]
    back_comp = comps[-1] if len(comps) > 1 else comps[0]
    pr_body = ((body_comp - c2) @ ap_dir).mean()
    pr_back = ((back_comp - c2) @ ap_dir).mean()
    if pr_body > pr_back:                          # 保证 back_comp 更靠后
        body_comp, back_comp = back_comp, body_comp
    pr_back_pts = (back_comp - back_comp.mean(0)) @ ap_dir
    spinous = back_comp[np.argmax(pr_back_pts)]    # 后部结构最靠后的点 = 棘突尖
    body2 = body_comp.mean(0)
    canal2 = (body2 + spinous) / 2                 # 两块之间就是椎管
    lam2 = back_comp[np.argmin(np.linalg.norm(back_comp - canal2, axis=1))]  # 椎弓靠椎管的一侧 = 椎板
    axial_panel(k_sp, [
        ("棘突：椎弓正中向后（胸段向下斜）伸出的刺", spinous),
        ("椎板 / 椎弓：把椎管从后面盖住", lam2),
        ("椎管：夹在椎体与椎弓之间", canal2),
        ("椎体（此层只切到后缘）", body2),
    ], f"{case}  轴位 B：经棘突最发达层（层 {k_sp}），前后径 {ext[k_sp]:.0f} px",
        "anatomy_axial_process_zh.png")

    # ---- 面板 3：矢状位（整段椎骨 + 椎间盘 + 椎管）---------------------
    i0 = int(np.argmax(np.bincount(np.nonzero(mask)[2])))     # 椎体 LR 中心
    sag = V[:, :, i0].astype(np.float32)                       # (k, j)
    labs = L[:, :, i0]
    rgb = np.stack([to_u8(sag)] * 3, -1).astype(np.float32)
    colors = [(90, 160, 255), (255, 120, 90), (120, 220, 120), (230, 160, 255),
              (255, 210, 90), (140, 255, 230)]
    for n, v in enumerate([v for v in np.unique(labs) if v > 0]):
        rgb[labs == v] = rgb[labs == v] * 0.45 + np.array(colors[n % len(colors)], np.float32) * 0.55
    # 竖直：上方在上；水平：前在左
    if si_sign > 0:                    # k 增大朝上 → 翻转让上方在上
        rgb = rgb[::-1]
        labs = labs[::-1]
    if np.dot(U_AP, d_j) < 0:          # j 增大朝前 → 翻转使前在左
        rgb = rgb[:, ::-1]
        labs = labs[:, ::-1]
    up = 2
    im3 = Image.fromarray(rgb.astype(np.uint8))
    im3 = im3.resize((im3.width * up, im3.height * up), Image.LANCZOS)

    # 标注点：本节椎体中心、棘突、椎管、椎间盘
    m3 = (L[:, :, i0] == args.label)
    if si_sign > 0:
        m3 = m3[::-1]
    if np.dot(U_AP, d_j) < 0:
        m3 = m3[:, ::-1]
    ys3, xs3 = np.nonzero(m3)
    body3 = (ys3.mean(), xs3.mean())
    pr3 = np.stack([ys3, xs3], 1).astype(float)
    posterior = 1.0   # 显示图已统一成"列增大朝后"
    all_pts = np.argwhere(labs > 0).astype(float)          # 全段椎骨，取最明显的棘突做示例
    spinous3 = all_pts[np.argmax(posterior * all_pts[:, 1])]
    row_body = int(round(body3[0]))
    col_body_back = xs3[np.abs(ys3 - row_body) <= 2].max() if (np.abs(ys3 - row_body) <= 2).any() else xs3.max()
    canal3 = (row_body, col_body_back + int(6 * posterior))   # 椎体后缘之后一点 = 椎管
    # 椎间盘：从椎体中心沿"向下"方向扫，第一段没有标签的行就是椎间盘间隙
    col = int(round(body3[1]))
    col = min(max(col, 0), labs.shape[1] - 1)
    r = int(round(body3[0]))
    while r < labs.shape[0] - 1 and labs[r, col] != 0:
        r += 1
    gap0 = r
    while r < labs.shape[0] - 1 and labs[r, col] == 0:
        r += 1
    disc_row = (gap0 + r) // 2 if r > gap0 else gap0
    disc3 = (disc_row, int(body3[1]))
    im3 = annotate(im3, [
        ("椎体：一节一节的柱状承重块", (body3[0] * up, body3[1] * up)),
        ("棘突：向后突出的刺，隔着皮肤能摸到", (spinous3[0] * up, spinous3[1] * up)),
        ("椎管：贯穿整段的管道", (canal3[0] * up, canal3[1] * up)),
        ("椎间盘所在间隙：相邻椎体之间的低密度带", (disc3[0] * up, disc3[1] * up)),
    ], f, f"{case}  矢状位 B：经椎体中心左右位置（多节椎骨堆叠）", up)
    im3.save(args.out / "anatomy_sagittal_zh.png")
    print("写出", args.out / "anatomy_sagittal_zh.png", im3.size)
    print("方向：d_j =", np.round(d_j, 3), " d_i =", np.round(d_i, 3), " d_k =", np.round(d_k, 3))


if __name__ == "__main__":
    main()




