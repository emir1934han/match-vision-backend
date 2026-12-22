import math
import ctypes
import os
from datetime import datetime
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np

from src.image_processing import (
    build_grass_hull,
    compute_vanishing_point,
    line_x_at_y,
)
from src.mini_radar import create_2d_pitch

TOTAL_W, TOTAL_H = 1280, 720
VIEW_W = 920
PANEL_W = TOTAL_W - VIEW_W
WIN_NAME = "VAR Ofsayt & 2D Konum Analizi"

# FIFA ceza sahasi ve saha olculeri (metre)
BOX_LEN_M = 16.5
BOX_WID_M = 40.32
PITCH_LEN_M = 105.0
PITCH_WID_M = 68.0

COLOR_DEF = (245, 145, 35)   # Mavi (Savunmaci)
COLOR_ATT = (45, 55, 240)    # Kirmizi (Hucumcu)
COLOR_CAL = (0, 225, 140)    # Yesil (Saha referanslari)

# Acilis ekrani buton koordinatlari (sol alan icinde)
BTN_UPLOAD = (300, 322, 620, 384)
BTN_DEMO = (330, 404, 590, 452)

STEPS_VP = [
    "1/6: 1. paralel cizginin BASINA tikla",
    "2/6: 1. paralel cizginin SONUNA tikla",
    "3/6: 2. paralel cizginin BASINA tikla",
    "4/6: 2. paralel cizginin SONUNA tikla",
    "5/6: SAVUNMACI ayagina tikla (Mavi)",
    "6/6: HUCUMCU ayagina tikla (Kirmizi)",
    "Hazir! Noktaya tikla + Ok tuslariyla ayarla",
]

STEPS_BOX = [
    "1/6: Ceza sahasi SOL-UST koseye tikla",
    "2/6: Ceza sahasi SAG-UST koseye tikla",
    "3/6: Ceza sahasi SAG-ALT koseye tikla",
    "4/6: Ceza sahasi SOL-ALT koseye tikla",
    "5/6: SAVUNMACI ayagina tikla (Mavi)",
    "6/6: HUCUMCU ayagina tikla (Kirmizi)",
    "Hazir! Noktaya tikla + Ok tuslariyla ayarla",
]

def maximize_window(win_name):
    if os.name == "nt":
        hwnd = ctypes.windll.user32.FindWindowW(None, win_name)
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 3)  

def pick_image_file(is_fullscreen):
    """Dosya seciciyi tam ekran penceresinin onunde sorunsuz acar."""
    if is_fullscreen:
        cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.waitKey(1)

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Mac Ekran Goruntusu Sec",
        filetypes=[("Resim Dosyalari", "*.jpg *.jpeg *.png *.webp *.bmp")],
    )
    root.destroy()

    if is_fullscreen:
        cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.waitKey(1)
    return path


def create_demo_match_image():
    w, h = 920, 620
    top_w, top_h = 800, 600
    top = np.zeros((top_h, top_w, 3), dtype=np.uint8)
    for i in range(10):
        col = (44, 138, 48) if i % 2 == 0 else (38, 124, 42)
        top[:, i * 80:(i + 1) * 80] = col

    cv2.rectangle(top, (140, 80), (680, 520), (245, 245, 245), 5)
    cv2.rectangle(top, (500, 195), (680, 405), (245, 245, 245), 4)
    cv2.line(top, (680, 0), (680, top_h), (245, 245, 245), 5)
    cv2.circle(top, (320, 300), 6, (245, 245, 245), -1)
    cv2.ellipse(top, (140, 300), (85, 85), 0, 125, 235, (245, 245, 245), 4)

    src = np.float32([[0, 0], [top_w, 0], [top_w, top_h], [0, top_h]])
    dst = np.float32([[175, 115], [765, 130], [910, 595], [15, 570]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(top, M, (w, h), borderValue=(28, 34, 40))

    cv2.rectangle(warped, (0, 0), (w, 108), (32, 36, 46), -1)
    cv2.putText(
        warped,
        "DEMO SAHNE - Kendi mac ekran goruntunu acmak icin 'O' tusuna bas",
        (28, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.63,
        (220, 225, 235),
        2,
        cv2.LINE_AA,
    )

    def draw_player(img, fx, fy, jersey_bgr, label):
        cv2.ellipse(img, (fx, fy), (14, 6), 0, 0, 360, (20, 55, 22), -1)
        cv2.line(img, (fx - 5, fy), (fx - 4, fy - 24), (240, 240, 240), 4)
        cv2.line(img, (fx + 5, fy), (fx + 4, fy - 24), (240, 240, 240), 4)
        cv2.rectangle(img, (fx - 11, fy - 52), (fx + 11, fy - 22), jersey_bgr, -1)
        cv2.circle(img, (fx, fy - 62), 9, (190, 210, 235), -1)
        cv2.putText(img, label, (fx - 26, fy - 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    draw_player(warped, 435, 345, (220, 110, 30), "SAVUNMA")
    draw_player(warped, 468, 275, (40, 45, 230), "HUCUM")
    return warped


def point_in_rect(px, py, rect):
    return rect[0] <= px <= rect[2] and rect[1] <= py <= rect[3]


def draw_centered_text(img, text, cx, cy, scale, color, thickness=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(
        img, text, (cx - tw // 2, cy + th // 2),
        cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA,
    )


def render_welcome_view(hover_btn):
    """Fotograf yuklenmeden once sol alanda gosterilen baslangic ekrani."""
    view = np.full((TOTAL_H, VIEW_W, 3), 24, dtype=np.uint8)

    # Arka planda cok hafif 2D saha silueti
    bg_pitch = cv2.resize(create_2d_pitch(), (VIEW_W, TOTAL_H))
    cv2.addWeighted(bg_pitch, 0.14, view, 0.86, 0, dst=view)

    # Ortadaki kart
    card_x1, card_y1, card_x2, card_y2 = 160, 185, 760, 520
    overlay = view.copy()
    cv2.rectangle(overlay, (card_x1, card_y1), (card_x2, card_y2), (30, 34, 44), -1)
    cv2.addWeighted(overlay, 0.90, view, 0.10, 0, dst=view)
    cv2.rectangle(view, (card_x1, card_y1), (card_x2, card_y2), (80, 90, 108), 2)

    cx = VIEW_W // 2
    draw_centered_text(view, "VAR OFSAYT ANALIZ SISTEMI", cx, 242, 0.85, (0, 235, 145), 2)
    draw_centered_text(view, "Baslamak icin bir mac ekran goruntusu yukleyin", cx, 282, 0.54, (205, 212, 224), 1)

    # 1) Ana Fotograf Yukle butonu
    u_col = (55, 175, 95) if hover_btn == "upload" else (40, 145, 75)
    cv2.rectangle(view, (BTN_UPLOAD[0], BTN_UPLOAD[1]), (BTN_UPLOAD[2], BTN_UPLOAD[3]), u_col, -1)
    cv2.rectangle(view, (BTN_UPLOAD[0], BTN_UPLOAD[1]), (BTN_UPLOAD[2], BTN_UPLOAD[3]), (220, 255, 230), 2)
    draw_centered_text(view, "FOTOGRAF YUKLE", cx, (BTN_UPLOAD[1] + BTN_UPLOAD[3]) // 2, 0.72, (255, 255, 255), 2)

    # 2) Hazir Demo Sahnesi butonu
    d_col = (85, 94, 112) if hover_btn == "demo" else (58, 65, 78)
    cv2.rectangle(view, (BTN_DEMO[0], BTN_DEMO[1]), (BTN_DEMO[2], BTN_DEMO[3]), d_col, -1)
    cv2.rectangle(view, (BTN_DEMO[0], BTN_DEMO[1]), (BTN_DEMO[2], BTN_DEMO[3]), (155, 165, 180), 1)
    draw_centered_text(view, "HAZIR DEMO SAHNESI AC", cx, (BTN_DEMO[1] + BTN_DEMO[3]) // 2, 0.54, (235, 238, 245), 1)

    draw_centered_text(view, "Kisayollar: O (Foto Sec)  |  F (Tam Ekran)  |  Q (Cikis)", cx, 492, 0.45, (150, 158, 172), 1)
    return view


def fit_image_to_view(orig_img):
    h, w = orig_img.shape[:2]
    scale = min(VIEW_W / float(w), TOTAL_H / float(h))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(orig_img, (nw, nh), interpolation=cv2.INTER_AREA)
    off_x = (VIEW_W - nw) // 2
    off_y = (TOTAL_H - nh) // 2
    return resized, off_x, off_y


def project_point(pt_xy, matrix):
    arr = np.array([[[float(pt_xy[0]), float(pt_xy[1])]]], dtype=np.float32)
    out = cv2.perspectiveTransform(arr, matrix)[0][0]
    return float(out[0]), float(out[1])


def draw_ground_var_line(canvas, grass_mask, use_grass_mask, foot_xy, dir_xy, color, alpha=0.58, thickness=3):
    """Yerdeki ofsayt cizgisini dusuk opaklikla cizer (altindaki goruntu net kalir)."""
    h_img, w_img = canvas.shape[:2]
    dx, dy = dir_xy
    norm = math.hypot(dx, dy)
    if norm < 1e-4:
        return

    ux, uy = dx / norm, dy / norm
    p1 = (int(round(foot_xy[0] - ux * 2400)), int(round(foot_xy[1] - uy * 2400)))
    p2 = (int(round(foot_xy[0] + ux * 2400)), int(round(foot_xy[1] + uy * 2400)))
    ok, c1, c2 = cv2.clipLine((0, 0, w_img, h_img), p1, p2)
    if not ok:
        return

    overlay = canvas.copy()
    cv2.line(overlay, c1, c2, color, thickness, cv2.LINE_AA)

    if use_grass_mask:
        on_grass = grass_mask > 0
        blended_on = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0)
        blended_off = cv2.addWeighted(overlay, alpha * 0.30, canvas, 1.0 - alpha * 0.30, 0)
        canvas[on_grass] = blended_on[on_grass]
        canvas[~on_grass] = blended_off[~on_grass]
    else:
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)


def draw_vertical_guide(canvas, foot_xy, color, drop_height, is_selected, alpha=0.82):
    """Oyuncu omuz dikey kilavuzunu ve kucuk ayak noktasini ofsayt cizgilerinin USTUNE cizer."""
    fx, fy = int(round(foot_xy[0])), int(round(foot_xy[1]))
    top_y = max(0, fy - drop_height)

    overlay = canvas.copy()
    for yy in range(fy - 4, top_y, -7):
        y_end = max(top_y, yy - 3)
        cv2.line(overlay, (fx, yy), (fx, y_end), color, 2, cv2.LINE_AA)
    cv2.circle(overlay, (fx, top_y), 3, color, -1, cv2.LINE_AA)
    cv2.circle(overlay, (fx, fy), 4, color, -1, cv2.LINE_AA)
    cv2.circle(overlay, (fx, fy), 4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)

    if is_selected:
        cv2.circle(canvas, (fx, fy), 8, (0, 255, 160), 2, cv2.LINE_AA)


def render_clean_zoom_box(
    base_img,
    center_xy,
    size=148,
    half_window=28,
    lines_to_draw=None,
    guides_to_draw=None,
    crosshair=False,
):
    out = np.full((size, size, 3), 24, dtype=np.uint8)
    if base_img is None or center_xy is None:
        cv2.rectangle(out, (0, 0), (size - 1, size - 1), (160, 165, 175), 1)
        return out

    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    padded = cv2.copyMakeBorder(
        base_img, half_window, half_window, half_window, half_window,
        cv2.BORDER_CONSTANT, value=(24, 24, 24),
    )
    crop = padded[cy:cy + half_window * 2, cx:cx + half_window * 2]
    if crop.size == 0:
        return out

    out = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    scale = size / float(half_window * 2)

    def to_local(px, py):
        return (
            int(round((px - (cx - half_window)) * scale)),
            int(round((py - (cy - half_window)) * scale)),
        )

    if lines_to_draw:
        overlay = out.copy()
        for pt_xy, dir_xy, col in lines_to_draw:
            if pt_xy is None or dir_xy is None:
                continue
            dx, dy = dir_xy
            norm = math.hypot(dx, dy)
            if norm < 1e-4:
                continue
            ux, uy = dx / norm, dy / norm
            lx, ly = to_local(pt_xy[0], pt_xy[1])
            p1 = (int(round(lx - ux * size * 2)), int(round(ly - uy * size * 2)))
            p2 = (int(round(lx + ux * size * 2)), int(round(ly + uy * size * 2)))
            cv2.line(overlay, p1, p2, col, 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.50, out, 0.50, 0, dst=out)

    if guides_to_draw:
        overlay = out.copy()
        for pt_xy, drop_h, col in guides_to_draw:
            if pt_xy is None:
                continue
            lx, ly = to_local(pt_xy[0], pt_xy[1])
            top_ly = int(round(ly - drop_h * scale))
            for yy in range(ly - 3, max(-10, top_ly), -7):
                y_end = max(top_ly, yy - 3)
                cv2.line(overlay, (lx, yy), (lx, y_end), col, 1, cv2.LINE_AA)
            cv2.circle(overlay, (lx, top_ly), 2, col, -1, cv2.LINE_AA)
            cv2.circle(overlay, (lx, ly), 3, col, -1, cv2.LINE_AA)
            cv2.circle(overlay, (lx, ly), 4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.78, out, 0.22, 0, dst=out)

    if crosshair:
        mid = size // 2
        cv2.line(out, (mid, 0), (mid, size), (0, 255, 150), 1)
        cv2.line(out, (0, mid), (size, mid), (0, 255, 150), 1)
        cv2.circle(out, (mid, mid), 5, (0, 255, 150), 1, cv2.LINE_AA)

    cv2.rectangle(out, (0, 0), (size - 1, size - 1), (175, 180, 190), 1)
    return out


def render_2d_var_radar(def_norm, att_norm):
    pitch = cv2.resize(create_2d_pitch(), (320, 180))
    h, w = pitch.shape[:2]
    mx = int(w * 0.04)
    my = int(h * 0.06)
    inner_w = w - 2 * mx
    inner_h = h - 2 * my

    if def_norm is not None:
        dx = mx + int(np.clip(def_norm[0], 0.02, 0.98) * inner_w)
        dy = my + int(np.clip(def_norm[1], 0.05, 0.95) * inner_h)
        cv2.line(pitch, (dx, my), (dx, h - my), COLOR_DEF, 2, cv2.LINE_AA)
        cv2.circle(pitch, (dx, dy), 5, COLOR_DEF, -1, cv2.LINE_AA)
        cv2.circle(pitch, (dx, dy), 5, (255, 255, 255), 1, cv2.LINE_AA)

    if att_norm is not None:
        ax = mx + int(np.clip(att_norm[0], 0.02, 0.98) * inner_w)
        ay = my + int(np.clip(att_norm[1], 0.05, 0.95) * inner_h)
        cv2.line(pitch, (ax, my), (ax, h - my), COLOR_ATT, 2, cv2.LINE_AA)
        cv2.circle(pitch, (ax, ay), 5, COLOR_ATT, -1, cv2.LINE_AA)
        cv2.circle(pitch, (ax, ay), 5, (255, 255, 255), 1, cv2.LINE_AA)

    return pitch


def compute_var_geometry(state, img_w, img_h, grass_mask):
    """Kalibrasyon noktalarina gore ofsayt yon vektorlerini, 2D konumlari ve cm kararini hesaplar."""
    pts = state["cal_pts"]
    def_pt = state["def_pt"]
    att_pt = state["att_pt"]

    res = {
        "def_dir": None,
        "att_dir": None,
        "def_norm": None,
        "att_norm": None,
        "verdict_text": "KARAR BEKLENIYOR",
        "verdict_sub": "4 referans noktasi + 2 oyuncu secin",
        "verdict_color": (70, 75, 88),
        "has_verdict": False,
    }

    if len(pts) < 4:
        return res

    if state["mode"] == "vp":
        vp, fallback_dir = compute_vanishing_point(pts[0], pts[1], pts[2], pts[3])

        def get_dir(p):
            return (vp[0] - p[0], vp[1] - p[1]) if vp is not None else fallback_dir

        dir1 = (pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        dir2 = (pts[3][0] - pts[2][0], pts[3][1] - pts[2][1])

        ys = np.where(grass_mask > 0)[0]
        g_top = float(ys.min()) if ys.size > 0 else 0.0
        g_bot = float(ys.max()) if ys.size > 0 else float(img_h)
        g_span = max(20.0, g_bot - g_top)

        def vp_to_radar_norm(pt_xy, pt_dir, ref_y):
            x_p = line_x_at_y(pt_xy, pt_dir, ref_y)
            x_r1 = line_x_at_y(pts[0], dir1, ref_y)
            x_r2 = line_x_at_y(pts[2], dir2, ref_y)
            x_left = min(x_r1, x_r2)
            x_right = max(x_r1, x_r2)
            span_px = max(15.0, x_right - x_left)
            u = (x_p - x_left) / span_px

            if state["attack_right"]:
                pitch_x = (PITCH_LEN_M - BOX_LEN_M) + u * BOX_LEN_M
            else:
                pitch_x = u * BOX_LEN_M

            nx = float(np.clip(pitch_x / PITCH_LEN_M, 0.02, 0.98))
            ny = float(np.clip((pt_xy[1] - g_top) / g_span, 0.08, 0.92))
            return (nx, ny), x_p, span_px

        if def_pt is not None:
            res["def_dir"] = get_dir(def_pt)
        if att_pt is not None:
            res["att_dir"] = get_dir(att_pt)

        if def_pt is not None and att_pt is not None and res["def_dir"] and res["att_dir"]:
            y_mid = (def_pt[1] + att_pt[1]) * 0.5
            res["def_norm"], x_def, span_px = vp_to_radar_norm(def_pt, res["def_dir"], y_mid)
            res["att_norm"], x_att, _ = vp_to_radar_norm(att_pt, res["att_dir"], y_mid)

            px_diff = (x_att - x_def) if state["attack_right"] else (x_def - x_att)
            diff_m = px_diff * (BOX_LEN_M / span_px)
            diff_cm = int(round(abs(diff_m) * 100))
            res["has_verdict"] = True

            if diff_m > 0.05:
                res["verdict_text"] = "OFSAYT"
                res["verdict_sub"] = f"Hucumcu +{diff_cm} cm onde"
                res["verdict_color"] = (40, 45, 210)
            else:
                res["verdict_text"] = "TEMIZ (OFSAYT YOK)"
                res["verdict_sub"] = f"Savunma {diff_cm} cm onde/hizada"
                res["verdict_color"] = (35, 145, 70)
        elif def_pt is not None and res["def_dir"]:
            res["def_norm"], _, _ = vp_to_radar_norm(def_pt, res["def_dir"], float(def_pt[1]))
        elif att_pt is not None and res["att_dir"]:
            res["att_norm"], _, _ = vp_to_radar_norm(att_pt, res["att_dir"], float(att_pt[1]))
    else:
        src_pts = np.float32(pts)
        dst_pts = np.float32([
            [0.0, 0.0],
            [BOX_LEN_M, 0.0],
            [BOX_LEN_M, BOX_WID_M],
            [0.0, BOX_WID_M],
        ])
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        H_inv = cv2.getPerspectiveTransform(dst_pts, src_pts)

        def to_radar_norm(xm, ym):
            px_m = ((PITCH_LEN_M - BOX_LEN_M) + xm) if state["attack_right"] else xm
            py_m = ((PITCH_WID_M - BOX_WID_M) * 0.5) + ym
            return (px_m / PITCH_LEN_M, py_m / PITCH_WID_M)

        def_m = None
        att_m = None

        if def_pt is not None:
            def_m = project_point(def_pt, H)
            dy_step = 4.0 if def_m[1] < (BOX_WID_M * 0.5) else -4.0
            p_other = project_point((def_m[0], def_m[1] + dy_step), H_inv)
            res["def_dir"] = (p_other[0] - def_pt[0], p_other[1] - def_pt[1])
            res["def_norm"] = to_radar_norm(def_m[0], def_m[1])

        if att_pt is not None:
            att_m = project_point(att_pt, H)
            dy_step = 4.0 if att_m[1] < (BOX_WID_M * 0.5) else -4.0
            p_other = project_point((att_m[0], att_m[1] + dy_step), H_inv)
            res["att_dir"] = (p_other[0] - att_pt[0], p_other[1] - att_pt[1])
            res["att_norm"] = to_radar_norm(att_m[0], att_m[1])

        if def_m is not None and att_m is not None:
            diff_m = (att_m[0] - def_m[0]) if state["attack_right"] else (def_m[0] - att_m[0])
            diff_cm = int(round(abs(diff_m) * 100))
            res["has_verdict"] = True
            if diff_m > 0.05:
                res["verdict_text"] = "OFSAYT"
                res["verdict_sub"] = f"Hucumcu +{diff_cm} cm onde"
                res["verdict_color"] = (40, 45, 210)
            else:
                res["verdict_text"] = "TEMIZ (OFSAYT YOK)"
                res["verdict_sub"] = f"Savunma {diff_cm} cm onde/hizada"
                res["verdict_color"] = (35, 145, 70)

    return res


def render_match_canvas(base_img, grass_mask, state, geo, for_report=False):
    canvas = base_img.copy()
    pts = state["cal_pts"]
    sel = None if for_report else state["selected"]

    if len(pts) >= 2:
        cal_overlay = canvas.copy()
        if state["mode"] == "vp":
            cv2.line(cal_overlay, pts[0], pts[1], COLOR_CAL, 1 if for_report else 2, cv2.LINE_AA)
            if len(pts) >= 4:
                cv2.line(cal_overlay, pts[2], pts[3], COLOR_CAL, 1 if for_report else 2, cv2.LINE_AA)
        else:
            arr = np.array(pts, dtype=np.int32)
            cv2.polylines(cal_overlay, [arr], len(pts) == 4, COLOR_CAL, 1 if for_report else 2, cv2.LINE_AA)
        cal_alpha = 0.35 if for_report else 0.70
        cv2.addWeighted(cal_overlay, cal_alpha, canvas, 1.0 - cal_alpha, 0, dst=canvas)

    if not for_report:
        labels = ["C1-A", "C1-B", "C2-A", "C2-B"] if state["mode"] == "vp" else ["K1", "K2", "K3", "K4"]
        for idx, pt in enumerate(pts):
            is_sel = sel == f"cal_{idx}"
            cv2.circle(canvas, pt, 5, COLOR_CAL, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 5, (20, 20, 20), 1, cv2.LINE_AA)
            if is_sel:
                cv2.circle(canvas, pt, 9, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, labels[idx], (pt[0] + 8, pt[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 160), 2, cv2.LINE_AA)

    line_alpha = 0.56 if for_report else 0.62
    line_thick = 2 if for_report else 3

    if state["def_pt"] is not None and geo["def_dir"] is not None:
        draw_ground_var_line(
            canvas, grass_mask, state["use_grass_mask"],
            state["def_pt"], geo["def_dir"], COLOR_DEF,
            alpha=line_alpha, thickness=line_thick,
        )

    if state["att_pt"] is not None and geo["att_dir"] is not None:
        draw_ground_var_line(
            canvas, grass_mask, state["use_grass_mask"],
            state["att_pt"], geo["att_dir"], COLOR_ATT,
            alpha=line_alpha, thickness=line_thick,
        )

    if state["def_pt"] is not None:
        draw_vertical_guide(canvas, state["def_pt"], COLOR_DEF, state["def_drop"], sel == "def")

    if state["att_pt"] is not None:
        draw_vertical_guide(canvas, state["att_pt"], COLOR_ATT, state["att_drop"], sel == "att")

    if geo["has_verdict"]:
        cv2.rectangle(canvas, (14, 14), (320, 72), geo["verdict_color"], -1)
        cv2.rectangle(canvas, (14, 14), (320, 72), (255, 255, 255), 2)
        cv2.putText(canvas, f"VAR: {geo['verdict_text']}", (24, 41),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, geo["verdict_sub"], (24, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

    return canvas


def save_broadcast_report(base_img, grass_mask, state, geo, radar_img, mode_label):
    rep_w, rep_h = 1200, 820
    report = np.full((rep_h, rep_w, 3), 22, dtype=np.uint8)

    clean_canvas = render_match_canvas(base_img, grass_mask, state, geo, for_report=True)

    top_h = 560
    h, w = clean_canvas.shape[:2]
    scale = min((rep_w - 40) / float(w), (top_h - 24) / float(h))
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(clean_canvas, (nw, nh), interpolation=cv2.INTER_AREA)
    ox = (rep_w - nw) // 2
    oy = 16 + (top_h - 24 - nh) // 2
    report[oy:oy + nh, ox:ox + nw] = resized
    cv2.rectangle(report, (ox - 1, oy - 1), (ox + nw, oy + nh), (90, 96, 110), 1)

    y0 = 582
    cv2.line(report, (20, y0 - 10), (rep_w - 20, y0 - 10), (70, 76, 90), 2)

    lines_info = [
        (state["def_pt"], geo["def_dir"], COLOR_DEF),
        (state["att_pt"], geo["att_dir"], COLOR_ATT),
    ]
    guides_info = [
        (state["def_pt"], state["def_drop"], COLOR_DEF),
        (state["att_pt"], state["att_drop"], COLOR_ATT),
    ]

    def_crop = render_clean_zoom_box(
        base_img, state["def_pt"], size=185, half_window=44,
        lines_to_draw=lines_info, guides_to_draw=guides_info, crosshair=False,
    )
    att_crop = render_clean_zoom_box(
        base_img, state["att_pt"], size=185, half_window=44,
        lines_to_draw=lines_info, guides_to_draw=guides_info, crosshair=False,
    )

    report[y0:y0 + 185, 24:24 + 185] = def_crop
    cv2.rectangle(report, (24, y0), (24 + 185, y0 + 185), COLOR_DEF, 2)
    cv2.putText(report, "SAVUNMACI YAKIN", (36, y0 + 209), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 165, 70), 2, cv2.LINE_AA)

    report[y0:y0 + 185, 230:230 + 185] = att_crop
    cv2.rectangle(report, (230, y0), (230 + 185, y0 + 185), COLOR_ATT, 2)
    cv2.putText(report, "HUCUMCU YAKIN", (248, y0 + 209), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (85, 95, 250), 2, cv2.LINE_AA)

    radar_r = cv2.resize(radar_img, (320, 185))
    report[y0:y0 + 185, 438:438 + 320] = radar_r
    cv2.rectangle(report, (438, y0), (438 + 320, y0 + 185), (170, 175, 185), 1)
    cv2.putText(report, "2D SAHA KONUM RADARI", (492, y0 + 209), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 145), 2, cv2.LINE_AA)

    cx0 = 782
    cv2.rectangle(report, (cx0, y0), (rep_w - 24, y0 + 78), geo["verdict_color"], -1)
    cv2.rectangle(report, (cx0, y0), (rep_w - 24, y0 + 78), (255, 255, 255), 2)
    cv2.putText(report, f"KARAR: {geo['verdict_text']}", (cx0 + 16, y0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(report, geo["verdict_sub"], (cx0 + 16, y0 + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)

    meta_lines = [
        f"Yontem : {mode_label}",
        f"Tarih  : {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}",
        "VAR Ofsayt Analiz Raporu",
    ]
    my = y0 + 114
    for line in meta_lines:
        cv2.putText(report, line, (cx0 + 10, my), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 220, 230), 1, cv2.LINE_AA)
        my += 28

    fname = f"outputs/var_rapor_{datetime.now().strftime('%H%M%S')}.png"
    cv2.imwrite(fname, report)
    return fname


def get_point_by_key(state, key):
    if key is None:
        return None
    if key == "def":
        return state["def_pt"]
    if key == "att":
        return state["att_pt"]
    if key.startswith("cal_"):
        idx = int(key.split("_")[1])
        if 0 <= idx < len(state["cal_pts"]):
            return state["cal_pts"][idx]
    return None


def set_point_by_key(state, key, new_pt):
    if key is None:
        return
    if key == "def":
        state["def_pt"] = new_pt
    elif key == "att":
        state["att_pt"] = new_pt
    elif key.startswith("cal_"):
        idx = int(key.split("_")[1])
        if 0 <= idx < len(state["cal_pts"]):
            state["cal_pts"][idx] = new_pt


def get_key_label(state, key):
    if key is None:
        return "Yok"
    if key == "def":
        return "Savunmaci (Mavi)"
    if key == "att":
        return "Hucumcu (Kirmizi)"
    if key.startswith("cal_"):
        idx = int(key.split("_")[1])
        names = ["C1-A", "C1-B", "C2-A", "C2-B"] if state["mode"] == "vp" else ["K1", "K2", "K3", "K4"]
        return f"Saha Noktasi ({names[idx]})"
    return "Yok"


def find_nearest_point_key(state, ix, iy, threshold=15.0):
    candidates = []
    if state["att_pt"] is not None:
        candidates.append(("att", state["att_pt"]))
    if state["def_pt"] is not None:
        candidates.append(("def", state["def_pt"]))
    for idx, pt in enumerate(state["cal_pts"]):
        candidates.append((f"cal_{idx}", pt))

    best_key = None
    best_d = threshold
    for k, (px, py) in candidates:
        d = math.hypot(ix - px, iy - py)
        if d < best_d:
            best_d = d
            best_key = k
    return best_key


def main():
    os.makedirs("outputs", exist_ok=True)

    state = {
        "loaded": False,
        "view_img": None,
        "grass_mask": None,
        "off_x": 0,
        "off_y": 0,
        "mode": "vp",           
        "cal_pts": [],
        "def_pt": None,
        "att_pt": None,
        "def_drop": 42,
        "att_drop": 42,
        "selected": None,
        "dragging": False,
        "loupe_focus": "cursor",
        "cursor": None,
        "hover_btn": None,
        "pending_action": None,
        "attack_right": True,
        "use_grass_mask": True,
        "is_fullscreen": False,
        "status": "Fotograf yuklemek icin ortadaki butona tikla",
    }

    def load_scene(img_bgr, label):
        v_img, ox, oy = fit_image_to_view(img_bgr)
        state["view_img"] = v_img
        state["grass_mask"] = build_grass_hull(v_img)
        state["off_x"] = ox
        state["off_y"] = oy
        state["loaded"] = True
        state["cal_pts"].clear()
        state["def_pt"] = None
        state["att_pt"] = None
        state["selected"] = None
        state["dragging"] = False
        state["cursor"] = None
        state["status"] = f"Yuklendi: {label}"

    def on_mouse(event, mx, my, flags, param):
        if not state["loaded"]:
            if event == cv2.EVENT_MOUSEMOVE:
                if point_in_rect(mx, my, BTN_UPLOAD):
                    state["hover_btn"] = "upload"
                elif point_in_rect(mx, my, BTN_DEMO):
                    state["hover_btn"] = "demo"
                else:
                    state["hover_btn"] = None
            elif event == cv2.EVENT_LBUTTONDOWN:
                if point_in_rect(mx, my, BTN_UPLOAD):
                    state["pending_action"] = "open"
                elif point_in_rect(mx, my, BTN_DEMO):
                    state["pending_action"] = "demo"
            return

        view_img = state["view_img"]
        ix = mx - state["off_x"]
        iy = my - state["off_y"]
        ih, iw = view_img.shape[:2]
        inside = (0 <= ix < iw) and (0 <= iy < ih)
        state["cursor"] = (ix, iy) if inside else None

        if event == cv2.EVENT_MOUSEMOVE:
            if state["dragging"] and state["selected"] is not None and inside:
                set_point_by_key(state, state["selected"], (ix, iy))
                state["loupe_focus"] = "selected"
            elif inside:
                state["loupe_focus"] = "cursor"

        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = False

        elif event == cv2.EVENT_LBUTTONDOWN and inside:
            hit_key = find_nearest_point_key(state, ix, iy, threshold=16.0)
            if hit_key is not None:
                state["selected"] = hit_key
                state["dragging"] = True
                state["loupe_focus"] = "selected"
                state["status"] = f"Secildi: {get_key_label(state, hit_key)} (Ok tuslari / Surukle)"
                return

            if len(state["cal_pts"]) < 4:
                state["cal_pts"].append((ix, iy))
                state["selected"] = f"cal_{len(state['cal_pts']) - 1}"
                state["loupe_focus"] = "selected"
            elif state["def_pt"] is None:
                state["def_pt"] = (ix, iy)
                state["selected"] = "def"
                state["loupe_focus"] = "selected"
                state["status"] = "Savunmaci eklendi (Ok tuslari: 1px ayar)"
            elif state["att_pt"] is None:
                state["att_pt"] = (ix, iy)
                state["selected"] = "att"
                state["loupe_focus"] = "selected"
                state["status"] = "Hucumcu eklendi (Ok tuslari: 1px ayar)"

        elif event == cv2.EVENT_RBUTTONDOWN:
            state["dragging"] = False
            if state["att_pt"] is not None:
                state["att_pt"] = None
                state["selected"] = "def"
            elif state["def_pt"] is not None:
                state["def_pt"] = None
                state["selected"] = "cal_3" if len(state["cal_pts"]) == 4 else None
            elif state["cal_pts"]:
                state["cal_pts"].pop()
                state["selected"] = f"cal_{len(state['cal_pts']) - 1}" if state["cal_pts"] else None

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, TOTAL_W, TOTAL_H)
    cv2.setMouseCallback(WIN_NAME, on_mouse)
    cv2.imshow(WIN_NAME, np.full((TOTAL_H, TOTAL_W, 3), 22, dtype=np.uint8))
    maximize_window(WIN_NAME)

    while True:
        if state["pending_action"] == "open":
            state["pending_action"] = None
            new_path = pick_image_file(state["is_fullscreen"])
            if new_path and os.path.exists(new_path):
                loaded = cv2.imread(new_path)
                if loaded is not None:
                    load_scene(loaded, os.path.basename(new_path))
        elif state["pending_action"] == "demo":
            state["pending_action"] = None
            load_scene(create_demo_match_image(), "Demo Sahnesi")

        screen = np.full((TOTAL_H, TOTAL_W, 3), 22, dtype=np.uint8)
        mode_short = "2 Cizgi (Eksik Saha)" if state["mode"] == "vp" else "4 Kose (Homography)"

        if state["loaded"]:
            view_img = state["view_img"]
            grass_mask = state["grass_mask"]
            ih, iw = view_img.shape[:2]
            geo = compute_var_geometry(state, iw, ih, grass_mask)
            canvas = render_match_canvas(view_img, grass_mask, state, geo, for_report=False)
            ox, oy = state["off_x"], state["off_y"]
            screen[oy:oy + ih, ox:ox + iw] = canvas
        else:
            screen[:, 0:VIEW_W] = render_welcome_view(state["hover_btn"])
            geo = {
                "def_dir": None,
                "att_dir": None,
                "def_norm": None,
                "att_norm": None,
                "verdict_text": "FOTOGRAF BEKLENIYOR",
                "verdict_sub": "Ortadaki butondan mac fotografi yukleyin",
                "verdict_color": (60, 66, 78),
                "has_verdict": False,
            }

        px = VIEW_W
        cv2.rectangle(screen, (px, 0), (TOTAL_W, TOTAL_H), (26, 29, 36), -1)
        cv2.line(screen, (px, 0), (px, TOTAL_H), (70, 75, 88), 2)

        cv2.putText(screen, "VAR OFSAYT ANALIZI", (px + 16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.64, (0, 230, 145), 2, cv2.LINE_AA)
        cv2.putText(screen, f"Mod: {mode_short}", (px + 16, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1, cv2.LINE_AA)

        if not state["loaded"]:
            step_text = "Baslamak icin FOTOGRAF YUKLE'ye bas"
        else:
            step_idx = len(state["cal_pts"])
            if step_idx == 4:
                if state["def_pt"] is not None:
                    step_idx = 5
                if state["att_pt"] is not None:
                    step_idx = 6
            step_list = STEPS_VP if state["mode"] == "vp" else STEPS_BOX
            step_text = step_list[step_idx]

        cv2.rectangle(screen, (px + 14, 60), (TOTAL_W - 14, 92), (42, 48, 60), -1)
        cv2.putText(screen, step_text, (px + 20, 81),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.rectangle(screen, (px + 14, 100), (TOTAL_W - 14, 154), geo["verdict_color"], -1)
        cv2.putText(screen, geo["verdict_text"], (px + 22, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(screen, geo["verdict_sub"], (px + 22, 146),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)

        if state["loaded"]:
            sel_pt = get_point_by_key(state, state["selected"])
            if state["loupe_focus"] == "selected" and sel_pt is not None:
                loupe_pt = sel_pt
                loupe_title = f"TAKIP: {get_key_label(state, state['selected'])[:16]}"
            else:
                loupe_pt = state["cursor"] if state["cursor"] is not None else sel_pt
                loupe_title = "4x BUYUTEC (Fare)"

            loupe_lines = []
            if len(state["cal_pts"]) >= 2:
                p0, p1 = state["cal_pts"][0], state["cal_pts"][1]
                loupe_lines.append((p0, (p1[0] - p0[0], p1[1] - p0[1]), COLOR_CAL))
            if len(state["cal_pts"]) >= 4:
                p2, p3 = state["cal_pts"][2], state["cal_pts"][3]
                loupe_lines.append((p2, (p3[0] - p2[0], p3[1] - p2[1]), COLOR_CAL))
            if state["def_pt"] is not None and geo["def_dir"] is not None:
                loupe_lines.append((state["def_pt"], geo["def_dir"], COLOR_DEF))
            if state["att_pt"] is not None and geo["att_dir"] is not None:
                loupe_lines.append((state["att_pt"], geo["att_dir"], COLOR_ATT))

            loupe_guides = [
                (state["def_pt"], state["def_drop"], COLOR_DEF),
                (state["att_pt"], state["att_drop"], COLOR_ATT),
            ]
            loupe = render_clean_zoom_box(
                state["view_img"], loupe_pt, size=146, half_window=22,
                lines_to_draw=loupe_lines, guides_to_draw=loupe_guides, crosshair=True,
            )
        else:
            loupe = render_clean_zoom_box(None, None, size=146)
            loupe_title = "4x BUYUTEC"

        screen[164:310, px + 14:px + 160] = loupe
        cv2.putText(screen, loupe_title, (px + 14, 326),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 235, 160), 1, cv2.LINE_AA)

        ix_col = px + 170
        cv2.putText(screen, "Hucum Yonu:", (ix_col, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 180, 190), 1, cv2.LINE_AA)
        cv2.putText(screen, "SAGA ->" if state["attack_right"] else "<- SOLA", (ix_col, 204),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 225, 255), 2, cv2.LINE_AA)

        cv2.putText(screen, "Cim Maskesi:", (ix_col, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 180, 190), 1, cv2.LINE_AA)
        cv2.putText(screen, "ACIK" if state["use_grass_mask"] else "KAPALI", (ix_col, 254),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 140), 2, cv2.LINE_AA)

        cv2.putText(screen, "Secili Nokta:", (ix_col, 284), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 180, 190), 1, cv2.LINE_AA)
        cv2.putText(screen, get_key_label(state, state["selected"])[:17], (ix_col, 304),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255), 1, cv2.LINE_AA)

        cv2.putText(screen, "2D KONUM RADARI", (px + 16, 352),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 145), 2, cv2.LINE_AA)
        radar_img = render_2d_var_radar(geo["def_norm"], geo["att_norm"])
        screen[360:360 + radar_img.shape[0], px + 20:px + 20 + radar_img.shape[1]] = radar_img
        cv2.rectangle(screen, (px + 20, 360), (px + 20 + radar_img.shape[1], 360 + radar_img.shape[0]), (160, 165, 175), 1)

        controls = [
            "Sol Tik (Noktaya): Sec / Surukle",
            "Ok Tuslari : Secili noktayi 1px kaydir",
            "TAB : Nokta gecisi | W/X : Omuz boyu",
            "V : Mod (2 Cizgi / 4 Kose) | Y : Yon",
            "O : Foto Sec | D : Demo | M : Cim Maske",
            "R : Sifirla | S : Rapor | F : Tam Ekran",
        ]
        cy = 562
        for line in controls:
            cv2.putText(screen, line, (px + 14, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (205, 210, 220), 1, cv2.LINE_AA)
            cy += 20

        cv2.rectangle(screen, (px + 14, TOTAL_H - 32), (TOTAL_W - 14, TOTAL_H - 8), (38, 44, 54), -1)
        cv2.putText(screen, state["status"][:42], (px + 20, TOTAL_H - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.41, (170, 235, 195), 1, cv2.LINE_AA)

        cv2.imshow(WIN_NAME, screen)

        if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

        key = cv2.waitKeyEx(15)
        if key == -1:
            continue

        nudge_dx, nudge_dy = 0, 0
        if key in (2424832, 65361):
            nudge_dx = -1
        elif key in (2490368, 65362):
            nudge_dy = -1
        elif key in (2555904, 65363):
            nudge_dx = 1
        elif key in (2621440, 65364):
            nudge_dy = 1

        if (nudge_dx != 0 or nudge_dy != 0) and state["loaded"]:
            cur_pt = get_point_by_key(state, state["selected"])
            if cur_pt is not None:
                ih, iw = state["view_img"].shape[:2]
                nx = int(np.clip(cur_pt[0] + nudge_dx, 0, iw - 1))
                ny = int(np.clip(cur_pt[1] + nudge_dy, 0, ih - 1))
                set_point_by_key(state, state["selected"], (nx, ny))
                state["loupe_focus"] = "selected"
            continue

        if not (0 <= key < 256):
            continue

        if key in (ord("q"), 27):
            break
        elif key == ord("f"):
            state["is_fullscreen"] = not state["is_fullscreen"]
            prop = cv2.WINDOW_FULLSCREEN if state["is_fullscreen"] else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, prop)
        elif key == ord("o"):
            state["pending_action"] = "open"
        elif key == ord("d"):
            state["pending_action"] = "demo"
        elif not state["loaded"]:
            continue
        elif key == 9:  # TAB
            existing = [f"cal_{i}" for i in range(len(state["cal_pts"]))]
            if state["def_pt"] is not None:
                existing.append("def")
            if state["att_pt"] is not None:
                existing.append("att")
            if existing:
                if state["selected"] in existing:
                    nxt = (existing.index(state["selected"]) + 1) % len(existing)
                    state["selected"] = existing[nxt]
                else:
                    state["selected"] = existing[0]
                state["loupe_focus"] = "selected"
                state["status"] = f"Secili: {get_key_label(state, state['selected'])}"
        elif key == ord("w"):
            if state["selected"] in ("def", "att"):
                dk = "def_drop" if state["selected"] == "def" else "att_drop"
                state[dk] = min(140, state[dk] + 6)
                state["loupe_focus"] = "selected"
        elif key == ord("x"):
            if state["selected"] in ("def", "att"):
                dk = "def_drop" if state["selected"] == "def" else "att_drop"
                state[dk] = max(10, state[dk] - 6)
                state["loupe_focus"] = "selected"
        elif key == ord("v"):
            state["mode"] = "box" if state["mode"] == "vp" else "vp"
            state["cal_pts"].clear()
            state["def_pt"] = None
            state["att_pt"] = None
            state["selected"] = None
            state["status"] = "Mod: 4 Kose" if state["mode"] == "box" else "Mod: 2 Cizgi (Eksik Saha)"
        elif key == ord("y"):
            state["attack_right"] = not state["attack_right"]
            state["status"] = "Hucum yonu cevrildi"
        elif key == ord("m"):
            state["use_grass_mask"] = not state["use_grass_mask"]
            state["status"] = f"Cim maskesi: {'Acik' if state['use_grass_mask'] else 'Kapali'}"
        elif key == ord("r"):
            state["cal_pts"].clear()
            state["def_pt"] = None
            state["att_pt"] = None
            state["selected"] = None
            state["status"] = "Tum noktalar sifirlandi"
        elif key == ord("s"):
            fname = save_broadcast_report(
                state["view_img"], state["grass_mask"], state, geo, radar_img, mode_short
            )
            state["status"] = f"Rapor kaydedildi: {os.path.basename(fname)}"

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()