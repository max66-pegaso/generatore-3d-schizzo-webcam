import os, sys, glob, time, subprocess, cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.interpolate import interp1d
from skimage.measure import marching_cubes
import trimesh
import pyvista as pv

try:
    import cairosvg
    HAS_SVG = True
except ImportError:
    HAS_SVG = False

A4_S, A4_L, PPM = 210.0, 297.0, 5.0

def order_points(pts):
    r = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    r[0], r[2] = pts[np.argmin(s)], pts[np.argmax(s)]
    d = np.diff(pts, axis=1)
    r[1], r[3] = pts[np.argmin(d)], pts[np.argmax(d)]
    return r

def estrai_std(bgr):
    blur = cv2.GaussianBlur(bgr[:, :, 2], (5, 5), 0)
    ed = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 8)
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cl = cv2.morphologyEx(cv2.dilate(ed, kd, 1), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    cnts, _ = cv2.findContours(cl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(cl)
    val = [c for c in cnts if cv2.contourArea(c) > 350]
    if val:
        for c in val: cv2.drawContours(out, [c], -1, 255, -1)
        out = cv2.erode(out, kd, 1)
    return out

GREEN_SENS = [10]

def estrai_verde(bgr):
    b, g, r = cv2.split(bgr.astype(np.int16))
    # Eccesso di verde puro rispetto a Rosso e Blu: funziona con qualsiasi luce!
    green_excess = g - np.maximum(r, b)
    mg_raw = np.where(green_excess > GREEN_SENS[0], 255, 0).astype(np.uint8)
    mg = cv2.morphologyEx(mg_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mg = cv2.dilate(mg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), 1)
    # Nero puro: scuro su tutti i canali e NON verde
    lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(cv2.GaussianBlur(lum, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mb = cv2.bitwise_and(dark, cv2.bitwise_not(cv2.dilate(mg, np.ones((7, 7), np.uint8))))
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cb = cv2.morphologyEx(cv2.dilate(mb, kd, 1), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)))
    cnts_b, _ = cv2.findContours(cb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    body = np.zeros_like(cb)
    vb = [c for c in cnts_b if cv2.contourArea(c) > 500]
    if not vb: return body, None, mg
    mc = max(vb, key=cv2.contourArea)
    cv2.drawContours(body, [mc], -1, 255, -1)
    body = cv2.erode(body, kd, 1)
    bx, by, bw, bh = cv2.boundingRect(mc)
    bdil = cv2.dilate(body, np.ones((15, 15), np.uint8))
    cut_y = min(mg.shape[0] - 1, by + bh + 18)
    mg[cut_y - 3 : cut_y + 3, :] = 0
    cnts_g, _ = cv2.findContours(mg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cuts, secs = [], []
    for c in cnts_g:
        if cv2.contourArea(c) < 60: continue
        gx, gy, gw, gh = cv2.boundingRect(c)
        cm = np.zeros_like(mg); cv2.drawContours(cm, [c], -1, 255, -1)
        if np.any(cv2.bitwise_and(cm, bdil) > 0): cuts.append(gx + gw / 2.0)
        elif gy > (by + bh * 0.5):
            fs = cv2.morphologyEx(cm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            cs, _ = cv2.findContours(fs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cs:
                sm = max(cs, key=cv2.contourArea)
                sx, sy, sw, sh = cv2.boundingRect(sm)
                ms = np.zeros_like(mg); cv2.drawContours(ms, [sm], -1, 255, -1)
                my = sy + sh // 2
                th, bh_m = ms[sy:my, sx:sx+sw], ms[my:sy+sh, sx:sx+sw]
                wt = (np.max(np.sum(th > 0, axis=1)) / PPM) if th.size > 0 else (sw / PPM)
                wb = (np.max(np.sum(bh_m > 0, axis=1)) / PPM) if bh_m.size > 0 else (sw / PPM)
                secs.append({"cx": sx + sw / 2.0, "wt": max(1.0, wt), "wb": max(1.0, wb)})
    prof = None
    if cuts and secs:
        p = []
        for tx in sorted(cuts):
            bs = min(secs, key=lambda s: abs(s["cx"] - tx))
            if abs(bs["cx"] - tx) < (bw * 0.35):
                p.append((np.clip((tx - bx) / float(max(1, bw)), 0.0, 1.0), bs["wt"], bs["wb"]))
        if p: prof = sorted(p, key=lambda i: i[0])
    return body, prof, mg

def acquisisci_da_webcam(use_green=False):
    cap = None
    for idx in [2, 1, 0]:
        t = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if t.isOpened() and t.read()[0]: cap = t; break
        t.release()
    if cap is None: return None, None, None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cw, mlen, csec = None, None, None
    click_state = {"snap": False, "cancel": False}
    def on_mouse(event, x, y, flags, param):
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP):
            click_state["snap"] = True
        elif event in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_RBUTTONUP):
            click_state["cancel"] = True
    cv2.namedWindow("Webcam A4", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow("Webcam A4", 1024, 576)
    cv2.setMouseCallback("Webcam A4", on_mouse)
    while True:
        ret, frame = cap.read()
        if not ret: break
        disp = frame.copy()
        _, th = cv2.threshold(cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (7, 7), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        quad = None
        if cnts:
            lg = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(lg) > (frame.shape[0] * frame.shape[1] * 0.10):
                ap = cv2.approxPolyDP(lg, 0.02 * cv2.arcLength(lg, True), True)
                if len(ap) == 4: quad = order_points(ap.reshape(4, 2))
        f_ok, s_ok, n_s, l_mm, w_mm = False, False, 0, 0.0, 0.0
        if quad is not None:
            f_ok = True
            cv2.polylines(disp, [quad.astype(np.int32).reshape((-1, 1, 2))], True, (0, 255, 0), 3)
            tw, th_m = (A4_L, A4_S) if np.linalg.norm(quad[1]-quad[0]) >= np.linalg.norm(quad[3]-quad[0]) else (A4_S, A4_L)
            ow, oh = int(tw * PPM), int(th_m * PPM)
            dst = np.array([[0, 0], [ow-1, 0], [ow-1, oh-1], [0, oh-1]], dtype="float32")
            warp = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(quad, dst), (ow, oh))
            m = int(12 * PPM); inn = warp[m:-m, m:-m]
            if use_green:
                mobj, csec, mg = estrai_verde(inn); n_s = len(csec) if csec else 0
            else:
                mobj = estrai_std(inn); mg, csec = None, None
            coords = cv2.findNonZero(mobj)
            if coords is not None:
                s_ok = True
                ov = np.zeros((oh, ow, 3), dtype=np.uint8); ov[m:-m, m:-m][mobj > 0] = (0, 255, 0)
                if mg is not None: ov[m:-m, m:-m][mg > 0] = (0, 220, 255)
                disp = cv2.addWeighted(disp, 1.0, cv2.warpPerspective(ov, cv2.getPerspectiveTransform(dst, quad), (disp.shape[1], disp.shape[0])), 0.45, 0)
                _, _, wp, hp = cv2.boundingRect(coords)
                l_mm, w_mm = max(wp, hp)/PPM, min(wp, hp)/PPM; mlen = l_mm
                cw = np.full_like(mobj, 255); cw[mobj > 0] = 0
        cv2.rectangle(disp, (15, 15), (225, 65), (0, 220, 0) if f_ok else (0, 0, 255), -1)
        cv2.putText(disp, "FOGLIO A4", (40, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.rectangle(disp, (240, 15), (450, 65), (0, 220, 0) if s_ok else (0, 0, 255), -1)
        cv2.putText(disp, "SCHIZZO", (285, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        if use_green:
            cv2.rectangle(disp, (465, 15), (700, 65), (0, 220, 0) if n_s > 0 else (0, 0, 255), -1)
            cv2.putText(disp, f"SEZIONI: {n_s}", (490, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        elif s_ok:
            cv2.rectangle(disp, (465, 15), (830, 65), (0, 0, 0), -1)
            cv2.putText(disp, f"{l_mm:.1f} x {w_mm:.1f} mm", (485, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.rectangle(disp, (15, disp.shape[0]-55), (620, disp.shape[0]-15), (0, 0, 0), -1)
        cv2.putText(disp, "Click SX / [SPAZIO] Scatta | Click DX / [ESC] Esci", (25, disp.shape[0]-28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Webcam A4", cv2.resize(disp, (1024, 576)))
        k = cv2.waitKey(1) & 0xFF
        if k == 27 or click_state["cancel"]: cw = None; break
        elif (k == 32 or click_state["snap"]) and cw is not None: break
        elif k in (ord("+"), ord("=")): GREEN_SENS[0] = max(5, GREEN_SENS[0] - 3)
        elif k in (ord("-"), ord("_")): GREEN_SENS[0] = min(60, GREEN_SENS[0] + 3)
        click_state["snap"] = False
    cap.release(); cv2.destroyAllWindows()
    if cw is not None:
        fn = f"scatto_A4_{time.strftime('%Y%m%d_%H%M%S')}.png"; cv2.imwrite(fn, cw)
        return fn, mlen, csec
    return None, None, None

def load_mask(fp, max_dim=300):
    img = cv2.imdecode(np.frombuffer(cairosvg.svg2png(url=fp, scale=3.0, background_color="white"), np.uint8), -1) if fp.lower().endswith(".svg") else cv2.imread(fp, -1)
    if len(img.shape) == 3 and img.shape[2] == 4:
        a = img[:, :, 3] / 255.0; ig = (cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)*a + 255*(1-a)).astype(np.uint8)
    else: ig = img[:, :, 2] if len(img.shape) == 3 else img
    _, m = cv2.threshold(cv2.GaussianBlur(ig, (5, 5), 0), 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    c = np.argwhere(m > 0); y0, x0 = c.min(0); y1, x1 = c.max(0) + 1; m = m[y0:y1, x0:x1]
    h, w = m.shape
    if max(h, w) > max_dim:
        r = max_dim / float(max(h, w)); m = (cv2.resize(m.astype(np.float32), (int(w*r), int(h*r)), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    return np.pad(m, 8, mode='constant')

def silhouette_to_3d_mesh(fp, max_t=20.0, sm=2.0, pw=0.55, mm=None, max_dim=200, cap=60.0, sec=None, sec_max_mm=None):
    m = load_mask(fp, max_dim); soft = gaussian_filter(m.astype(np.float32), 1.0)
    sdf = gaussian_filter(distance_transform_edt(soft > 0.5) - distance_transform_edt(soft <= 0.5), max(0.5, sm*0.4))
    md = sdf.max(); hp, wp = m.shape; sxy = (mm / float(max(hp-16, wp-16))) if (mm and mm > 0) else 0.25
    zp = np.power(np.clip(sdf / md, 0.0, 1.0), pw)
    if sm > 0: zp = gaussian_filter(zp, sm*0.5) * (sdf > 0)
    if cap and cap < max_t: zp = gaussian_filter(np.minimum(zp, max(0.05, cap/max_t)), max(0.8, sm*0.4)) * (sdf > 0)
    if sec:
        max_raw = max(max(s[1] + s[2] for s in sec), 0.1)
        scale_sec = (sec_max_mm / max_raw) if (sec_max_mm and sec_max_mm > 0) else 1.0
        xs = [0.0] + [s[0] for s in sec] + [1.0]
        wt = [s[1] * scale_sec for s in sec]
        wb = [s[2] * scale_sec for s in sec]
        wt_full = [wt[0]*0.35] + wt + [wt[-1]*0.35]
        wb_full = [wb[0]*0.35] + wb + [wb[-1]*0.35]
        xn = np.linspace(0.0, 1.0, wp); mult = max_t / 18.0
        hzt = (interp1d(xs, wt_full, fill_value="extrapolate")(xn) * mult) / sxy
        hzb = (interp1d(xs, wb_full, fill_value="extrapolate")(xn) * mult) / sxy
        lht, lhb = np.maximum((zp * hzt[None, :])[:, :, None], 0.1), np.maximum((zp * hzb[None, :])[:, :, None], 0.1)
        mhz = max(np.max(hzt), np.max(hzb))
    else:
        hz = (max_t / 2.0) / sxy; lht = lhb = np.maximum((zp * hz)[:, :, None], 0.1); mhz = hz
    zc = np.arange(-(int(np.ceil(mhz))+4), int(np.ceil(mhz))+5, dtype=np.float32)[None, None, :]
    vol = np.where(sdf[:, :, None] > 0, 1.0 - (zc / np.where(zc >= 0, lht, lhb))**2, -1.0 + (sdf[:, :, None]/md))
    v, f, _, _ = marching_cubes(gaussian_filter(vol, 1.25), 0.0, spacing=(sxy, sxy, sxy))
    vxyz = np.column_stack((v[:, 1], v[:, 0], v[:, 2])); vxyz -= vxyz.mean(0)
    mesh = trimesh.Trimesh(vertices=vxyz, faces=f, process=True); trimesh.smoothing.filter_taubin(mesh, iterations=8); mesh.fix_normals()
    return mesh

def avvia_interfaccia(init_f=None):
    pl = pv.Plotter(title="Generatore 3D - Schizzo & Webcam A4", window_size=[1150, 620]); pl.set_background("#f0f2f5")
    p = {"t": 18.0, "s": 2.0, "p": 0.55, "c": 60.0}; st = {"f": init_f, "mm": None, "sec": None, "smm": None, "gm": False, "act": None, "st": None, "inf": None}
    def agg(rc=False):
        if not st["f"] or not os.path.exists(st["f"]): return
        tm = silhouette_to_3d_mesh(st["f"], p["t"], p["s"], p["p"], st["mm"], 140, p["c"], st["sec"], st["smm"])
        if st["act"]: pl.remove_actor(st["act"], render=False)
        st["act"] = pl.add_mesh(pv.PolyData(tm.vertices, np.hstack((np.full((len(tm.faces), 1), 3, dtype=np.int32), tm.faces)).ravel()), color="#4a90e2", smooth_shading=True, specular=0.4, specular_power=25, reset_camera=rc)
        if st["inf"]: pl.remove_actor(st["inf"], render=False)
        st["inf"] = pl.add_text(f"File: {os.path.basename(st['f'])}" + (f" | {st['mm']:.1f} mm" if st["mm"] else "") + (f" | Sez: {len(st['sec'])}" if st["sec"] else ""), position=(20, 515), font_size=10, color="#2c3e50")
        pl.render()
    pl.add_axes()
    pl.add_slider_widget(lambda v: (p.update(t=v), agg(False)), [2.0, 60.0], value=18.0, title="Spessore (mm)", pointa=(0.03, 0.12), pointb=(0.24, 0.12), style='modern')
    pl.add_slider_widget(lambda v: (p.update(c=v), agg(False)), [2.0, 60.0], value=60.0, title="Limite Max (mm)", pointa=(0.27, 0.12), pointb=(0.48, 0.12), style='modern')
    pl.add_slider_widget(lambda v: (p.update(s=v), agg(False)), [0.5, 8.0], value=2.0, title="Morbidezza", pointa=(0.51, 0.12), pointb=(0.72, 0.12), style='modern')
    pl.add_slider_widget(lambda v: (p.update(p=v), agg(False)), [0.05, 1.2], value=0.55, title="Bombatura", pointa=(0.75, 0.12), pointb=(0.97, 0.12), style='modern')
    def on_w(fl):
        i, l, s = acquisisci_da_webcam(st["gm"])
        if i: st.update(f=i, mm=l, sec=s, smm=None); agg(True)
    def on_f(fl):
        try:
            sc = subprocess.check_output(["zenity", "--file-selection", f"--filename={os.getcwd()}/", "--file-filter=Img | *.jpg *.jpeg *.png *.svg"], stderr=subprocess.DEVNULL).decode().strip()
            if sc and os.path.exists(sc): st.update(f=sc, mm=None, sec=None, smm=None); agg(True)
        except Exception: pass
    def on_m(fl):
        if not st["f"]: return
        try:
            nm = float(subprocess.check_output(["zenity", "--entry", "--text=Lunghezza (mm):", f"--entry-text={st['mm']:.1f}" if st['mm'] else "90.0"], stderr=subprocess.DEVNULL).decode().strip().replace(",", "."))
            if nm > 0: st["mm"] = nm; agg(False)
        except Exception: pass
    def salva(fl):
        if not st["f"]: return
        try:
            out = subprocess.check_output(["zenity", "--file-selection", "--save", "--confirm-overwrite", f"--filename={os.path.splitext(os.path.abspath(st['f']))[0]}_3d.stl"], stderr=subprocess.DEVNULL).decode().strip()
            if not out: return
            while out.lower().endswith(".stl.stl"): out = out[:-4]
            if not out.lower().endswith(".stl"): out += ".stl"
        except Exception: return
        if st["st"]: pl.remove_actor(st["st"], render=False)
        st["st"] = pl.add_text("Salvataggio...", position=(830, 515), font_size=10, color="orange"); pl.render()
        silhouette_to_3d_mesh(st["f"], p["t"], p["s"], p["p"], st["mm"], 280, p["c"], st["sec"], st["smm"]).export(out)
        pl.remove_actor(st["st"], render=False); st["st"] = pl.add_text(f"SALVATO: {os.path.basename(out)}", position=(830, 515), font_size=10, color="green"); pl.render()
    pl.add_checkbox_button_widget(on_w, value=False, position=(15, 550), size=40, border_size=3, color_on="#2980b9", color_off="#3498db", background_color="white"); pl.add_text("<- WEBCAM", position=(62, 562), font_size=10, color="#1f618d")
    pl.add_checkbox_button_widget(lambda f: st.update(gm=bool(f)), value=False, position=(175, 550), size=40, border_size=3, color_on="#8e44ad", color_off="#bdc3c7", background_color="white"); pl.add_text("<- SEZ. VERDI", position=(222, 562), font_size=10, color="#6c3483")
    pl.add_checkbox_button_widget(on_f, value=False, position=(360, 550), size=40, border_size=3, color_on="#d35400", color_off="#e67e22", background_color="white"); pl.add_text("<- FILE", position=(407, 562), font_size=10, color="#a04000")
    pl.add_checkbox_button_widget(on_m, value=False, position=(495, 550), size=40, border_size=3, color_on="#f1c40f", color_off="#f39c12", background_color="white"); pl.add_text("<- MM", position=(542, 562), font_size=10, color="#b7950b")
    def on_sm(fl):
        if not st["sec"]: return
        cur = sum(max(st["sec"], key=lambda s: s[1]+s[2])[1:3])
        try:
            ns = float(subprocess.check_output(["zenity", "--entry", "--title=Calibra Sezione Max", "--text=Spessore sezione piu grande (mm):", f"--entry-text={st['smm'] or cur:.1f}"], stderr=subprocess.DEVNULL).decode().strip().replace(",", "."))
            if ns > 0: st["smm"] = ns; p["t"] = 18.0; agg(False)
        except Exception: pass
    pl.add_checkbox_button_widget(on_sm, value=False, position=(625, 550), size=40, border_size=3, color_on="#1abc9c", color_off="#16a085", background_color="white"); pl.add_text("<- SEZ MM", position=(672, 562), font_size=10, color="#117864")
    pl.add_checkbox_button_widget(salva, value=False, position=(1070, 550), size=40, border_size=3, color_on="#2ecc71", color_off="#27ae60", background_color="white"); pl.add_text("SALVA STL ->", position=(935, 562), font_size=10, color="#1e8449")
    if init_f: agg(True)
    pl.show()

if __name__ == "__main__":
    fs = sorted(sum([glob.glob(e) for e in ("*.jpg", "*.jpeg", "*.png", "*.svg")], []))
    avvia_interfaccia(fs[0] if fs else None)
