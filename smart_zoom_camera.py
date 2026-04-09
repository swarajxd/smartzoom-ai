import cv2
import tkinter as tk
import threading
import numpy as np
from PIL import Image, ImageTk
import time
from collections import deque

# ── Tunable constants ──────────────────────────────────────────────────────────
ZOOM_IN_FACTOR   = 2.5    # zoom when ≤1 person
ZOOM_OUT_FACTOR  = 1.0    # zoom when >1 person
SMOOTH_SPEED     = 0.06   # transition speed — lower = smoother glide
DETECT_INTERVAL  = 0.35   # seconds between detections
DEBOUNCE_FRAMES  = 4      # stable readings needed before zoom switches
DISPLAY_W        = 740
DISPLAY_H        = 480

# ── Detectors ─────────────────────────────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
profile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def detect_people(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    h, w = gray.shape

    ff = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(int(w*0.05), int(h*0.05)),
        flags=cv2.CASCADE_SCALE_IMAGE)
    fronts = list(ff) if len(ff) > 0 else []

    pf = profile_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(int(w*0.05), int(h*0.05)))
    profiles = list(pf) if len(pf) > 0 else []

    small = cv2.resize(frame, (320, 240))
    bodies, _ = hog.detectMultiScale(
        small, winStride=(8,8), padding=(4,4),
        scale=1.05, hitThreshold=0.5)
    body_rects = []
    sx, sy = w/320, h/240
    if len(bodies) > 0:
        for (bx, by, bw, bh) in bodies:
            body_rects.append((int(bx*sx), int(by*sy), int(bw*sx), int(bh*sy)))

    all_rects = fronts + profiles + body_rects
    if not all_rects:
        return 0, []
    unique = _nms(all_rects, 0.35)
    return len(unique), unique


def _nms(rects, thresh):
    boxes = np.array([[x,y,x+w,y+h] for (x,y,w,h) in rects], dtype=float)
    x1,y1,x2,y2 = boxes[:,0],boxes[:,1],boxes[:,2],boxes[:,3]
    areas = (x2-x1+1)*(y2-y1+1)
    order = areas.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1=np.maximum(x1[i],x1[order[1:]]); yy1=np.maximum(y1[i],y1[order[1:]])
        xx2=np.minimum(x2[i],x2[order[1:]]); yy2=np.minimum(y2[i],y2[order[1:]])
        inter=np.maximum(0,xx2-xx1+1)*np.maximum(0,yy2-yy1+1)
        iou=inter/np.minimum(areas[i],areas[order[1:]])
        order=order[np.where(iou<=thresh)[0]+1]
    return [rects[k] for k in keep]


def apply_zoom(frame, zoom):
    if zoom <= 1.01:
        return frame
    h, w = frame.shape[:2]
    nh, nw = int(h/zoom), int(w/zoom)
    y1, x1 = (h-nh)//2, (w-nw)//2
    return cv2.resize(frame[y1:y1+nh, x1:x1+nw], (w,h),
                      interpolation=cv2.INTER_LINEAR)


def lerp(a, b, t):
    return a + (b-a)*t


class SmartZoomApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SmartZoom · Auto Person Detector")
        self.root.configure(bg="#0a0a0f")
        self.root.resizable(False, False)

        self.running       = False
        self.cap           = None
        self.cur_zoom      = ZOOM_IN_FACTOR
        self.tgt_zoom      = ZOOM_IN_FACTOR
        self.stable_count  = 0          # debounced person count shown
        self.raw_history   = deque(maxlen=DEBOUNCE_FRAMES)  # recent raw counts
        self.last_rects    = []
        self.last_det      = 0
        self._stop         = threading.Event()

        self._build_ui()

    # ── UI ─────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        hdr = tk.Frame(self.root, bg="#0a0a0f")
        hdr.pack(fill="x", padx=20, pady=(16,4))
        tk.Label(hdr, text="◉ SMART ZOOM", font=("Courier New",14,"bold"),
                 fg="#00ffa3", bg="#0a0a0f").pack(side="left")
        self.live_dot = tk.Label(hdr, text="⬤ IDLE",
                                 font=("Courier New",10), fg="#333", bg="#0a0a0f")
        self.live_dot.pack(side="right")

        self.canvas = tk.Canvas(self.root, width=DISPLAY_W, height=DISPLAY_H,
                                bg="#0f0f14", highlightthickness=1,
                                highlightbackground="#1e1e2a")
        self.canvas.pack(padx=20, pady=8)
        self._ph = self.canvas.create_text(
            DISPLAY_W//2, DISPLAY_H//2,
            text="[ Press START to activate camera ]",
            fill="#222233", font=("Courier New",13))

        stats = tk.Frame(self.root, bg="#0f0f14", pady=7)
        stats.pack(fill="x", padx=20)
        self.lbl_persons = tk.Label(stats, text="PERSONS: —",
                                    font=("Courier New",11,"bold"), fg="#666", bg="#0f0f14")
        self.lbl_persons.pack(side="left", padx=14)
        self.lbl_zoom = tk.Label(stats, text="ZOOM: —",
                                 font=("Courier New",11,"bold"), fg="#666", bg="#0f0f14")
        self.lbl_zoom.pack(side="right", padx=14)

        pb_frame = tk.Frame(self.root, bg="#0a0a0f")
        pb_frame.pack(fill="x", padx=20, pady=(5,0))
        tk.Label(pb_frame, text="ZOOM LEVEL", font=("Courier New",8),
                 fg="#333", bg="#0a0a0f").pack(anchor="w")
        self.pbar = tk.Canvas(pb_frame, height=5, bg="#191922", highlightthickness=0)
        self.pbar.pack(fill="x", pady=(2,0))
        self.pfill = self.pbar.create_rectangle(0,0,0,5, fill="#00ffa3", outline="")

        bf = tk.Frame(self.root, bg="#0a0a0f")
        bf.pack(pady=14)
        self.btn_start = tk.Button(
            bf, text="▶  START", width=13, font=("Courier New",12,"bold"),
            bg="#00ffa3", fg="#0a0a0f", relief="flat", cursor="hand2",
            activebackground="#00cc80", command=self.start)
        self.btn_start.pack(side="left", padx=10, ipady=7)
        self.btn_stop = tk.Button(
            bf, text="■  STOP", width=13, font=("Courier New",12,"bold"),
            bg="#1a1a24", fg="#444", relief="flat", cursor="hand2",
            state="disabled", activebackground="#2a2a34", command=self.stop)
        self.btn_stop.pack(side="left", padx=10, ipady=7)

        tk.Label(self.root,
                 text="Zoom IN (1 person)  ·  Zoom OUT (2+ people)  ·  Stable debounce — no flicker",
                 font=("Courier New",8), fg="#222233", bg="#0a0a0f").pack(pady=(0,10))

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── Camera ─────────────────────────────────────────────────────────────────
    def start(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.live_dot.config(text="⬤ NO CAMERA", fg="#ff4455")
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.running = True
        self._stop.clear()
        self.raw_history.clear()
        self.stable_count = 0
        self.btn_start.config(state="disabled", bg="#1a1a24", fg="#444")
        self.btn_stop.config(state="normal", bg="#ff4455", fg="#fff",
                             activebackground="#cc2233")
        self.live_dot.config(text="⬤ LIVE", fg="#00ffa3")
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False
        self._stop.set()
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_start.config(state="normal", bg="#00ffa3", fg="#0a0a0f")
        self.btn_stop.config(state="disabled", bg="#1a1a24", fg="#444")
        self.live_dot.config(text="⬤ IDLE", fg="#333")
        self.canvas.delete("frame")
        self.canvas.itemconfig(self._ph, state="normal")
        self.lbl_persons.config(text="PERSONS: —", fg="#666")
        self.lbl_zoom.config(text="ZOOM: —", fg="#666")
        self._set_pbar(0)

    def _loop(self):
        while self.running and not self._stop.is_set():
            ret, frame = self.cap.read()                     # 📷 1. grab frame
            if not ret:
                break

            now = time.time()
            if now - self.last_det >= DETECT_INTERVAL:
                raw_cnt, rects = detect_people(frame)                       # 👀 2. detect people
                self.raw_history.append(raw_cnt)                            #The Debounce — "The Calm-Down Rule"
                self.last_rects = rects
                self.last_det   = now

                # ── Debounce: only switch if all recent readings agree ──
                if len(self.raw_history) == DEBOUNCE_FRAMES:
                    most_common = max(set(self.raw_history),
                                      key=self.raw_history.count)
                    votes = self.raw_history.count(most_common)
                    # Need majority (3 of 4) to change stable count
                    if votes >= DEBOUNCE_FRAMES - 1:
                        self.stable_count = most_common

            self.tgt_zoom = ZOOM_IN_FACTOR if self.stable_count <= 1 else ZOOM_OUT_FACTOR           # 🔍 3. decide zoom target
            self.cur_zoom = lerp(self.cur_zoom, self.tgt_zoom, SMOOTH_SPEED)                           # 🌊 4. smooth glide

            # Skip frame render if zoom barely changed (saves CPU)
            zoomed = apply_zoom(frame, self.cur_zoom)                                                   # ✂️ 5. apply zoom crop
            self._draw_boxes(zoomed, frame.shape, self.last_rects, self.cur_zoom)                       # 🖥️ 6. draw HUD text
            self._draw_hud(zoomed)

            disp = cv2.resize(zoomed, (DISPLAY_W, DISPLAY_H))
            rgb  = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            img  = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.root.after(0, self._update_ui, img, self.stable_count, self.cur_zoom)          # 🖼️ 7. show on screen

        self.running = False

    def _draw_boxes(self, zoomed, orig_shape, rects, zoom):
        if not rects or zoom <= 1.01:
            return
        oh, ow = orig_shape[:2]
        zh, zw = zoomed.shape[:2]
        nh, nw = int(oh/zoom), int(ow/zoom)
        ox, oy = (ow-nw)//2, (oh-nh)//2
        sx, sy = zw/nw, zh/nh
        for (x,y,w,h) in rects:
            nx=int((x-ox)*sx); ny=int((y-oy)*sy)
            nw2=int(w*sx);     nh2=int(h*sy)
            if nx<0 or ny<0: continue
            cv2.rectangle(zoomed,(nx,ny),(nx+nw2,ny+nh2),(0,255,163),2)

    def _draw_hud(self, frame):
        h, w = frame.shape[:2]
        label = f"  PERSONS: {self.stable_count}   |   ZOOM: {self.cur_zoom:.2f}x  "
        cv2.rectangle(frame,(0,0),(w,28),(8,8,18),-1)
        clr = (0,255,163) if self.stable_count <= 1 else (80,100,255)
        cv2.putText(frame,label,(6,19),cv2.FONT_HERSHEY_SIMPLEX,0.52,clr,1,cv2.LINE_AA)

    def _update_ui(self, img, persons, zoom):
        self.canvas.itemconfig(self._ph, state="hidden")
        self.canvas.delete("frame")
        self.canvas.create_image(0,0,anchor="nw",image=img,tags="frame")
        self.canvas._img = img
        clr = "#00ffa3" if persons <= 1 else "#ff4455"
        self.lbl_persons.config(text=f"PERSONS: {persons}", fg=clr)
        self.lbl_zoom.config(
            text=f"ZOOM: {zoom:.2f}×",
            fg="#00ffa3" if zoom > 1.3 else "#ff8855")
        pct=(zoom-ZOOM_OUT_FACTOR)/max(ZOOM_IN_FACTOR-ZOOM_OUT_FACTOR,0.01)
        self._set_pbar(pct)

    def _set_pbar(self, pct):
        w = self.pbar.winfo_width()
        self.pbar.coords(self.pfill,0,0,int(w*pct),5)

    def _on_close(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    SmartZoomApp(root)
    root.mainloop()