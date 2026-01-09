import sys
import time
import os
import ctypes
from datetime import datetime
import numpy as np
import cv2
import mss
import torch
from ultralytics import YOLO

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPainter, QPen, QFont
from PyQt5.QtWidgets import QApplication, QWidget

# ===================== CONFIG =====================
HUMAN_WEIGHTS = r"D:\NCKH\Farm\data\data\human.v1i.yolov8\runs_local\human_yolov8s_break\weights\best.pt"
CAN_WEIGHTS   = r"D:\NCKH\Farm\data\can_yolov8s\weights\best.pt"
TOOLS_WEIGHTS = r"D:\NCKH\Farm\data\tools.v1i.yolov8\runs\detect\tools_yolov8s\weights\best.pt"
POSE_WEIGHTS  = r"D:\NCKH\Farm\weights\yolov8n-pose.pt"

HUMAN_TARGET_NAMES = {"head", "object", "person"}
CAN_TARGET_NAMES = {"can"}
TOOLS_TARGET_NAMES = None

SCREEN_W, SCREEN_H = 1920, 1080

CONF_THRES = 0.35
IOU_THRES  = 0.45

CAN_CONF   = 0.30
CAN_IOU    = 0.45
TOOLS_CONF = 0.30
TOOLS_IOU  = 0.45

INFER_WIDTH = None

POSE_CONF = 0.25
POSE_IOU  = 0.45
POSE_KPT_CONF = 0.25
POSE_EVERY_N_FRAMES = 1

WRIST_IN_OBJ_PAD = 30

OBJ_MAX_AREA_FRAC = 0.35
OBJ_MAX_SIDE_FRAC = 0.80
OBJ_MIN_AREA_PX   = 14 * 14

# ===== DIARY LOG =====
# diary nằm cùng thư mục chạy:
DIARY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diary.txt")
# nếu muốn cố định chỗ khác thì dùng:
# DIARY_PATH = r"D:\NCKH\Farm\diary.txt"

LOG_COOLDOWN_SEC = 5 * 60  # 5 phút
# ================================================

# ===== VIDEO RECORD =====
SAVE_VIDEO_DIR = r"D:\NCKH\Farm\recordings"
os.makedirs(SAVE_VIDEO_DIR, exist_ok=True)

RECORD_ONLY_WHEN_DETECTED = True
RECORD_FPS = 20
NO_DETECT_STOP_SEC = 2.0
MAX_SEGMENT_SEC = 10 * 60

VIDEO_FOURCC = "XVID"
VIDEO_EXT = ".avi"
# ================================================

L_ELB, R_ELB = 7, 8
L_WRI, R_WRI = 9, 10

SKELETON_EDGES = [
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 6),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (0, 5), (0, 6),
]


def try_exclude_from_capture(qt_hwnd: int):
    try:
        user32 = ctypes.windll.user32
        WDA_EXCLUDEFROMCAPTURE = 0x11
        user32.SetWindowDisplayAffinity(ctypes.c_void_p(qt_hwnd), WDA_EXCLUDEFROMCAPTURE)
    except Exception:
        pass


def clamp_box(x1, y1, x2, y2, W, H):
    x1 = max(0, min(W - 1, int(x1)))
    y1 = max(0, min(H - 1, int(y1)))
    x2 = max(0, min(W - 1, int(x2)))
    y2 = max(0, min(H - 1, int(y2)))
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return x1, y1, x2, y2


def point_in_box(px, py, box, pad=0):
    x1, y1, x2, y2 = box
    return (x1 - pad) <= px <= (x2 + pad) and (y1 - pad) <= py <= (y2 + pad)


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def run_det(model, frame_inf, sx, sy, conf, iou, target_names=None):
    res = model.predict(source=frame_inf, conf=conf, iou=iou, verbose=False)
    dets = []
    if not res:
        return dets
    r = res[0]
    if r.boxes is None or len(r.boxes) == 0:
        return dets

    name_by_id = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}

    for b in r.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        c = float(b.conf[0])
        cls_id = int(b.cls[0])
        cls_name = name_by_id.get(cls_id, str(cls_id))

        if target_names is not None and cls_name not in target_names:
            continue

        X1 = int(x1 * sx); Y1 = int(y1 * sy)
        X2 = int(x2 * sx); Y2 = int(y2 * sy)
        dets.append({"bbox": (X1, Y1, X2, Y2), "conf": c, "cls": cls_name})
    return dets


def seg_hits_box(p1, p2, box, pad=0):
    x1, y1, x2, y2 = box
    x1 -= pad; y1 -= pad; x2 += pad; y2 += pad
    rect = (int(x1), int(y1), int(max(1, x2 - x1)), int(max(1, y2 - y1)))
    ok, _, _ = cv2.clipLine(rect, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])))
    return bool(ok)


def _run_obj_inside_person(obj_model, frame_full, person_box, conf, iou, target_names=None, force_label=None):
    px1, py1, px2, py2 = clamp_box(*person_box, SCREEN_W, SCREEN_H)
    pw = px2 - px1
    ph = py2 - py1
    if pw < 40 or ph < 40:
        return []

    crop = frame_full[py1:py2, px1:px2]
    if crop.size == 0:
        return []

    res = obj_model.predict(source=crop, conf=conf, iou=iou, verbose=False)
    if not res:
        return []
    r = res[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []

    name_by_id = obj_model.names if isinstance(obj_model.names, dict) else {i: n for i, n in enumerate(obj_model.names)}
    person_area = float(pw * ph)

    out = []
    for b in r.boxes:
        cx1, cy1, cx2, cy2 = b.xyxy[0].tolist()
        c = float(b.conf[0])
        cls_id = int(b.cls[0])
        raw_name = name_by_id.get(cls_id, str(cls_id))

        if target_names is not None and raw_name not in target_names:
            continue

        X1 = int(cx1 + px1); Y1 = int(cy1 + py1)
        X2 = int(cx2 + px1); Y2 = int(cy2 + py1)

        bw = max(1, X2 - X1)
        bh = max(1, Y2 - Y1)
        area = bw * bh

        if area < OBJ_MIN_AREA_PX:
            continue
        if (area / (person_area + 1e-6)) > OBJ_MAX_AREA_FRAC:
            continue
        if (bw / (pw + 1e-6)) > OBJ_MAX_SIDE_FRAC:
            continue
        if (bh / (ph + 1e-6)) > OBJ_MAX_SIDE_FRAC:
            continue

        out.append({
            "bbox": (X1, Y1, X2, Y2),
            "conf": c,
            "cls": force_label if force_label else raw_name,
            "raw_cls": raw_name
        })
    return out


def decide_action(kpts_xy, kpts_conf, can_boxes, tool_boxes):
    if kpts_xy is None or kpts_conf is None:
        return "no"

    arms = []
    if kpts_conf[L_ELB] >= POSE_KPT_CONF and kpts_conf[L_WRI] >= POSE_KPT_CONF:
        arms.append(((float(kpts_xy[L_ELB][0]), float(kpts_xy[L_ELB][1])),
                     (float(kpts_xy[L_WRI][0]), float(kpts_xy[L_WRI][1]))))
    if kpts_conf[R_ELB] >= POSE_KPT_CONF and kpts_conf[R_WRI] >= POSE_KPT_CONF:
        arms.append(((float(kpts_xy[R_ELB][0]), float(kpts_xy[R_ELB][1])),
                     (float(kpts_xy[R_WRI][0]), float(kpts_xy[R_WRI][1]))))

    if not arms:
        return "no"

    def arm_hits_boxes(boxes):
        for elbow, wrist in arms:
            for bb in boxes:
                if point_in_box(wrist[0], wrist[1], bb, pad=WRIST_IN_OBJ_PAD):
                    return True
                if seg_hits_box(elbow, wrist, bb, pad=WRIST_IN_OBJ_PAD):
                    return True
        return False

    if tool_boxes and arm_hits_boxes(tool_boxes):
        return "sheering"
    if can_boxes and arm_hits_boxes(can_boxes):
        return "watering"
    return "no"


def draw_dets_cv2(frame_bgr, dets):
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        cls_name = d["cls"]
        conf = d["conf"]

        if cls_name == "can":
            color = (0, 255, 255)
        elif cls_name == "tools":
            color = (255, 0, 255)
        elif cls_name == "person":
            color = (0, 255, 0)
        else:
            color = (0, 255, 0)

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

        label = f"{cls_name} {conf:.2f}"
        if cls_name == "person":
            label += f" | {d.get('action','no')}"
        cv2.putText(frame_bgr, label, (x1, max(15, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        if cls_name == "person":
            kpts = d.get("kpts_xy", None)
            kconf = d.get("kpts_conf", None)
            if kpts is not None and kconf is not None:
                for a, b in SKELETON_EDGES:
                    if kconf[a] >= POSE_KPT_CONF and kconf[b] >= POSE_KPT_CONF:
                        ax, ay = int(kpts[a][0]), int(kpts[a][1])
                        bx, by = int(kpts[b][0]), int(kpts[b][1])
                        cv2.line(frame_bgr, (ax, ay), (bx, by), (0, 255, 255), 2)
                for i in range(len(kpts)):
                    if kconf[i] >= POSE_KPT_CONF:
                        px, py = int(kpts[i][0]), int(kpts[i][1])
                        cv2.circle(frame_bgr, (px, py), 2, (0, 255, 255), -1)


class DetectorThread(QThread):
    dets_ready = pyqtSignal(list, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.running = True

        self.writer = None
        self.recording = False
        self.last_detect_time = 0.0
        self.segment_start = 0.0
        self.last_write_time = 0.0
        self.current_path = None

        self.pose_cache = []

        # ===== DIARY STATE =====
        self.last_log_time = {"watering": 0.0, "sheering": 0.0}  # epoch seconds
        self.diary_path = DIARY_PATH

    def maybe_log_action(self, action: str, now_ts: float):
        """Chỉ log khi action là watering/sheering và cách lần log trước >= 5 phút."""
        if action not in ("watering", "sheering"):
            return

        last = self.last_log_time.get(action, 0.0)
        if (now_ts - last) < LOG_COOLDOWN_SEC:
            return

        # update time trước để tránh spam nếu ghi file fail/lag
        self.last_log_time[action] = now_ts

        ts = datetime.now().strftime("%d/%m/%Y -- %H:%M:%S")
        line = f"{ts} -- {action}\n"
        try:
            with open(self.diary_path, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception as e:
            # nếu lỗi thì rollback timer để lần sau còn ghi lại
            self.last_log_time[action] = last
            print("❌ Diary write error:", e)

    def stop(self):
        self.running = False

    def _open_writer(self):
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.current_path = os.path.join(SAVE_VIDEO_DIR, f"screen_{ts}{VIDEO_EXT}")

        fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
        self.writer = cv2.VideoWriter(self.current_path, fourcc, float(RECORD_FPS), (SCREEN_W, SCREEN_H), True)

        if not self.writer.isOpened():
            self.current_path = os.path.join(SAVE_VIDEO_DIR, f"screen_{ts}.avi")
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            self.writer = cv2.VideoWriter(self.current_path, fourcc, float(RECORD_FPS), (SCREEN_W, SCREEN_H), True)

        if not self.writer.isOpened():
            raise RuntimeError("❌ Cannot open VideoWriter. Try MJPG or install codecs.")

        self.recording = True
        self.segment_start = time.time()
        self.last_write_time = 0.0
        print(f"🎥 RECORD START: {self.current_path}")

    def _close_writer(self):
        if self.writer is not None:
            try:
                self.writer.release()
            except Exception:
                pass
        self.writer = None
        if self.recording:
            print(f"🛑 RECORD STOP:  {self.current_path}")
        self.recording = False
        self.current_path = None

    def _attach_cached_pose(self, dets, now):
        fresh = [c for c in self.pose_cache if (now - c["t"]) <= 0.6]
        self.pose_cache = fresh
        if not fresh:
            return dets

        for d in dets:
            if d["cls"] != "person":
                continue

            cx, cy = box_center(d["bbox"])
            best, best_d2 = None, 1e18
            for c in fresh:
                ccx, ccy = box_center(c["bbox"])
                d2 = (cx - ccx) ** 2 + (cy - ccy) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best = c

            x1, y1, x2, y2 = d["bbox"]
            w = max(1, x2 - x1)
            if best is not None and best_d2 < (0.35 * w) ** 2:
                d["kpts_xy"] = best["kpts_xy"]
                d["kpts_conf"] = best["kpts_conf"]
                d["action"] = best["action"]
        return dets

    def run(self):
        human_model = YOLO(HUMAN_WEIGHTS)
        can_model   = YOLO(CAN_WEIGHTS)
        tools_model = YOLO(TOOLS_WEIGHTS)
        pose_model  = YOLO(POSE_WEIGHTS)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            try:
                human_model.to("cuda")
                can_model.to("cuda")
                tools_model.to("cuda")
                pose_model.to("cuda")
            except Exception:
                pass

        print("Device:", device)
        print("Diary:", self.diary_path)
        print("Running... (ESC to quit)\n")

        frame_idx = 0

        with mss.mss() as sct:
            monitor = sct.monitors[1]
            grab_region = {"top": monitor["top"], "left": monitor["left"], "width": SCREEN_W, "height": SCREEN_H}

            prev_t = time.time()
            fps_ema = 0.0

            while self.running:
                frame_idx += 1

                img = np.array(sct.grab(grab_region))
                frame_full = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

                if INFER_WIDTH is not None and frame_full.shape[1] != INFER_WIDTH:
                    h, w = frame_full.shape[:2]
                    new_h = int(h * (INFER_WIDTH / w))
                    frame_inf = cv2.resize(frame_full, (INFER_WIDTH, new_h), interpolation=cv2.INTER_LINEAR)
                else:
                    frame_inf = frame_full

                sh, sw = frame_inf.shape[:2]
                sx = SCREEN_W / float(sw)
                sy = SCREEN_H / float(sh)

                now = time.time()

                dets = []
                has_detect = False

                # ===== Human det =====
                human_dets = run_det(human_model, frame_inf, sx, sy, CONF_THRES, IOU_THRES, HUMAN_TARGET_NAMES)
                person_boxes = []
                for d in human_dets:
                    dets.append(d)
                    if d["cls"] == "person":
                        person_boxes.append(d["bbox"])
                        has_detect = True

                # ===== can/tools det INSIDE each person box =====
                can_by_person = {}
                tools_by_person = {}

                for pb in person_boxes:
                    can_dets = _run_obj_inside_person(
                        can_model, frame_full, pb,
                        conf=CAN_CONF, iou=CAN_IOU,
                        target_names=CAN_TARGET_NAMES,
                        force_label="can"
                    )
                    can_by_person[pb] = [x["bbox"] for x in can_dets]
                    for x in can_dets:
                        dets.append({"bbox": x["bbox"], "conf": x["conf"], "cls": "can"})
                        has_detect = True

                    tools_dets = _run_obj_inside_person(
                        tools_model, frame_full, pb,
                        conf=TOOLS_CONF, iou=TOOLS_IOU,
                        target_names=TOOLS_TARGET_NAMES,
                        force_label="tools"
                    )
                    tools_by_person[pb] = [x["bbox"] for x in tools_dets]
                    for x in tools_dets:
                        dets.append({"bbox": x["bbox"], "conf": x["conf"], "cls": "tools"})
                        has_detect = True

                # ===== Pose + Action per person =====
                do_pose = (frame_idx % max(1, POSE_EVERY_N_FRAMES) == 0) and (len(person_boxes) > 0)
                if do_pose:
                    new_cache = []

                    for pb in person_boxes:
                        x1, y1, x2, y2 = clamp_box(*pb, SCREEN_W, SCREEN_H)
                        if (x2 - x1) < 30 or (y2 - y1) < 30:
                            continue

                        crop = frame_full[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue

                        pres = pose_model.predict(source=crop, conf=POSE_CONF, iou=POSE_IOU, verbose=False)

                        kpts_xy = None
                        kpts_conf = None

                        if pres and len(pres) > 0:
                            pr = pres[0]
                            if pr.keypoints is not None and len(pr.keypoints) > 0:
                                best_i = 0
                                if pr.boxes is not None and len(pr.boxes) > 0:
                                    confs = pr.boxes.conf.detach().cpu().numpy()
                                    best_i = int(np.argmax(confs))

                                xy = pr.keypoints.xy[best_i].detach().cpu().numpy()
                                cf = pr.keypoints.conf[best_i].detach().cpu().numpy()

                                xy[:, 0] += x1
                                xy[:, 1] += y1
                                kpts_xy, kpts_conf = xy, cf

                        action = decide_action(
                            kpts_xy=kpts_xy,
                            kpts_conf=kpts_conf,
                            can_boxes=can_by_person.get(pb, []),
                            tool_boxes=tools_by_person.get(pb, [])
                        )

                        # ✅ DIARY LOG (chỉ log khi action != no, và cooldown 5 phút)
                        self.maybe_log_action(action, now)

                        for d in dets:
                            if d["cls"] == "person" and d["bbox"] == pb:
                                d["kpts_xy"] = kpts_xy
                                d["kpts_conf"] = kpts_conf
                                d["action"] = action
                                break

                        if kpts_xy is not None and kpts_conf is not None:
                            new_cache.append({"bbox": pb, "kpts_xy": kpts_xy, "kpts_conf": kpts_conf, "action": action, "t": now})

                    self.pose_cache = new_cache
                else:
                    dets = self._attach_cached_pose(dets, now)

                # FPS
                dt = now - prev_t
                prev_t = now
                inst_fps = 1.0 / max(dt, 1e-6)
                fps_ema = 0.9 * fps_ema + 0.1 * inst_fps

                self.dets_ready.emit(dets, fps_ema)

                # ===== record control =====
                if RECORD_ONLY_WHEN_DETECTED:
                    if has_detect:
                        self.last_detect_time = now
                        if not self.recording:
                            self._open_writer()
                    else:
                        if self.recording and (now - self.last_detect_time) >= NO_DETECT_STOP_SEC:
                            self._close_writer()
                else:
                    if not self.recording:
                        self._open_writer()

                if self.recording and (now - self.segment_start) >= MAX_SEGMENT_SEC:
                    self._close_writer()
                    self._open_writer()

                if self.recording and self.writer is not None:
                    interval = 1.0 / float(RECORD_FPS)
                    if (now - self.last_write_time) >= interval:
                        rec_frame = frame_full.copy()
                        if dets:
                            draw_dets_cv2(rec_frame, dets)

                        cv2.putText(rec_frame, f"FPS: {fps_ema:.1f}",
                                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8, (255, 255, 255), 2, cv2.LINE_AA)

                        self.writer.write(rec_frame)
                        self.last_write_time = now

            self._close_writer()


class Overlay(QWidget):
    def __init__(self):
        super().__init__()
        self.dets = []
        self.fps = 0.0

        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setGeometry(0, 0, SCREEN_W, SCREEN_H)

        self.person_pen = QPen(Qt.green); self.person_pen.setWidth(3)
        self.can_pen = QPen(Qt.yellow); self.can_pen.setWidth(3)
        self.tools_pen = QPen(Qt.magenta); self.tools_pen.setWidth(3)
        self.skel_pen = QPen(Qt.yellow); self.skel_pen.setWidth(2)
        self.font = QFont("Arial", 14)

    def update_dets(self, dets, fps):
        self.dets = dets
        self.fps = fps
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        painter.setFont(self.font)
        painter.setPen(Qt.white)
        painter.drawText(10, 25, f"FPS: {self.fps:.1f}")

        for d in self.dets:
            x1, y1, x2, y2 = d["bbox"]
            cls_name = d["cls"]
            conf = d["conf"]

            if cls_name == "can":
                painter.setPen(self.can_pen)
            elif cls_name == "tools":
                painter.setPen(self.tools_pen)
            else:
                painter.setPen(self.person_pen)

            painter.drawRect(x1, y1, x2 - x1, y2 - y1)

            if cls_name == "person":
                act = d.get("action", "no")
                painter.setPen(Qt.green if act != "no" else Qt.red)
                painter.drawText(x1, max(20, y1 - 6), f"person {conf:.2f} | {act}")

                kpts = d.get("kpts_xy", None)
                kconf = d.get("kpts_conf", None)
                if kpts is not None and kconf is not None:
                    painter.setPen(self.skel_pen)
                    for a, b in SKELETON_EDGES:
                        if kconf[a] >= POSE_KPT_CONF and kconf[b] >= POSE_KPT_CONF:
                            ax, ay = int(kpts[a][0]), int(kpts[a][1])
                            bx, by = int(kpts[b][0]), int(kpts[b][1])
                            painter.drawLine(ax, ay, bx, by)

            else:
                painter.setPen(Qt.yellow if cls_name == "can" else Qt.magenta)
                painter.drawText(x1, max(20, y1 - 6), f"{cls_name} {conf:.2f}")

        painter.end()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            QApplication.quit()


def main():
    app = QApplication(sys.argv)

    overlay = Overlay()
    overlay.show()

    try:
        hwnd = int(overlay.winId())
        try_exclude_from_capture(hwnd)
    except Exception:
        pass

    worker = DetectorThread()
    worker.dets_ready.connect(overlay.update_dets)
    worker.start()

    def _cleanup():
        worker.stop()
        worker.wait(2000)

    app.aboutToQuit.connect(_cleanup)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
