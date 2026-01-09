# Farm Action Detector (Watering / Sheering)

Project này dùng **YOLOv8 + YOLOv8-Pose** để:
- Detect **người** trên màn hình (screen capture).
- Detect **can** và **tools** *chỉ trong bounding box của người* (giảm nhầm).
- Vẽ **skeleton tay** và suy ra hành động:
  - **watering**: tay “dính” bbox **can**
  - **sheering**: tay “dính” bbox **tools**
- Ghi nhật ký `diary.txt` theo format:
  `dd/mm/yyyy -- HH:MM:SS -- watering|sheering`
  (chỉ ghi lần đầu, và mỗi action chỉ ghi lại sau **>= 5 phút**)

---

## Yêu cầu
- Python 3.9+ (khuyên dùng 3.10/3.11)
- Windows (overlay + screen capture)

Cài thư viện:
```bash
pip install ultralytics opencv-python mss torch PyQt5
```

> Nếu gặp lỗi torch/CUDA: cài theo hướng dẫn chính thức của PyTorch cho đúng GPU/CUDA.

---

## Cấu hình
Mở file `.py` và sửa đường dẫn weights:
```py
HUMAN_WEIGHTS = r"...\human...\best.pt"
CAN_WEIGHTS   = r"...\can...\best.pt"
TOOLS_WEIGHTS = r"...\tools...\best.pt"
POSE_WEIGHTS  = r"...\yolov8n-pose.pt"
```

---

## Chạy
Nếu file chính của mày là `main.py`:
```bash
python main.py
```

- Nhấn **ESC** để thoát.
- Video record lưu trong thư mục `recordings/` (nếu bật record).
- Log hành động nằm trong `diary.txt` (cùng folder với file chạy).

---

## Notes nhanh
- Nếu bbox can/tools bị “to bất thường”: chỉnh filter:
  - `OBJ_MAX_AREA_FRAC`, `OBJ_MAX_SIDE_FRAC`, `OBJ_MIN_AREA_PX`
- Nếu tay hay trượt khỏi bbox: tăng `WRIST_IN_OBJ_PAD`
