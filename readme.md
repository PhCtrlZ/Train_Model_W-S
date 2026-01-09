# Detector (Watering / Sheering)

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
## Hình ảnh minh họa
<img width="975" height="437" alt="image" src="https://github.com/user-attachments/assets/dc97ae54-42e4-456f-a83d-5cc7e3084f2a" />
<img width="975" height="508" alt="image" src="https://github.com/user-attachments/assets/cb78494e-29c6-4bae-a4f5-2c8835110518" />

---
## Video minh họa
https://drive.google.com/file/d/1PiNdv9x99rfvS7JiIvDOZR1ZQAaB1_8u/view?usp=sharing
https://drive.google.com/file/d/1XILQyCCnm6b02dChKw1_Vjn9rwFCGOfx/view?usp=sharing
