# Real-time Object Recognition (MobileNet-SSD)

**Level:** Intermediate

OpenCV DNN with the pre-trained MobileNet-SSD (20 VOC classes) on webcam frames, with FPS counter.

## Dataset
`MobileNetSSD_deploy.prototxt` + `.caffemodel` from github.com/chuanqi305/MobileNet-SSD.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
python main.py
```
