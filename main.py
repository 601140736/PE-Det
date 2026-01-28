import os
os.environ["CUDA_VISIBLE_DEVICES"]='0,1'
from ultralytics import YOLO

def main():
    # ultralytics/cfg/models/v8/yolov8s-twoCSP-fusion-enhance.yaml
    model = YOLO(r'C:\Users\13270\Desktop\dual-yolo\sp-base-dual\sp-base-dual\dual_cfg\yolov8_sp_add.yaml')
    model.load(r'C:\Users\13270\Desktop\dual-yolo\sp-base-dual\sp-base-dual\runs\FLIR\train8\weights\best.pt')

    model.info()

    results = model.train(data=r'C:\Users\13270\Desktop\dual-yolo\sp-base-dual\sp-base-dual\data\FLIR.yaml',
                        epochs=1,
                        imgsz=640,
                        # resume=True,
                        workers=8,
                        batch=8,
                        device=0,
                        amp=True,
                        project=r'C:\Users\13270\Desktop\dual-yolo\sp-base-dual\sp-base-dual\runs',
                        name='FLIR/train8_new',
                        )


if __name__ == "__main__":
    main()