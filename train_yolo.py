from ultralytics import YOLO
from pathlib import Path

def main():
    data_yaml = Path("dataset/data.yaml")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing {data_yaml}. Did you generate the dataset?")

    model = YOLO("yolov8n.pt")

    # Train with early stopping (patience)
    model.train(
        data=str(data_yaml),
        imgsz=960,         
        epochs=100,         # upper bound; early stop will cut it
        patience=20,        # <-- early stopping patience (epochs without improvement)
        batch=8,            
        device=0,           
        workers=4,
        pretrained=True,
        optimizer="SGD",   
        lr0=0.01,         
        cos_lr=True,       
        project="runs/detect",
        name="chatbots_yolov8",
        verbose=True
    )

    best = Path("runs/detect/chatbots_yolov8/weights/best.pt")
    if best.exists():
        YOLO(str(best)).val(data=str(data_yaml), imgsz=960, device=0)
    else:
        print("Best checkpoint not found (training may have failed).")

if __name__ == "__main__":
    main()
