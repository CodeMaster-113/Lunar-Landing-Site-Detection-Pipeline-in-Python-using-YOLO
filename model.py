from ultralytics import YOLO

def main():
    # Load base YOLOv8 model
    ml_model = YOLO("yolov8n.pt")

    # Train model
    ml_model.train(
        data="craters/data.yaml", 
        epochs=100, 
        imgsz=640, 
        batch=16, 
        device=0,
        workers=2  # Prevents Windows dataloader worker memory errors
    )

if __name__ == '__main__':
    main()