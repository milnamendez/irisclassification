from ultralytics import YOLO
import cv2

def run_yolo_inference(image_path_or_url):
    model = YOLO('yolov8n.pt')
    results = model(image_path_or_url)

    # Get annotated image as numpy array
    annotated_img = results[0].plot()  # returns image with boxes drawn

    # Show image in a window
    cv2.imshow('YOLOv8 Inference', annotated_img)
    cv2.waitKey(0)  # Wait until you press any key
    cv2.destroyAllWindows()

    # Save the annotated image to disk
    save_path = results[0].save()  # saves to default path like runs/detect/predict/image0.jpg
    print(f"Results saved to: {save_path}")

if __name__ == "__main__":
    img = "https://ultralytics.com/images/bus.jpg"
    run_yolo_inference(img)
