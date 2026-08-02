import cv2
import os
from ultralytics import YOLO

MODEL_NAME = 'yolov8s.pt'
COREML_MODEL = 'yolov8s.mlpackage'
VIDEO_SOURCE = 0 # -> webcam open karne ke liye.

# Checks if the yolov8s.mlpackage file already exists on your computer.
if not os.path.exists(COREML_MODEL): 
    print(f"CoreML model not found. Exporting {MODEL_NAME} to Apple Neural Engine format...")
    temp_model = YOLO(MODEL_NAME)

    temp_model.export(format='coreml', nms=True) # Converts the model into coreML format ,nms[non-maximum suppression] -> 
    print("Export complete!")  # automatically filter out overlapping boxes around detected objects

print("Loading optimized CoreML model...")
model = YOLO(COREML_MODEL) # loads new model.

cap = cv2.VideoCapture(VIDEO_SOURCE) # Opens the video source which was 0 [webcam].

track_history = {} # it store the movement history of tracked objects across video frames.
HISTORY_LENGTH = 5  # It defines number of past object to remember

while cap.isOpened(): # loop through the webcam.
    success, frame = cap.read() # select the next single frame.
    if not success:
        print("End of video stream or cannot read file.")
        break

    results = model.track(source=frame, persist=True, conf=0.4, verbose=False) # detects the objects and multi object tracking.

    annotated_frame = results[0].plot() # draws the standard yolo bounding boxes , labels and ID.

    # Ensure detections exist and have tracking IDs
    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().tolist()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        class_ids = results[0].boxes.cls.int().cpu().tolist()

        for box, track_id, cls_id in zip(boxes, track_ids, class_ids):

            if cls_id in [2, 3, 5, 7]: # focouses only on specific vechile from COCO dataset
                x1, y1, x2, y2 = box
                current_height = y2 - y1 # calculate the size of box.

                if track_id not in track_history: # sotores the recent heights of boxes 
                    track_history[track_id] = []
                
                track_history[track_id].append(current_height)

                # Keep history length constrained to our HISTORY_LENGTH
                if len(track_history[track_id]) > HISTORY_LENGTH:
                    track_history[track_id].pop(0)
                
                # Calculate growth over the history window (Time-to-Collision heuristic)
                if len(track_history[track_id]) == HISTORY_LENGTH:
                    past_height = track_history[track_id][0]
                    growth_ratio = current_height / past_height

                    # --- WARNING LOGIC ---
                    # Condition 1: Box is growing fast (> 8% over 5 frames) -> Approaching
                    # Condition 2: Box takes up > 25% of the frame height -> Close proximity
                    is_approaching_fast = growth_ratio > 1.08
                    is_close = current_height > (frame.shape[0] * 0.25)

                    if is_approaching_fast and is_close:
                        # Red alert for imminent collision
                        cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4)
                        cv2.putText(annotated_frame, f"ID {track_id}: COLLISION IMMINENT!", 
                                    (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                                    0.8, (0, 0, 255), 3)
                    elif is_close:
                        # Yellow warning for cars that are close but maintaining distance
                        cv2.putText(annotated_frame, f"ID {track_id}: Following Too Close", 
                                    (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                                    0.6, (0, 255, 255), 2)

    # Display the ADAS dashboard
    cv2.imshow("Bhavesh's ADAS Dashboard", annotated_frame)
    
    # Press 'q' to quit the application
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()