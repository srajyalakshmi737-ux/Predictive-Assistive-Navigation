import cv2
import time
import csv
import queue
import threading
from datetime import datetime
from collections import Counter
import pyttsx3
from ultralytics import YOLO


# ---------------- SETTINGS ----------------

CONFIDENCE_THRESHOLD = 0.50
LOG_FILE = "evaluation_log.csv"

alert_queue = queue.Queue()

risk_counts = Counter()
total_detections = 0
total_voice_alerts = 0
total_confidence = 0.0
confidence_samples = 0

last_alerts = {}
last_log_time = {}

previous_heights = {}
previous_times = {}
previous_centers = {}


# ---------------- VOICE SYSTEM ----------------

def voice_worker():

    engine = pyttsx3.init("sapi5")
    engine.setProperty("rate", 160)

    while True:

        message = alert_queue.get()

        if message is None:
            break

        engine.say(message)
        engine.runAndWait()


voice_thread = threading.Thread(
    target=voice_worker,
    daemon=True
)

voice_thread.start()


# ---------------- CREATE CSV FILE ----------------

csv_file = open(
    LOG_FILE,
    "w",
    newline="",
    encoding="utf-8"
)

csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "Timestamp",
    "Track_ID",
    "Object",
    "Confidence_Percent",
    "Risk",
    "Direction",
    "Movement",
    "Closeness",
    "TTC_Seconds",
    "FPS"
])


# ---------------- LOAD MODEL ----------------

model = YOLO("yolov8n.pt")


# ---------------- OPEN CAMERA ----------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Camera could not be opened.")

    csv_file.close()
    alert_queue.put(None)
    voice_thread.join()

    exit()


print("Performance Evaluation Started")
print("Press Q to stop the camera.")


# ---------------- FPS VARIABLES ----------------

previous_frame_time = time.time()
fps = 0.0


# ---------------- MAIN LOOP ----------------

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame unavailable.")
            break

        current_time = time.time()

        frame_difference = current_time - previous_frame_time

        if frame_difference > 0:
            fps = 1.0 / frame_difference

        previous_frame_time = current_time

        height, width, _ = frame.shape

        corridor_left = int(width * 0.30)
        corridor_right = int(width * 0.70)

        # Draw walking corridor

        cv2.rectangle(
            frame,
            (corridor_left, 0),
            (corridor_right, height),
            (255, 255, 0),
            2
        )

        # Object detection and tracking

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
            conf=CONFIDENCE_THRESHOLD
        )

        for result in results:

            if result.boxes is None:
                continue

            if result.boxes.id is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()

            track_ids = (
                result.boxes.id.cpu().numpy().astype(int)
            )

            class_ids = (
                result.boxes.cls.cpu().numpy().astype(int)
            )

            confidences = result.boxes.conf.cpu().numpy()

            for box, track_id, class_id, confidence in zip(
                boxes, track_ids, class_ids, confidences
            ):

                x1, y1, x2, y2 = map(int, box)

                object_name = model.names[class_id]

                box_height = y2 - y1

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                confidence_percent = confidence * 100

                # Count detections

                total_detections += 1
                total_confidence += confidence_percent
                confidence_samples += 1

                # ---------------- DIRECTION ----------------

                if center_x < width * 0.40:
                    direction = "LEFT"

                elif center_x > width * 0.60:
                    direction = "RIGHT"

                else:
                    direction = "CENTER"

                inside_corridor = (
                    corridor_left <= center_x <= corridor_right
                )

                # ---------------- MOVEMENT ----------------

                movement = "MONITORING"

                if track_id in previous_centers:

                    old_x, old_y = previous_centers[track_id]

                    old_height = previous_heights[track_id]

                    height_change = box_height - old_height

                    horizontal_change = center_x - old_x

                    if height_change > 3:
                        movement = "APPROACHING"

                    elif height_change < -3:
                        movement = "MOVING AWAY"

                    elif abs(horizontal_change) > 5:
                        movement = "MOVING SIDEWAYS"

                    else:
                        movement = "STATIONARY"

                previous_centers[track_id] = (
                    center_x, center_y
                )

                # ---------------- TTC ----------------

                ttc = None

                if track_id in previous_heights:

                    old_height = previous_heights[track_id]
                    old_time = previous_times[track_id]

                    time_difference = current_time - old_time

                    if (
                        time_difference > 0
                        and box_height > old_height
                    ):

                        growth_rate = (
                            box_height - old_height
                        ) / time_difference

                        if growth_rate > 0:
                            ttc = box_height / growth_rate

                previous_heights[track_id] = box_height
                previous_times[track_id] = current_time

                # ---------------- CLOSENESS ----------------

                if box_height > height * 0.50:
                    closeness = "VERY CLOSE"

                elif box_height > height * 0.25:
                    closeness = "NEAR"

                else:
                    closeness = "FAR"

                # ---------------- RISK ASSESSMENT ----------------

                if not inside_corridor:
                    risk = "LOW"

                elif (
                    movement == "APPROACHING"
                    and closeness in ["VERY CLOSE", "NEAR"]
                ):
                    risk = "HIGH"

                elif (
                    movement == "APPROACHING"
                    or closeness == "VERY CLOSE"
                    or (ttc is not None and ttc <= 2)
                ):
                    risk = "MEDIUM"

                elif (
                    closeness == "NEAR"
                    or (ttc is not None and ttc <= 5)
                ):
                    risk = "MEDIUM"

                else:
                    risk = "LOW"

                risk_counts[risk] += 1

                # ---------------- VOICE ALERTS ----------------

                if confidence >= CONFIDENCE_THRESHOLD:

                    if risk == "HIGH":

                        if current_time - last_alerts.get(
                            (track_id, "HIGH"), 0
                        ) > 5:

                            alert_queue.put(
                                f"Warning! {object_name} "
                                f"{direction}. Please be careful."
                            )

                            last_alerts[(track_id, "HIGH")] = current_time
                            total_voice_alerts += 1

                    elif risk == "MEDIUM":

                        if current_time - last_alerts.get(
                            (track_id, "MEDIUM"), 0
                        ) > 8:

                            alert_queue.put(
                                f"Caution! {object_name} "
                                f"{direction}. Please be careful."
                            )

                            last_alerts[(track_id, "MEDIUM")] = current_time
                            total_voice_alerts += 1

                # ---------------- SAVE EVALUATION DATA ----------------

                if current_time - last_log_time.get(track_id, 0) >= 1:

                    csv_writer.writerow([
                        datetime.now().isoformat(timespec="seconds"),
                        track_id,
                        object_name,
                        round(confidence_percent, 2),
                        risk,
                        direction,
                        movement,
                        closeness,
                        round(ttc, 2) if ttc is not None else "",
                        round(fps, 2)
                    ])

                    csv_file.flush()

                    last_log_time[track_id] = current_time

                # ---------------- DISPLAY ----------------

                if risk == "HIGH":
                    color = (0, 0, 255)

                elif risk == "MEDIUM":
                    color = (0, 165, 255)

                else:
                    color = (0, 255, 0)

                label = (
                    f"{object_name} "
                    f"{confidence_percent:.0f}% | {risk}"
                )

                details = (
                    f"{direction} | {movement} | {closeness}"
                )

                if ttc is not None:
                    details += f" | TTC: {ttc:.1f}s"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 25, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    details,
                    (x1, max(y1 - 5, 40)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    2
                )

        # Display FPS

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Assistive Navigation Performance Evaluation",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    csv_file.close()

    alert_queue.put(None)
    voice_thread.join()


# ---------------- FINAL REPORT ----------------

average_confidence = (
    total_confidence / confidence_samples
    if confidence_samples > 0
    else 0
)

print("\n--------- PERFORMANCE REPORT ---------")

print("Total detections:", total_detections)

print("Average confidence:", round(average_confidence, 2), "%")

print("HIGH risk detections:", risk_counts["HIGH"])

print("MEDIUM risk detections:", risk_counts["MEDIUM"])

print("LOW risk detections:", risk_counts["LOW"])

print("Total voice alerts:", total_voice_alerts)

print("Evaluation data saved to:", LOG_FILE)

print("--------------------------------------")