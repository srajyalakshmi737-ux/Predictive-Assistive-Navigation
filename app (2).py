
import streamlit as st
import av
import cv2
import time
import csv
import os
import threading

from datetime import datetime
from ultralytics import YOLO
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase
)

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Predictive Assistive Navigation",
    page_icon="🦯",
    layout="wide"
)

LOG_FILE = "website_evaluation_log.csv"
LOG_LOCK = threading.Lock()

LOG_COLUMNS = [
    "Timestamp",
    "Track_ID",
    "Object",
    "Confidence_Percent",
    "Risk",
    "Direction",
    "Movement",
    "TTC_Seconds",
    "FPS"
]

# ---------------- CSV INITIALIZATION ----------------

def initialize_log():
    with LOG_LOCK:
        if not os.path.exists(LOG_FILE):
            with open(LOG_FILE, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(LOG_COLUMNS)

initialize_log()

# ---------------- LOAD YOLO MODEL ----------------

@st.cache_resource
def load_model():
    import torch
    torch.set_num_threads(2)
    return YOLO("yolov8n.pt")

model = load_model()

# ---------------- VIDEO PROCESSOR ----------------

class NavigationProcessor(VideoProcessorBase):

    def __init__(self):

        self.previous_objects = {}
        self.last_logged_time = {}
        self.last_frame_time = time.time()
        self.fps = 0

        self.frame_count = 0
        self.last_output = None

    # ---------------- SAVE CSV RECORD ----------------

    def save_record(
        self,
        track_id,
        name,
        confidence,
        risk,
        direction,
        movement,
        ttc
    ):

        current_time = time.time()

        if current_time - self.last_logged_time.get(track_id, 0) < 1:
            return

        self.last_logged_time[track_id] = current_time

        row = [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            track_id,
            name,
            round(confidence * 100, 2),
            risk,
            direction,
            movement,
            round(ttc, 2) if ttc is not None else "",
            round(self.fps, 2)
        ]

        try:
            with LOG_LOCK:
                with open(LOG_FILE, "a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(row)

        except Exception as error:
            print("CSV error:", error)

    # ---------------- PROCESS VIDEO FRAME ----------------

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        original_height, original_width = image.shape[:2]

        current_time = time.time()

        elapsed = current_time - self.last_frame_time

        if elapsed > 0:
            self.fps = 1 / elapsed

        self.last_frame_time = current_time

        self.frame_count += 1

        # Process only every second frame to reduce CPU load.
        # Return the previous processed image between detections.

        if self.frame_count % 2 != 0 and self.last_output is not None:
            return av.VideoFrame.from_ndarray(
                self.last_output.copy(),
                format="bgr24"
            )

        # Resize image for faster cloud processing.

        target_width = 480

        scale = target_width / original_width

        target_height = int(original_height * scale)

        small_image = cv2.resize(
            image,
            (target_width, target_height)
        )

        height, width = small_image.shape[:2]

        left = int(width * 0.30)
        right = int(width * 0.70)

        cv2.rectangle(
            small_image,
            (left, 0),
            (right, height),
            (255, 255, 0),
            2
        )

        # ---------------- YOLO DETECTION ----------------

        try:

            results = model.track(
                small_image,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.40,
                imgsz=320,
                verbose=False,
                device="cpu"
            )

        except Exception as error:

            print("Detection error:", error)

            cv2.putText(
                small_image,
                "YOLO processing error",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            self.last_output = cv2.resize(
                small_image,
                (original_width, original_height)
            )

            return av.VideoFrame.from_ndarray(
                self.last_output,
                format="bgr24"
            )

        current_objects = {}

        # ---------------- PROCESS DETECTIONS ----------------

        for result in results:

            if result.boxes is None:
                continue

            for box_index, box in enumerate(result.boxes):

                if box.id is not None:
                    track_id = int(box.id[0])
                    has_track_id = True
                else:
                    track_id = -(box_index + 1)
                    has_track_id = False

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].cpu().numpy()
                )

                confidence = float(box.conf[0])

                class_id = int(box.cls[0])

                name = model.names[class_id]

                center_x = (x1 + x2) // 2

                box_height = y2 - y1

                # ---------------- DIRECTION ----------------

                if center_x < width * 0.40:
                    direction = "LEFT"

                elif center_x > width * 0.60:
                    direction = "RIGHT"

                else:
                    direction = "CENTER"

                # ---------------- MOVEMENT AND TTC ----------------

                movement = "MONITORING"

                ttc = None

                previous = (
                    self.previous_objects.get(track_id)
                    if has_track_id
                    else None
                )

                if previous is not None:

                    previous_height, previous_time = previous

                    time_difference = current_time - previous_time

                    if time_difference > 0:

                        height_change = (
                            box_height - previous_height
                        )

                        growth_rate = (
                            height_change / time_difference
                        )

                        if growth_rate > 2:

                            movement = "APPROACHING"

                            ttc = box_height / growth_rate

                        elif growth_rate < -2:

                            movement = "MOVING AWAY"

                        else:

                            movement = "STATIONARY"

                if has_track_id:

                    current_objects[track_id] = (
                        box_height,
                        current_time
                    )

                # ---------------- RISK ASSESSMENT ----------------

                if not (left <= center_x <= right):

                    risk = "LOW"
                    color = (0, 255, 0)

                elif (
                    movement == "APPROACHING"
                    and ttc is not None
                    and ttc <= 3
                ):

                    risk = "HIGH"
                    color = (0, 0, 255)

                elif box_height >= height * 0.65:

                    risk = "HIGH"
                    color = (0, 0, 255)

                elif (
                    box_height >= height * 0.35
                    or movement == "APPROACHING"
                ):

                    risk = "MEDIUM"
                    color = (0, 165, 255)

                else:

                    risk = "LOW"
                    color = (0, 255, 0)

                # ---------------- SAVE DATA ----------------

                self.save_record(
                    track_id,
                    name,
                    confidence,
                    risk,
                    direction,
                    movement,
                    ttc
                )

                # ---------------- DRAW BOX ----------------

                cv2.rectangle(
                    small_image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = (
                    f"{name} {confidence * 100:.0f}% | {risk}"
                )

                cv2.putText(
                    small_image,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                cv2.putText(
                    small_image,
                    f"{direction} | {movement}",
                    (x1, min(y2 + 20, height - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    2
                )

                ttc_text = (
                    f"TTC: {ttc:.1f}s"
                    if ttc is not None
                    else "TTC: Calculating"
                )

                cv2.putText(
                    small_image,
                    ttc_text,
                    (x1, min(y2 + 40, height - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    2
                )

        self.previous_objects = current_objects

        # ---------------- FPS DISPLAY ----------------

        cv2.putText(
            small_image,
            f"FPS: {self.fps:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Resize back to camera frame dimensions.

        output = cv2.resize(
            small_image,
            (original_width, original_height)
        )

        self.last_output = output.copy()

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )


# ---------------- WEBSITE INTERFACE ----------------

st.title("Predictive Assistive Navigation")

st.subheader(
    "AI-Based Assistive System for Visually Impaired Individuals"
)

st.write(
    "Real-time object detection, tracking, movement estimation, "
    "approximate TTC and heuristic risk assessment."
)

st.info(
    "Cloud processing uses a reduced image size to help improve "
    "camera performance. Browser-based voice alerts are not "
    "included in this cloud version."
)

st.warning(
    "This is an experimental research prototype, not a safe "
    "navigation device. Always use a white cane or guide dog."
)

st.divider()

st.header("Live AI Navigation")

webrtc_streamer(
    key="navigation-detection",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=NavigationProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

st.divider()

# ---------------- EXPERIMENTAL DATA ----------------

st.header("Experimental Data Logging")

st.write(
    "Detection records are saved in website_evaluation_log.csv."
)

if os.path.exists(LOG_FILE):

    try:

        with LOG_LOCK:
            import pandas as pd
            data = pd.read_csv(LOG_FILE)

        st.metric(
            "Total Logged Records",
            len(data)
        )

        if not data.empty:

            st.dataframe(
                data.tail(10),
                use_container_width=True
            )

            csv_data = data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Experimental CSV",
                data=csv_data,
                file_name="website_evaluation_log.csv",
                mime="text/csv"
            )

    except Exception as error:

        st.error(
            f"Could not read CSV: {error}"
        )

st.divider()

st.header("Previous Experimental Results")

col1, col2, col3 = st.columns(3)

col1.metric("Average Confidence", "76.38%")
col2.metric("Average FPS", "13.45")
col3.metric("Previous Detection Records", "81")

st.caption(
    "The displayed previous results are from an earlier experiment "
    "and are not live performance measurements."
)

st.warning(
    "TTC and risk classifications are heuristic estimates. "
    "They have not been validated for real-world collision "
    "prediction or navigation."
)
