
import streamlit as st
import av
import cv2
import time
import queue
import threading
import csv
import os

from datetime import datetime
from ultralytics import YOLO
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase
)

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


def initialize_log():
    with LOG_LOCK:
        if not os.path.exists(LOG_FILE):
            with open(LOG_FILE, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(LOG_COLUMNS)


initialize_log()


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()


class NavigationProcessor(VideoProcessorBase):

    def __init__(self):
        self.voice_queue = queue.Queue()
        self.last_alert_time = 0
        self.previous_objects = {}
        self.last_logged_time = {}
        self.last_frame_time = time.time()
        self.fps = 0

        # Windows voice only. Cloud Linux does not have
        # access to the visitor's speaker through pyttsx3.
        if os.name == "nt":
            self.voice_thread = threading.Thread(
                target=self.voice_worker,
                daemon=True
            )
            self.voice_thread.start()

    def voice_worker(self):
        try:
            import pyttsx3

            engine = pyttsx3.init("sapi5")
            engine.setProperty("rate", 160)

            while True:
                message = self.voice_queue.get()

                if message is None:
                    break

                engine.say(message)
                engine.runAndWait()

        except Exception as error:
            print("Voice error:", error)

    def speak(self, message):
        if os.name == "nt" and self.voice_queue.empty():
            self.voice_queue.put(message)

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

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        ttc_value = round(ttc, 2) if ttc is not None else ""

        row = [
            timestamp,
            track_id,
            name,
            round(confidence * 100, 2),
            risk,
            direction,
            movement,
            ttc_value,
            round(self.fps, 2)
        ]

        try:
            with LOG_LOCK:
                with open(LOG_FILE, "a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(row)

        except Exception as error:
            print("CSV logging error:", error)

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        height, width, _ = image.shape

        current_time = time.time()
        elapsed = current_time - self.last_frame_time

        if elapsed > 0:
            self.fps = 1 / elapsed

        self.last_frame_time = current_time

        left = int(width * 0.30)
        right = int(width * 0.70)

        cv2.rectangle(
            image,
            (left, 0),
            (right, height),
            (255, 255, 0),
            2
        )

        try:
            results = model.track(
                image,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.35,
                verbose=False,
                device="cpu"
            )

        except Exception as error:
            print("YOLO detection error:", error)

            cv2.putText(
                image,
                "Detection error - check server logs",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            return av.VideoFrame.from_ndarray(
                image,
                format="bgr24"
            )

        current_objects = {}
        alerts = []

        for result in results:

            if result.boxes is None:
                continue

            for box_index, box in enumerate(result.boxes):

                # Do not skip detections without tracking IDs.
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

                # Direction
                if center_x < width * 0.40:
                    direction = "LEFT"
                elif center_x > width * 0.60:
                    direction = "RIGHT"
                else:
                    direction = "CENTER"

                # Movement and approximate TTC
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

                        height_change = box_height - previous_height

                        growth_rate = height_change / time_difference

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

                # Heuristic risk classification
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

                # Save experimental data
                self.save_record(
                    track_id,
                    name,
                    confidence,
                    risk,
                    direction,
                    movement,
                    ttc
                )

                # Display bounding box
                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Object name and confidence
                label = (
                    f"ID:{track_id} {name} "
                    f"{confidence * 100:.0f}% | {risk}"
                )

                cv2.putText(
                    image,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                # Direction and movement
                cv2.putText(
                    image,
                    f"{direction} | {movement}",
                    (x1, min(y2 + 20, height - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                # Approximate TTC
                ttc_text = (
                    f"TTC: {ttc:.1f}s"
                    if ttc is not None
                    else "TTC: Calculating"
                )

                cv2.putText(
                    image,
                    ttc_text,
                    (x1, min(y2 + 40, height - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                if risk in ["HIGH", "MEDIUM"]:
                    alerts.append(
                        (
                            risk,
                            name,
                            direction,
                            movement
                        )
                    )

        self.previous_objects = current_objects

        # Voice alerts on Windows
        if alerts and os.name == "nt":

            alerts.sort(
                key=lambda item: (
                    0 if item[0] == "HIGH" else 1
                )
            )

            risk, name, direction, movement = alerts[0]

            if current_time - self.last_alert_time >= 5:

                if risk == "HIGH":
                    message = (
                        f"Warning! {name} detected "
                        f"very close on your {direction.lower()}."
                    )

                elif movement == "APPROACHING":
                    message = (
                        f"Caution! {name} approaching "
                        f"from your {direction.lower()}."
                    )

                else:
                    message = (
                        f"Caution! {name} detected "
                        f"on your {direction.lower()}."
                    )

                self.speak(message)
                self.last_alert_time = current_time

        cv2.putText(
            image,
            f"FPS: {self.fps:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# Website interface
st.title("Predictive Assistive Navigation")

st.subheader(
    "AI-Based Assistive System for Visually Impaired Individuals"
)

st.write(
    "Real-time object detection, tracking, movement estimation, "
    "approximate TTC, risk assessment and voice alerts."
)

st.info(
    "Cloud version: camera and visual detection are supported. "
    "Server-side pyttsx3 voice alerts are available only when "
    "running on Windows locally."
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

st.header("Experimental Data Logging")

st.write(
    "Detection records are automatically saved "
    "in website_evaluation_log.csv."
)

if os.path.exists(LOG_FILE):

    try:
        with LOG_LOCK:
            import pandas as pd
            data = pd.read_csv(LOG_FILE)

        st.metric("Total Logged Records", len(data))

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
        st.error(f"Could not read CSV: {error}")

st.divider()

st.header("Previous Experimental Results")

col1, col2, col3 = st.columns(3)

col1.metric("Average Confidence", "76.38%")
col2.metric("Average FPS", "13.45")
col3.metric("Previous Detection Records", "81")

st.warning(
    "Research prototype only. TTC and risk estimates are "
    "heuristic and have not been validated for real-world "
    "navigation. Do not use as a replacement for a white cane "
    "or guide dog."
)
