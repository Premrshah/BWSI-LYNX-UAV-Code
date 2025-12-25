#!/usr/bin/env python3
"""
Stolen with love from Kishan
"""

import cv2
from cv2 import aruco
import numpy as np
import threading
import time
from picamera2 import Picamera2

# … your FRONT_CAMERA_MATRIX, FRONT_DISTORTION, ARUCO_POINTS, etc. …

IMAGE_WIDTH  = 800
IMAGE_HEIGHT = 600
DISPLAY      = True

FRONT_CAMERA_MATRIX = np.array(
    [[1251.909096, 0.000000,    380.379727],
     [0.000000,    1235.038409, 290.901704],
     [0.000000,    0.000000,    1.000000  ]],
    dtype=np.float32
)
FRONT_DISTORTION = np.array([0.219093, -0.586732, -0.004906, -0.055902, 0.000000,])
MARKER_SIZE = 0.2667    # meters (converted from 10.5")
ARUCO_POINTS = np.array(
    [[-MARKER_SIZE / 2, MARKER_SIZE / 2, 0],#corners of AR in tag frame
     [MARKER_SIZE / 2, MARKER_SIZE / 2, 0],
     [MARKER_SIZE / 2, -MARKER_SIZE / 2, 0],
     [-MARKER_SIZE / 2, -MARKER_SIZE / 2, 0]],
    dtype=np.float32
)

TAG_HEIGHTS = {
    82 : .7
} # id to hover altitude in meters, the current value is for testing

ARUCO_DICT   = aruco.Dictionary_get(aruco.DICT_5X5_100)
ARUCO_PARAMS = aruco.DetectorParameters_create()


class ArProcessor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock           = threading.Lock()
        self.running        = False
        self.transforms     = []
        self.img_processed  = None

    def initialize_camera(self):
        print("Initializing Picamera2 (RGB888 preview)…")
        try:
            # 1) instantiate with no index
            self.picam2 = Picamera2()

            # 2) explicit preview configuration with RGB888
            config = self.picam2.create_preview_configuration(
                main={"size":   (IMAGE_WIDTH, IMAGE_HEIGHT),
                      "format": "RGB888"}
            )
            self.picam2.configure(config)
            self.picam2.start()
            time.sleep(1)  # give the sensor a moment

            print("✔ Picamera2 initialized, format=", config["main"]["format"])
            return True
        except Exception as e:
            print(f"❌ Camera init failed: {e}")
            return False

    def run(self):
        if not self.initialize_camera():
            return

        self.running = True
        print("Entering capture loop…")
        while self.running:
            print("  → calling capture_array()")
            frame = self.picam2.capture_array()   # should now return an RGB888 array
            frame = cv2.rotate(frame, cv2.ROTATE_180)
            print("  ← frame received:", None if frame is None else frame.shape)

            if frame is None or frame.size == 0:
                print("    * empty frame, retrying…")
                time.sleep(0.1)
                continue

            # convert RGB→BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            corners, ids, _ = cv2.aruco.detectMarkers(
                frame_bgr, ARUCO_DICT, parameters=ARUCO_PARAMS
            )

            new_transforms = []
            if ids is not None:
                aruco.drawDetectedMarkers(frame_bgr, corners, ids)
                for tag_corners, marker_id in zip(corners, ids.flatten()):
                    ok, rvec, tvec = cv2.solvePnP(
                        ARUCO_POINTS, tag_corners,
                        FRONT_CAMERA_MATRIX, FRONT_DISTORTION,
                        flags=cv2.SOLVEPNP_IPPE_SQUARE
                    )
                    if not ok:
                        continue
                    R, _ = cv2.Rodrigues(rvec)
                    p = tvec.reshape((3,1))
                    new_transforms.append((marker_id, R, p))

            with self.lock:
                self.transforms    = new_transforms
                self.img_processed = frame_bgr.copy()

        self.picam2.stop()
        print("AR thread stopped.")

    def get_vision_data(self):
        with self.lock:
            return {
                "transforms":    self.transforms,
                "img_processed": self.img_processed
            }

    def stop(self):
        self.running = False


def main():
    ar = ArProcessor()
    ar.start()
    time.sleep(2)
    if not ar.running:
        raise RuntimeError("AR thread didn’t start properly.")

    try:
        while True:
            data = ar.get_vision_data()
            img  = data["img_processed"]

            if DISPLAY and img is not None:
                cv2.imshow("Aruco Tags", img)
                cv2.waitKey(1)

            for tid, R, p in data["transforms"]:
                x,y,z = p.flatten()
                print(f"Tag {tid}: x={x:.2f}, y={y:.2f}, z={z:.2f}")

    except KeyboardInterrupt:
        print("Interrupted → shutting down…")
    finally:
        ar.stop()
        ar.join()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


