import os
import subprocess
import sys
import tempfile
from pathlib import Path
import time
import warnings

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "air-writing-matplotlib"))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np
import pygame
from flask import Blueprint, render_template
from tensorflow.keras.models import load_model

import HandTrackingModule as htm


BASE_DIR = Path(__file__).resolve().parent
HEADER_DIR = BASE_DIR / "Header"
ALPHA_MODEL_PATH = BASE_DIR / "bModel.h5"
NUM_MODEL_PATH = BASE_DIR / "bestmodel.h5"

VirtualPainter = Blueprint(
    "VirtualPainter",
    __name__,
    static_folder="static",
    template_folder="templates",
)


ALPHA_LABELS = {
    0: "a",
    1: "b",
    2: "c",
    3: "d",
    4: "e",
    5: "f",
    6: "g",
    7: "h",
    8: "i",
    9: "j",
    10: "k",
    11: "l",
    12: "m",
    13: "n",
    14: "o",
    15: "p",
    16: "q",
    17: "r",
    18: "s",
    19: "t",
    20: "u",
    21: "v",
    22: "w",
    23: "x",
    24: "y",
    25: "z",
    26: "",
}

NUM_LABELS = {
    0: "0",
    1: "1",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
}

_painter_process: subprocess.Popen | None = None


def launch_painter_process() -> str:
    global _painter_process

    if _painter_process and _painter_process.poll() is None:
        return "Air Writing is already running. Check the OpenCV camera window."

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "air-writing-matplotlib"))
    env.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    _painter_process = subprocess.Popen(
        [sys.executable, str(BASE_DIR / "VirtualPainter.py")],
        cwd=str(BASE_DIR),
        env=env,
        start_new_session=True,
    )
    return "Air Writing is starting. The camera window should open shortly."


def _load_headers(width: int) -> list[np.ndarray]:
    if not HEADER_DIR.exists():
        raise FileNotFoundError(f"Header image folder not found: {HEADER_DIR}")

    image_paths = sorted(
        HEADER_DIR.glob("*.png"),
        key=lambda path: int(path.stem) if path.stem.isdigit() else path.name,
    )
    headers = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read header image: {image_path}")
        if image.shape[1] != width:
            image = cv2.resize(image, (width, image.shape[0]))
        image[:, :200] = (85, 85, 85)
        headers.append(image)

    if len(headers) < 5:
        raise RuntimeError(f"Expected at least 5 header images in {HEADER_DIR}")
    return headers


def _read_key() -> str:
    key = cv2.waitKey(1) & 0xFF
    if key == 255:
        return ""
    try:
        return chr(key).lower()
    except ValueError:
        return ""


def run_painter() -> None:
    white = (255, 255, 255)
    black = (0, 0, 0)
    red = (0, 0, 255)
    yellow = (0, 255, 255)
    green = (0, 255, 0)
    background = (255, 255, 255)
    foreground = (0, 255, 0)
    border = (0, 255, 0)
    last_draw_color = (0, 0, 1)
    draw_color = red
    boundary_inc = 5

    width, height = 1280, 720
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open the camera. On macOS, allow Terminal or your IDE to "
            "access the camera in System Settings > Privacy & Security > Camera."
        )

    pygame.init()
    pygame.font.SysFont("freesansbold.ttf", 18)
    display_surface = pygame.display.set_mode((width, height), flags=pygame.HIDDEN)
    pygame.display.set_caption("Digit Board")

    headers = _load_headers(width)
    header = headers[0]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Do not pass an `input_shape`/`input_dim` argument")
        alpha_model = load_model(ALPHA_MODEL_PATH, compile=False)
        num_model = load_model(NUM_MODEL_PATH, compile=False)

    img_canvas = np.zeros((height, width, 3), np.uint8)
    number_xcord: list[int] = []
    number_ycord: list[int] = []
    label = ""
    predict = "off"
    rect_min_x = rect_max_x = 0
    rect_min_y = rect_max_y = 0

    detector = htm.handDetector(detectionCon=0.85)
    xp = yp = 0
    brush_thickness = 15
    eraser_thickness = 30
    mode_value = "OFF"
    mode_color = red

    try:
        while True:
            success, img = cap.read()
            if not success:
                raise RuntimeError("Camera frame could not be read.")

            img = cv2.flip(img, 1)
            img = detector.findHands(img)
            lm_list = detector.findPosition(img, draw=False)

            cv2.putText(img, "Press A for Alphabet Recognition Mode", (0, 145), 3, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(img, "Press N for Digit Recognition Mode", (0, 162), 3, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(img, "Press O for Turn Off Recognition Mode", (0, 179), 3, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(img, "Press Q or Esc to Quit", (0, 213), 3, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(img, f"RECOGNITION IS {mode_value}", (0, 196), 3, 0.5, mode_color, 1, cv2.LINE_AA)

            key = _read_key()
            if key == "a" and predict != "alpha":
                predict = "alpha"
                mode_value, mode_color = "ALPHABET", green
            elif key == "n" and predict != "num":
                predict = "num"
                mode_value, mode_color = "NUMBER", yellow
            elif key == "o":
                predict = "off"
                mode_value, mode_color = "OFF", red
                xp = yp = 0
                label = ""
                rect_min_x = rect_max_x = 0
                rect_min_y = rect_max_y = 0
                number_xcord = []
                number_ycord = []
                time.sleep(0.2)
            elif key in ("q", "\x1b"):
                break

            if len(lm_list) > 0:
                x1, y1 = lm_list[8][1:]
                x2, y2 = lm_list[12][1:]
                fingers = detector.fingersUp()

                if fingers[1] and fingers[2]:
                    number_xcord = sorted(number_xcord)
                    number_ycord = sorted(number_ycord)

                    if len(number_xcord) > 0 and len(number_ycord) > 0 and predict != "off":
                        if draw_color != black and last_draw_color != black:
                            rect_min_x = max(number_xcord[0] - boundary_inc, 0)
                            rect_max_x = min(width, number_xcord[-1] + boundary_inc)
                            rect_min_y = max(0, number_ycord[0] - boundary_inc)
                            rect_max_y = min(number_ycord[-1] + boundary_inc, height)
                            number_xcord = []
                            number_ycord = []

                            img_arr = pygame.surfarray.array3d(display_surface)[
                                rect_min_x:rect_max_x,
                                rect_min_y:rect_max_y,
                                0,
                            ].T.astype(np.float32)
                            cv2.rectangle(img_canvas, (rect_min_x, rect_min_y), (rect_max_x, rect_max_y), border, 3)
                            image = cv2.resize(img_arr, (28, 28))
                            image = np.pad(image, (10, 10), "constant", constant_values=0)
                            image = cv2.resize(image, (28, 28)) / 255

                            if predict == "alpha":
                                label = str(ALPHA_LABELS[np.argmax(alpha_model.predict(image.reshape(1, 28, 28, 1), verbose=0))])
                            elif predict == "num":
                                label = str(NUM_LABELS[np.argmax(num_model.predict(image.reshape(1, 28, 28, 1), verbose=0))])

                            pygame.draw.rect(display_surface, black, (0, 0, width, height))
                            cv2.rectangle(img_canvas, (rect_min_x + 50, rect_min_y - 20), (rect_min_x, rect_min_y), background, -1)
                            cv2.putText(img_canvas, label, (rect_min_x, rect_min_y - 5), 3, 0.5, foreground, 1, cv2.LINE_AA)
                        else:
                            number_xcord = []
                            number_ycord = []

                    xp = yp = 0
                    if y1 < 125:
                        last_draw_color = draw_color
                        if 0 < x1 < 200:
                            img_canvas = np.zeros((height, width, 3), np.uint8)
                        elif 210 < x1 < 320:
                            header = headers[0]
                            draw_color = red
                        elif 370 < x1 < 470:
                            header = headers[1]
                            draw_color = yellow
                        elif 520 < x1 < 630:
                            header = headers[2]
                            draw_color = green
                        elif 680 < x1 < 780:
                            header = headers[3]
                            draw_color = (255, 0, 0)
                        elif 890 < x1 < 1100:
                            header = headers[4]
                            draw_color = black
                        elif 1160 < x1 < 1250:
                            break

                    cv2.rectangle(img, (x1, y1 - 25), (x2, y2 + 25), draw_color, cv2.FILLED)

                elif fingers[1] and not fingers[2]:
                    number_xcord.append(x1)
                    number_ycord.append(y1)
                    cv2.circle(img, (x1, y1 - 15), 15, draw_color, cv2.FILLED)

                    if xp == 0 and yp == 0:
                        xp, yp = x1, y1

                    thickness = eraser_thickness if draw_color == black else brush_thickness
                    cv2.line(img, (xp, yp), (x1, y1), draw_color, thickness)
                    cv2.line(img_canvas, (xp, yp), (x1, y1), draw_color, thickness)
                    if draw_color != black:
                        pygame.draw.line(display_surface, white, (xp, yp), (x1, y1), brush_thickness)
                    xp, yp = x1, y1
                else:
                    xp = yp = 0

            img_gray = cv2.cvtColor(img_canvas, cv2.COLOR_BGR2GRAY)
            _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
            img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
            img = cv2.bitwise_and(img, img_inv)
            img = cv2.bitwise_or(img, img_canvas)
            img[0 : header.shape[0], 0:width] = header

            pygame.display.update()
            cv2.imshow("Air Writing", img)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pygame.quit()


@VirtualPainter.route("/feature")
def strt():
    message = launch_painter_process()
    return render_template("feature.html", message=message)


if __name__ == "__main__":
    run_painter()
