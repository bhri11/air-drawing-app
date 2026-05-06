from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np
from mediapipe.tasks.python.core import base_options
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision.core import image as mp_image
from mediapipe.tasks.python.vision.core import vision_task_running_mode


Point = tuple[int, int]
Color = tuple[int, int, int]
Rect = tuple[int, int, int, int]

WINDOW_NAME = "Air Drawing App"
CAMERA_INDEX = 0
OUTPUT_DIR = Path("drawings")
MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

INDEX_TIP_RADIUS = 8
INDEX_TIP_COLOR = (0, 255, 0)
DEFAULT_DRAW_COLOR = (255, 0, 0)
DRAW_THICKNESS = 8
CANVAS_ALPHA = 0.7
FINGER_UP_MARGIN = 0.02

TOOLBAR_MARGIN = 10
TOOLBAR_GAP = 8
TOOLBAR_HEIGHT = 64
TOOLBAR_BUTTON_HEIGHT = 42
TOOLBAR_BUTTON_WIDTH = 86
COLOR_BUTTONS = [
    ("Blue", (255, 0, 0)),
    ("Green", (0, 255, 0)),
    ("Red", (0, 0, 255)),
    ("Yellow", (0, 255, 255)),
    ("White", (255, 255, 255)),
]


@dataclass(frozen=True)
class ToolbarButton:
    label: str
    action: str
    color: Color
    rect: Rect


@dataclass
class DrawingState:
    canvas: np.ndarray
    selected_color: Color = DEFAULT_DRAW_COLOR
    previous_point: Point | None = None
    active_toolbar_label: str | None = None


def create_canvas(width: int, height: int) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def save_canvas(canvas: np.ndarray) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"drawing_{timestamp}.png"
    cv2.imwrite(str(output_path), canvas)
    return output_path


def open_camera(camera_index: int = CAMERA_INDEX) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "Could not open webcam. Check camera permissions or close other "
            "apps that might be using the camera."
        )

    return camera


def read_frame(camera: cv2.VideoCapture) -> np.ndarray | None:
    ok, frame = camera.read()
    return frame if ok else None


def create_hand_landmarker() -> hand_landmarker.HandLandmarker:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"MediaPipe model not found: {MODEL_PATH}")

    # num_hands=1 keeps the app simple and focused on one drawing hand.
    options = hand_landmarker.HandLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision_task_running_mode.VisionTaskRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    return hand_landmarker.HandLandmarker.create_from_options(options)


def get_index_finger_tip(hand_landmarks, width: int, height: int) -> Point:
    # MediaPipe landmarks are normalized, so convert them to pixel coordinates.
    index_tip = hand_landmarks[hand_landmarker.HandLandmark.INDEX_FINGER_TIP]
    return int(index_tip.x * width), int(index_tip.y * height)


def is_finger_up(hand_landmarks, tip_id: int, pip_id: int) -> bool:
    # In image coordinates, y gets smaller as a point moves up the frame.
    tip = hand_landmarks[tip_id]
    pip = hand_landmarks[pip_id]
    return tip.y < pip.y - FINGER_UP_MARGIN


def is_drawing_mode(hand_landmarks) -> bool:
    index_up = is_finger_up(
        hand_landmarks,
        hand_landmarker.HandLandmark.INDEX_FINGER_TIP,
        hand_landmarker.HandLandmark.INDEX_FINGER_PIP,
    )
    middle_up = is_finger_up(
        hand_landmarks,
        hand_landmarker.HandLandmark.MIDDLE_FINGER_TIP,
        hand_landmarker.HandLandmark.MIDDLE_FINGER_PIP,
    )
    ring_up = is_finger_up(
        hand_landmarks,
        hand_landmarker.HandLandmark.RING_FINGER_TIP,
        hand_landmarker.HandLandmark.RING_FINGER_PIP,
    )
    pinky_up = is_finger_up(
        hand_landmarks,
        hand_landmarker.HandLandmark.PINKY_TIP,
        hand_landmarker.HandLandmark.PINKY_PIP,
    )

    # Draw only for the index-only gesture. Any extra raised finger pauses it.
    return index_up and not middle_up and not ring_up and not pinky_up


def is_selection_mode(hand_landmarks) -> bool:
    index_up = is_finger_up(
        hand_landmarks,
        hand_landmarker.HandLandmark.INDEX_FINGER_TIP,
        hand_landmarker.HandLandmark.INDEX_FINGER_PIP,
    )
    middle_up = is_finger_up(
        hand_landmarks,
        hand_landmarker.HandLandmark.MIDDLE_FINGER_TIP,
        hand_landmarker.HandLandmark.MIDDLE_FINGER_PIP,
    )
    return index_up and middle_up


def draw_stroke(
    canvas: np.ndarray,
    current_point: Point,
    previous_point: Point | None,
    color: Color,
) -> None:
    # Wait for two consecutive drawing points to avoid jump lines.
    if previous_point is None:
        return

    cv2.line(
        canvas,
        previous_point,
        current_point,
        color,
        DRAW_THICKNESS,
        lineType=cv2.LINE_AA,
    )


def get_toolbar_buttons() -> list[ToolbarButton]:
    buttons = []
    x = TOOLBAR_MARGIN
    y = TOOLBAR_MARGIN

    for label, color in COLOR_BUTTONS:
        buttons.append(
            ToolbarButton(
                label=label,
                action="color",
                color=color,
                rect=(x, y, x + TOOLBAR_BUTTON_WIDTH, y + TOOLBAR_BUTTON_HEIGHT),
            )
        )
        x += TOOLBAR_BUTTON_WIDTH + TOOLBAR_GAP

    buttons.append(
        ToolbarButton(
            label="Clear",
            action="clear",
            color=(55, 55, 55),
            rect=(x, y, x + TOOLBAR_BUTTON_WIDTH, y + TOOLBAR_BUTTON_HEIGHT),
        )
    )
    return buttons


def find_touched_button(
    point: Point,
    buttons: list[ToolbarButton],
) -> ToolbarButton | None:
    x, y = point

    for button in buttons:
        left, top, right, bottom = button.rect
        if left <= x <= right and top <= y <= bottom:
            return button

    return None


def clear_canvas(state: DrawingState, width: int, height: int) -> None:
    state.canvas = create_canvas(width, height)
    state.previous_point = None
    state.active_toolbar_label = None
    print("Canvas cleared.")


def handle_toolbar_touch(
    point: Point,
    state: DrawingState,
    toolbar_buttons: list[ToolbarButton],
    width: int,
    height: int,
) -> None:
    touched_button = find_touched_button(point, toolbar_buttons)
    touched_label = touched_button.label if touched_button else None

    # Trigger each toolbar button once per touch, not every frame.
    if touched_button and touched_label != state.active_toolbar_label:
        if touched_button.action == "color":
            state.selected_color = touched_button.color
            print(f"Selected color: {touched_button.label}")
        elif touched_button.action == "clear":
            clear_canvas(state, width, height)

    state.active_toolbar_label = touched_label


def handle_hand_interaction(
    hand_landmarks,
    state: DrawingState,
    toolbar_buttons: list[ToolbarButton],
    width: int,
    height: int,
) -> None:
    if not hand_landmarks:
        # Forget the old point when the hand disappears to avoid jump lines.
        state.previous_point = None
        state.active_toolbar_label = None
        return

    current_point = get_index_finger_tip(hand_landmarks, width, height)

    if is_drawing_mode(hand_landmarks):
        draw_stroke(
            state.canvas,
            current_point,
            state.previous_point,
            state.selected_color,
        )
        state.previous_point = current_point
        state.active_toolbar_label = None
        return

    # Selection mode and all other gestures break the current stroke.
    state.previous_point = None

    if is_selection_mode(hand_landmarks):
        handle_toolbar_touch(current_point, state, toolbar_buttons, width, height)
    else:
        state.active_toolbar_label = None


def detect_hand(
    frame: np.ndarray,
    landmarker: hand_landmarker.HandLandmarker,
    timestamp_ms: int | None = None,
) -> hand_landmarker.HandLandmarkerResult:
    # MediaPipe expects RGB input, while OpenCV webcam frames are BGR.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb_frame)

    if timestamp_ms is None:
        timestamp_ms = int(time.monotonic() * 1000)

    return landmarker.detect_for_video(image, timestamp_ms)


def update_fps(previous_time: float, current_fps: float) -> tuple[float, float]:
    now = time.perf_counter()
    elapsed = max(now - previous_time, 1e-6)
    measured_fps = 1.0 / elapsed
    smoothed_fps = (
        measured_fps
        if current_fps == 0.0
        else current_fps * 0.9 + measured_fps * 0.1
    )
    return now, smoothed_fps


def next_video_timestamp_ms(previous_timestamp_ms: int) -> int:
    timestamp_ms = int(time.monotonic() * 1000)
    return max(timestamp_ms, previous_timestamp_ms + 1)


def draw_toolbar(
    display: np.ndarray,
    buttons: list[ToolbarButton],
    selected_color: Color,
) -> None:
    # Draw the toolbar after compositing the canvas so it stays easy to see.
    cv2.rectangle(
        display,
        (0, 0),
        (display.shape[1], TOOLBAR_HEIGHT),
        (25, 25, 25),
        -1,
    )

    for button in buttons:
        left, top, right, bottom = button.rect
        is_selected = button.action == "color" and button.color == selected_color
        text_color = (
            (0, 0, 0)
            if button.label in {"Yellow", "White"}
            else (255, 255, 255)
        )

        cv2.rectangle(display, (left, top), (right, bottom), button.color, -1)
        cv2.rectangle(display, (left, top), (right, bottom), (0, 0, 0), 1)

        if is_selected:
            # A thick border makes the active color obvious when the hand overlaps it.
            cv2.rectangle(
                display,
                (left - 2, top - 2),
                (right + 2, bottom + 2),
                (255, 255, 255),
                3,
            )
            cv2.rectangle(
                display,
                (left + 3, top + 3),
                (right - 3, bottom - 3),
                (0, 0, 0),
                2,
            )

        draw_centered_label(display, button.label, button.rect, text_color)


def draw_centered_label(
    display: np.ndarray,
    label: str,
    rect: Rect,
    color: Color,
) -> None:
    left, top, right, bottom = rect
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    text_x = left + (right - left - text_size[0]) // 2
    text_y = top + (bottom - top + text_size[1]) // 2

    cv2.putText(
        display,
        label,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )


def draw_fps(display: np.ndarray, fps: float) -> None:
    label = f"FPS: {fps:.1f}"
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    x = max(8, display.shape[1] - text_size[0] - 16)
    y = TOOLBAR_HEIGHT + 28

    cv2.rectangle(
        display,
        (x - 8, y - text_size[1] - 8),
        (display.shape[1] - 8, y + 8),
        (25, 25, 25),
        -1,
    )
    cv2.putText(
        display,
        label,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_hand_tracking(display: np.ndarray, hand_landmarks) -> None:
    # Draw MediaPipe's full hand skeleton first, then highlight the fingertip.
    height, width = display.shape[:2]
    drawing_utils.draw_landmarks(
        display,
        hand_landmarks,
        hand_landmarker.HandLandmarksConnections.HAND_CONNECTIONS,
    )

    index_x, index_y = get_index_finger_tip(hand_landmarks, width, height)
    cv2.circle(display, (index_x, index_y), INDEX_TIP_RADIUS, INDEX_TIP_COLOR, -1)


def compose_display(
    frame: np.ndarray,
    state: DrawingState,
    toolbar_buttons: list[ToolbarButton],
    hand_landmarks,
    fps: float,
) -> np.ndarray:
    display = cv2.addWeighted(frame, 1.0, state.canvas, CANVAS_ALPHA, 0)
    draw_toolbar(display, toolbar_buttons, state.selected_color)
    draw_fps(display, fps)

    if hand_landmarks:
        draw_hand_tracking(display, hand_landmarks)

    return display


def handle_keyboard(key: int, state: DrawingState, width: int, height: int) -> bool:
    if key == ord("q"):
        return False

    if key == ord("c"):
        clear_canvas(state, width, height)

    if key == ord("s"):
        output_path = save_canvas(state.canvas)
        print(f"Drawing saved to {output_path}")

    return True


def print_startup_message() -> None:
    print("Air Drawing App")
    print("Controls: q = quit, c = clear canvas, s = save drawing")
    print("Gestures: index = draw, index + middle = toolbar / move mode")


def run_app(
    camera: cv2.VideoCapture,
    landmarker: hand_landmarker.HandLandmarker,
    width: int,
    height: int,
) -> None:
    state = DrawingState(canvas=create_canvas(width, height))
    toolbar_buttons = get_toolbar_buttons()
    previous_fps_time = time.perf_counter()
    fps = 0.0
    last_timestamp_ms = 0

    print_startup_message()

    while True:
        frame = read_frame(camera)
        if frame is None:
            print("Could not read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        timestamp_ms = next_video_timestamp_ms(last_timestamp_ms)
        last_timestamp_ms = timestamp_ms
        results = detect_hand(frame, landmarker, timestamp_ms)
        hand_landmarks = (
            results.hand_landmarks[0] if results.hand_landmarks else None
        )

        handle_hand_interaction(
            hand_landmarks,
            state,
            toolbar_buttons,
            width,
            height,
        )

        previous_fps_time, fps = update_fps(previous_fps_time, fps)
        display = compose_display(frame, state, toolbar_buttons, hand_landmarks, fps)
        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF
        if not handle_keyboard(key, state, width, height):
            break


def main() -> None:
    camera = None
    landmarker = None

    try:
        camera = open_camera()
        first_frame = read_frame(camera)
        if first_frame is None:
            raise RuntimeError("Could not read from webcam.")

        height, width = first_frame.shape[:2]
        landmarker = create_hand_landmarker()
        run_app(camera, landmarker, width, height)
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}")
    finally:
        if landmarker is not None:
            landmarker.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
