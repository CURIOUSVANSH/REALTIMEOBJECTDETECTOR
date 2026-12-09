import argparse
import ctypes

import cv2
from ultralytics import YOLOWorld


DEFAULT_OBJECTS = [
    ("person", "person"),
    ("cell phone", "cell phone"),
    ("laptop", "laptop"),
    ("keyboard", "keyboard"),
    ("computer mouse", "computer mouse"),
    ("monitor", "monitor"),
    ("book", "book"),
    ("notebook", "notebook"),
    ("paper", "paper"),
    ("pen used for writing with ink", "pen"),
    ("wooden pencil used for writing", "pencil"),
    ("felt tip marker pen", "marker"),
    ("fluorescent highlighter pen", "highlighter"),
    ("eraser used to remove pencil marks", "eraser"),
    ("ruler", "ruler"),
    ("scissors", "scissors"),
    ("stapler", "stapler"),
    ("glue stick", "glue stick"),
    ("water bottle", "water bottle"),
    ("cup", "cup"),
    ("mug", "mug"),
    ("plate", "plate"),
    ("bowl", "bowl"),
    ("spoon", "spoon"),
    ("fork", "fork"),
    ("knife", "knife"),
    ("backpack", "backpack"),
    ("handbag", "handbag"),
    ("wallet", "wallet"),
    ("keys", "keys"),
    ("glasses", "glasses"),
    ("watch", "watch"),
    ("shoe", "shoe"),
    ("hat", "hat"),
    ("umbrella", "umbrella"),
    ("toy", "toy"),
    ("ball", "ball"),
    ("plant", "plant"),
    ("fruit", "fruit"),
    ("box", "box"),
    ("can", "can"),
    ("remote control", "remote control"),
    ("headphones", "headphones"),
    ("charger", "charger"),
    ("hammer", "hammer"),
    ("screwdriver", "screwdriver"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and label objects using your webcam."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.45,
        help="Minimum detection confidence from 0 to 1 (default: 0.45).",
    )
    parser.add_argument(
        "--model",
        default="yolov8s-world.pt",
        help="Ultralytics YOLO-World model file (default: yolov8s-world.pt).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Object names to look for; provide one or more names.",
    )
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1.")
    return args


def main() -> None:
    args = parse_args()
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open webcam {args.camera}. Check that it is connected "
            "and not being used by another application."
        )

    try:
        model = YOLOWorld(args.model)
        if args.classes is None:
            prompts = [prompt for prompt, _ in DEFAULT_OBJECTS]
            labels = [label for _, label in DEFAULT_OBJECTS]
        else:
            prompts = args.classes
            labels = args.classes
        model.set_classes(prompts)
        window_name = "Real-Time Object Detector (Q or Esc to quit)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            window_name,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN,
        )
        cv2.waitKey(1)
        screen_width = ctypes.windll.user32.GetSystemMetrics(0)
        screen_height = ctypes.windll.user32.GetSystemMetrics(1)

        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            result = model.predict(
                source=frame,
                conf=args.confidence,
                verbose=False,
            )[0]
            annotated = frame.copy()
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    x1, y1, x2, y2 = (
                        int(value) for value in box.xyxy[0].tolist()
                    )
                    label = f"{labels[class_id]} {confidence:.0%}"
                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (0, 220, 0),
                        2,
                    )
                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 220, 0),
                        2,
                        cv2.LINE_AA,
                    )
            frame_height, frame_width = annotated.shape[:2]
            scale = min(
                screen_width / frame_width,
                screen_height / frame_height,
            )
            resized_width = max(1, round(frame_width * scale))
            resized_height = max(1, round(frame_height * scale))
            resized = cv2.resize(
                annotated,
                (resized_width, resized_height),
                interpolation=(
                    cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
                ),
            )
            horizontal_padding = screen_width - resized_width
            vertical_padding = screen_height - resized_height
            display_frame = cv2.copyMakeBorder(
                resized,
                vertical_padding // 2,
                vertical_padding - vertical_padding // 2,
                horizontal_padding // 2,
                horizontal_padding - horizontal_padding // 2,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
