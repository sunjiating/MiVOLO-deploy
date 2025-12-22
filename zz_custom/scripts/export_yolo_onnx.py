#!/usr/bin/env python3
import argparse
import pathlib
import shutil
import sys

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a YOLOv8 detector checkpoint to ONNX.")
    parser.add_argument(
        "--weights",
        type=pathlib.Path,
        default=pathlib.Path("/workspace/models/yolov8x_person_face.pt"),
        help="Path to the YOLO checkpoint (.pt).",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("/workspace/zz_custom/yolov8_person_face.onnx"),
        help="Destination ONNX filepath.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference size (both width and height).")
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset version.")
    parser.add_argument("--half", action="store_true", help="Export in FP16 precision.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device used by Ultralytics export (cuda or cpu).",
    )
    parser.add_argument("--simplify", action="store_true", help="Run onnxsim on the exported graph.")
    parser.add_argument("--dynamic", action="store_true", help="Export dynamic input dimensions.")
    return parser.parse_args()


def export_model(weights: pathlib.Path, imgsz: int, opset: int, half: bool, simplify: bool, dynamic: bool, device: str) -> pathlib.Path:
    model = YOLO(weights)
    export_path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        dynamic=dynamic,
        half=half,
        simplify=simplify,
        device=device,
        verbose=True,
    )
    return pathlib.Path(export_path)


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    export_path = export_model(args.weights, args.imgsz, args.opset, args.half, args.simplify, args.dynamic, args.device)
    if export_path.resolve() != args.output.resolve():
        shutil.copy2(export_path, args.output)
        print(f"Copied ONNX to {args.output}")
    else:
        print(f"Saved ONNX to {args.output}")


if __name__ == "__main__":
    main()
