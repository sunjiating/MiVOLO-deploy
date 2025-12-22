#!/usr/bin/env python3
"""
Cascade inference script that combines the lightweight HuggingFace MiVOLO model
with the YOLO-based detector flow from demo.py.
"""
import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

from mivolo.data.data_reader import InputType, get_all_files, get_input_type
from mivolo.model.yolo_detector import Detector
from mivolo.structures import PersonAndFaceResult

LOGGER = logging.getLogger("cascade_infer")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cascade detector + MiVOLO inference.")
    parser.add_argument("--input", type=str, default="/workspace/MCDNOHA_SP001.jpg", help="Image file or folder with images.")
    parser.add_argument("--output", type=str, default="/workspace/zz_custom/output", help="Folder for annotated results.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/workspace/models/models--iitolstykh--mivolo_v2/snapshots/00f6ed75cf0ad92d65248426477b14e205bcb4d1",
        help="Path to the HuggingFace MiVOLO snapshot.",
    )
    parser.add_argument(
        "--detector-weights",
        type=str,
        default="/workspace/models/yolov8x_person_face.pt",
        help="YOLOv8 checkpoint trained on face/person detections.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device for MiVOLO.")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16", help="Precision for MiVOLO.")
    parser.add_argument("--draw", action="store_true", default=True, help="If set, saves annotated detections.")
    parser.add_argument(
        "--with-persons",
        action="store_true",
        default=True,
        help="Enable body crops in addition to faces (matches demo.py flag).",
    )
    parser.add_argument(
        "--disable-faces",
        action="store_true",
        default=False,
        help="Skip face crops and only rely on body detections.",
    )
    parser.add_argument(
        "--conf-thresh",
        type=float,
        default=0.4,
        help="YOLO confidence threshold (passed to mivolo.model.yolo_detector.Detector).",
    )
    parser.add_argument(
        "--iou-thresh",
        type=float,
        default=0.7,
        help="YOLO IOU threshold (passed to mivolo.model.yolo_detector.Detector).",
    )
    return parser.parse_args()


class CascadeInferencer:
    def __init__(self, args: argparse.Namespace):
        self.device = torch.device(args.device)
        if args.precision == "fp16" and self.device.type == "cpu":
            raise ValueError("FP16 precision is only supported on CUDA devices.")

        self.dtype = torch.float16 if args.precision == "fp16" else torch.float32

        self.config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
        if args.with_persons:
            self.config.use_persons = True
        else:
            self.config.use_persons = False

        if args.disable_faces:
            self.config.disable_faces = True
        else:
            self.config.disable_faces = False

        if self.config.disable_faces and not self.config.use_persons:
            raise ValueError("Cannot disable faces without enabling persons (nothing would be processed).")

        self.config.use_face_crops = not self.config.disable_faces or not self.config.with_persons_model

        self.image_processor = AutoImageProcessor.from_pretrained(args.model_path, trust_remote_code=True)
        self.model = AutoModelForImageClassification.from_pretrained(
            args.model_path,
            config=self.config,
            trust_remote_code=True,
            torch_dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()

        self.detector = Detector(
            args.detector_weights,
            device=args.device,
            conf_thresh=args.conf_thresh,
            iou_thresh=args.iou_thresh,
            verbose=False,
        )

        input_size = getattr(self.config, "input_size", 384)
        self.blank_image = np.zeros((input_size, input_size, 3), dtype=np.uint8)

        self.use_person_crops = self.config.with_persons_model and self.config.use_persons
        self.use_face_crops = self.config.use_face_crops

    def _prepare_processor_tensor(self, crops: List[Optional[np.ndarray]]) -> Optional[torch.Tensor]:
        if len(crops) == 0:
            return None
        sanitized: List[np.ndarray] = []
        for crop in crops:
            if crop is None:
                sanitized.append(self.blank_image.copy())
            else:
                sanitized.append(crop)
        batch = self.image_processor(images=sanitized)["pixel_values"]
        return batch.to(device=self.device, dtype=self.dtype)

    def _assign_predictions(
        self,
        detected_objects: PersonAndFaceResult,
        faces_inds: List[Optional[int]],
        bodies_inds: List[Optional[int]],
        output,
        image_shape: Tuple[int, int],
    ) -> List[Dict[str, object]]:
        predictions: List[Dict[str, object]] = []
        num_samples = output.age_output.shape[0]
        id2label = self.config.gender_id2label
        img_h, img_w = image_shape

        for idx in range(num_samples):
            face_ind = faces_inds[idx] if idx < len(faces_inds) else None
            body_ind = bodies_inds[idx] if idx < len(bodies_inds) else None

            age = round(float(output.age_output[idx].item()), 2)
            detected_objects.set_age(face_ind, age)
            detected_objects.set_age(body_ind, age)

            gender_label = None
            gender_score = None
            if output.gender_class_idx is not None:
                gender_idx = int(output.gender_class_idx[idx].item())
                gender_label = id2label.get(gender_idx, str(gender_idx))
            if output.gender_probs is not None:
                gender_score = float(output.gender_probs[idx].item())

            if gender_label is not None and gender_score is not None:
                detected_objects.set_gender(face_ind, gender_label, gender_score)
                detected_objects.set_gender(body_ind, gender_label, gender_score)

            face_bbox = detected_objects.get_bbox_by_ind(face_ind, img_h, img_w) if face_ind is not None else None
            body_bbox = detected_objects.get_bbox_by_ind(body_ind, img_h, img_w) if body_ind is not None else None

            predictions.append(
                {
                    "face_index": face_ind,
                    "body_index": body_ind,
                    "age": age,
                    "gender": gender_label,
                    "gender_score": gender_score,
                    "face_bbox": face_bbox.tolist() if face_bbox is not None else None,
                    "body_bbox": body_bbox.tolist() if body_bbox is not None else None,
                }
            )

        return predictions

    def _classify(self, image: np.ndarray, detections: PersonAndFaceResult) -> List[Dict[str, object]]:
        if detections.n_objects == 0:
            return []

        detections.associate_faces_with_persons()
        crops = detections.collect_crops(image)
        (bodies_inds, bodies_crops), (faces_inds, faces_crops) = crops.get_faces_with_bodies(
            self.use_person_crops, self.use_face_crops
        )

        if len(faces_crops) == 0 and len(bodies_crops) == 0:
            return []

        faces_input = self._prepare_processor_tensor(faces_crops)
        bodies_input = self._prepare_processor_tensor(bodies_crops)

        if faces_input is None and bodies_input is None:
            return []

        with torch.inference_mode():
            if self.config.with_persons_model:
                if faces_input is None or bodies_input is None:
                    raise RuntimeError("Both faces and bodies input tensors are required for this checkpoint.")
                model_output = self.model(faces_input=faces_input, body_input=bodies_input)
            else:
                if faces_input is None:
                    raise RuntimeError("Faces input tensor is required for face-only checkpoints.")
                model_output = self.model(faces_input=faces_input, body_input=None)

        return self._assign_predictions(detections, faces_inds, bodies_inds, model_output, image.shape[:2])

    def process_image(self, image_path: str, draw: bool) -> Tuple[List[Dict[str, object]], Optional[np.ndarray]]:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to read image {image_path}")

        detections = self.detector.predict(image)
        predictions = self._classify(image, detections)

        annotated = None
        if draw and detections.n_objects > 0:
            annotated = detections.plot()
        return predictions, annotated


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    inferencer = CascadeInferencer(args)

    input_type = get_input_type(args.input)
    if input_type != InputType.Image:
        raise ValueError("This script only processes images. For video streams please use demo.py.")

    image_paths = get_all_files(args.input) if os.path.isdir(args.input) else [args.input]
    if args.draw:
        Path(args.output).mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        LOGGER.info("Processing %s", image_path)
        predictions, annotated = inferencer.process_image(image_path, args.draw)

        if not predictions:
            LOGGER.info("  No face/person pairs detected.")
        for pred in predictions:
            if pred["gender"]:
                if pred["gender_score"] is not None:
                    gender_display = f"{pred['gender']} ({pred['gender_score']:.2f})"
                else:
                    gender_display = pred["gender"]
            else:
                gender_display = "N/A"
            LOGGER.info("  age=%s, gender=%s [face=%s, body=%s]", pred["age"], gender_display, pred["face_index"], pred["body_index"])

        if args.draw and annotated is not None:
            stem = Path(image_path).stem
            out_path = os.path.join(args.output, f"out_{stem}.jpg")
            cv2.imwrite(out_path, annotated)
            LOGGER.info("  Annotated result saved to %s", out_path)


if __name__ == "__main__":
    main()
