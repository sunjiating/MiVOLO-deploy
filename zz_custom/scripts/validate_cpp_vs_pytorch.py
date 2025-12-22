#!/usr/bin/env python3
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from transformers import AutoModelForImageClassification

from mivolo.data.misc import prepare_classification_images


@dataclass
class DetectionEntry:
    bbox: List[int]
    age: Optional[float]
    gender: Optional[str]
    gender_prob: Optional[float]
    json_idx: int


@dataclass
class SampleDef:
    face_idx: Optional[int]
    person_idx: Optional[int]
    face_bbox: Optional[List[int]]
    person_bbox: Optional[List[int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare C++ cascade JSON outputs with PyTorch MiVOLO results.")
    parser.add_argument("--image", type=Path, default=Path("/workspace/MCDNOHA_SP001.jpg"))
    parser.add_argument("--cpp-json", type=Path, default=Path("/workspace/zz_custom/cascade_outputs/MCDNOHA_SP001.json"))
    parser.add_argument("--model-path", type=Path, default=Path(
        "/workspace/models/models--iitolstykh--mivolo_v2/snapshots/00f6ed75cf0ad92d65248426477b14e205bcb4d1"
    ))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-age", type=float, default=0.0)
    parser.add_argument("--max-age", type=float, default=122.0)
    parser.add_argument("--avg-age", type=float, default=61.0)
    return parser.parse_args()


def load_cpp_results(path: Path) -> Tuple[List[dict], List[DetectionEntry], List[DetectionEntry]]:
    with path.open() as f:
        data = json.load(f)

    detections = data.get("detections", [])
    persons: List[DetectionEntry] = []
    faces: List[DetectionEntry] = []
    for idx, det in enumerate(detections):
        det["json_idx"] = idx
        entry = DetectionEntry(
            bbox=list(det["bbox"]),
            age=det.get("age"),
            gender=det.get("gender", {}).get("label") if isinstance(det.get("gender"), dict) else det.get("gender"),
            gender_prob=det.get("gender", {}).get("probability") if isinstance(det.get("gender"), dict) else det.get("gender_probability"),
            json_idx=idx,
        )
        if det["class"] == "person":
            persons.append(entry)
        elif det["class"] == "face":
            faces.append(entry)
    return detections, persons, faces


def iou_score(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter + 1e-6
    return inter / denom


def assignment_score(person: List[int], face: List[int]) -> float:
    x1 = max(person[0], face[0])
    y1 = max(person[1], face[1])
    x2 = min(person[2], face[2])
    y2 = min(person[3], face[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    face_area = max(0, face[2] - face[0]) * max(0, face[3] - face[1])
    return 0.5 * (iou_score(person, face) + inter_area / (face_area + 1e-6))


def assign_faces(persons: List[DetectionEntry], faces: List[DetectionEntry]) -> Tuple[List[int], List[bool]]:
    assignments = [-1 for _ in range(len(faces))]
    person_taken = [False] * len(persons)
    for face_idx, face in enumerate(faces):
        best_score = 0.0
        best_idx = -1
        for person_idx, person in enumerate(persons):
            if person_taken[person_idx]:
                continue
            score = assignment_score(person.bbox, face.bbox)
            if score > best_score:
                best_score = score
                best_idx = person_idx
        if best_idx >= 0 and best_score > 1e-4:
            assignments[face_idx] = best_idx
            person_taken[best_idx] = True
    return assignments, person_taken


def build_samples(persons: List[DetectionEntry], faces: List[DetectionEntry]) -> List[SampleDef]:
    assignments, person_used = assign_faces(persons, faces)
    samples: List[SampleDef] = []
    for face_idx, person_idx in enumerate(assignments):
        person_bbox = persons[person_idx].bbox if person_idx >= 0 else None
        samples.append(
            SampleDef(
                face_idx=face_idx,
                person_idx=person_idx if person_idx >= 0 else None,
                face_bbox=faces[face_idx].bbox,
                person_bbox=person_bbox,
            )
        )
    for idx, used in enumerate(person_used):
        if not used:
            samples.append(
                SampleDef(
                    face_idx=None,
                    person_idx=idx,
                    face_bbox=None,
                    person_bbox=persons[idx].bbox,
                )
            )
    return samples


def crop(image, bbox: Optional[List[int]]) -> Optional[np.ndarray]:
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, image.shape[1] - 1))
    x2 = max(0, min(x2, image.shape[1] - 1))
    y1 = max(0, min(y1, image.shape[0] - 1))
    y2 = max(0, min(y2, image.shape[0] - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy()


def run_reference_model(image: np.ndarray, samples: List[SampleDef], model, device: torch.device, input_size: int,
                        min_age: float, max_age: float, avg_age: float) -> List[Tuple[Optional[int], Optional[int], float, Optional[str], float]]:
    face_crops = [crop(image, sample.face_bbox) for sample in samples]
    body_crops = [crop(image, sample.person_bbox) for sample in samples]

    faces_tensor = prepare_classification_images(face_crops, target_size=input_size, device=device)
    bodies_tensor = prepare_classification_images(body_crops, target_size=input_size, device=device)
    if faces_tensor is None or bodies_tensor is None:
        return []

    concat = torch.cat((faces_tensor, bodies_tensor), dim=1)
    with torch.no_grad():
        outputs = model(concat_input=concat, return_dict=True)

    raw_age = outputs.raw_age_output.cpu().numpy().reshape(len(samples))
    gender_probs = outputs.gender_probs.cpu().numpy().reshape(len(samples)) if outputs.gender_probs is not None else None
    gender_idx = outputs.gender_class_idx.cpu().numpy().reshape(len(samples)) if outputs.gender_class_idx is not None else None
    gender_labels = getattr(model.config, "gender_id2label", {0: "male", 1: "female"})

    predictions = []
    for idx, sample in enumerate(samples):
        age = float(raw_age[idx] * (max_age - min_age) + avg_age)
        if gender_probs is not None and gender_idx is not None:
            label = gender_labels.get(int(gender_idx[idx]), str(int(gender_idx[idx])))
            score = float(gender_probs[idx])
        else:
            label = None
            score = 0.0
        predictions.append((sample.face_idx, sample.person_idx, age, label, score))
    return predictions


def compare_results(persons: List[DetectionEntry], faces: List[DetectionEntry], predictions, cpp_results: List[dict]):
    face_map = {entry.json_idx: entry for entry in faces}
    person_map = {entry.json_idx: entry for entry in persons}

    for face_idx, person_idx, age, label, score in predictions:
        if face_idx is not None:
            faces[face_idx].age = age
            faces[face_idx].gender = label
            faces[face_idx].gender_prob = score
        if person_idx is not None:
            persons[person_idx].age = age
            persons[person_idx].gender = label
            persons[person_idx].gender_prob = score

    matched = 0
    for det in cpp_results:
        cls = det["class"]
        if cls == "face":
            ref_entry = face_map.get(det["json_idx"])
        elif cls == "person":
            ref_entry = person_map.get(det["json_idx"])
        else:
            continue
        if ref_entry is None or ref_entry.age is None:
            continue
        delta = abs(det["age"] - ref_entry.age) if det.get("age") is not None else None
        matched += 1
        cpp_gender_label = det.get("gender", {}).get("label") if isinstance(det.get("gender"), dict) else det.get("gender")
        print(f"- {cls} idx={det['json_idx']} cpp_age={det.get('age')} py_age={ref_entry.age:.4f} delta={delta}")
        print(f"  cpp_gender={cpp_gender_label}, py_gender={ref_entry.gender}")
    print(f"Matched {matched} detections between C++ JSON and PyTorch reference.")


def main() -> None:
    args = parse_args()
    cpp_detections, persons, faces = load_cpp_results(args.cpp_json)
    if not persons and not faces:
        print("No detections found in JSON.")
        return

    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Failed to read image {args.image}")

    samples = build_samples(persons, faces)
    device = torch.device(args.device)
    model = AutoModelForImageClassification.from_pretrained(args.model_path, trust_remote_code=True)
    model.to(device)
    model.eval()
    input_size = getattr(model.config, "input_size", 384)

    predictions = run_reference_model(image, samples, model, device, input_size, args.min_age, args.max_age, args.avg_age)
    if not predictions:
        print("No predictions generated.")
        return

    compare_results(persons, faces, predictions, cpp_detections)


if __name__ == "__main__":
    main()
