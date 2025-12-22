#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


def parse_args():
    parser = argparse.ArgumentParser(description="Compare C++ TensorRT outputs with PyTorch baseline.")
    parser.add_argument("--model-path", type=Path, default=Path(
        "/workspace/models/models--iitolstykh--mivolo_v2/snapshots/00f6ed75cf0ad92d65248426477b14e205bcb4d1"
    ))
    parser.add_argument("--image", type=Path, default=Path("/workspace/MCDNOHA_SP001.jpg"))
    parser.add_argument("--cpp-json", type=Path, default=Path("/workspace/zz_custom/cpp_prediction.json"))
    parser.add_argument("--face", type=int, nargs=4, default=[625, 46, 686, 121], help="x1 y1 x2 y2")
    parser.add_argument("--body", type=int, nargs=4, default=[534, 16, 790, 559], help="x1 y1 x2 y2")
    parser.add_argument("--min-age", type=float, default=0.0)
    parser.add_argument("--max-age", type=float, default=122.0)
    parser.add_argument("--avg-age", type=float, default=61.0)
    return parser.parse_args()


def crop(image, box):
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
    return image[y1:y2, x1:x2]


def main():
    args = parse_args()
    with args.cpp_json.open() as f:
        cpp_result = json.load(f)

    image = cv2.imread(str(args.image))
    processor = AutoImageProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageClassification.from_pretrained(args.model_path, trust_remote_code=True)
    model.eval()

    faces = processor(images=[crop(image, args.face)])["pixel_values"]
    bodies = processor(images=[crop(image, args.body)])["pixel_values"]
    concat_input = torch.cat((faces, bodies), dim=1).float()

    with torch.no_grad():
        logits = model(concat_input=concat_input, return_dict=False)[0]
    logits = logits.cpu().numpy()[0]

    gender_scores = torch.from_numpy(logits[:2]).softmax(dim=0)
    gender_prob, gender_idx = torch.max(gender_scores, dim=0)
    age_norm = logits[2]
    age = age_norm * (args.max_age - args.min_age) + args.avg_age

    print(f"PyTorch -> age: {age:.4f}, gender_index: {gender_idx.item()}, probability: {gender_prob.item():.6f}")
    print(f"C++ TensorRT -> age: {cpp_result['age']:.4f}, label: {cpp_result['gender_label']}, "
          f"probability: {cpp_result['gender_probability']:.6f}")
    print(f"Absolute age delta: {abs(age - cpp_result['age']):.6f}")


if __name__ == "__main__":
    main()
