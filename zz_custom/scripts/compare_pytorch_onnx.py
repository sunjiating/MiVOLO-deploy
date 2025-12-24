#!/usr/bin/env python3
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


def parse_args():
    parser = argparse.ArgumentParser(description="Compare MiVOLO PyTorch vs ONNX outputs.")
    parser.add_argument("--model-path", type=Path, default=Path(
        "/workspace/models/models--iitolstykh--mivolo_v2/snapshots/00f6ed75cf0ad92d65248426477b14e205bcb4d1"
    ))
    parser.add_argument("--onnx", type=Path, default=Path("/workspace/zz_custom/mivolo_fp32.onnx"))
    parser.add_argument("--image", type=Path, default=Path("/workspace/MCDNOHA_SP001.jpg"))
    parser.add_argument("--face", type=int, nargs=4, default=[625, 46, 686, 121], help="x1 y1 x2 y2")
    parser.add_argument("--body", type=int, nargs=4, default=[534, 16, 790, 559], help="x1 y1 x2 y2")
    return parser.parse_args()


def crop(image, box):
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
    return image[y1:y2, x1:x2]


def main():
    args = parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        raise RuntimeError(f"Failed to load image {args.image}")

    processor = AutoImageProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageClassification.from_pretrained(args.model_path, trust_remote_code=True)
    model.eval()

    faces = processor(images=[crop(image, args.face)])["pixel_values"]
    bodies = processor(images=[crop(image, args.body)])["pixel_values"]
    concat_input = torch.cat((faces, bodies), dim=1).float()

    with torch.no_grad():
        pt_logits = model(concat_input=concat_input, return_dict=False)[0]
    pt_logits_np = pt_logits.cpu().numpy()

    session = ort.InferenceSession(str(args.onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"concat_input": concat_input.cpu().numpy()})[0]

    diff = np.abs(pt_logits_np - onnx_logits)
    print(f"Max abs difference: {diff.max():.6f}")
    print(f"PyTorch logits: {pt_logits_np}")
    print(f"ONNX logits: {onnx_logits}")


if __name__ == "__main__":
    main()
