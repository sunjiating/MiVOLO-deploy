import pathlib
from transformers import AutoModelForImageClassification, AutoConfig, AutoImageProcessor
import torch
import cv2
import numpy as np
import argparse

from mivolo.model.mi_volo import MiVOLO
model_path = "/workspace/models/models--iitolstykh--mivolo_v2/snapshots/00f6ed75cf0ad92d65248426477b14e205bcb4d1"

parser = argparse.ArgumentParser(description="MiVOLO Inference")
parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("/workspace/models/model_imdb_cross_person_4.22_99.46.pth.tar"),
        help="Path to MiVOLO PyTorch checkpoint.",
    )
parser.add_argument(
        "--precision",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Precision to export. fp16 requires CUDA because CPU kernels lack half support.",
    )
parser.add_argument(
        "--without-persons",
        action="store_true",
        help="Disable person branch even if checkpoint was trained with persons.",
    )
parser.add_argument(
        "--disable-faces", action="store_true", default=False, help="If set model will use only persons if available"
    )
parser.add_argument("--device", default="cuda", help="Device to run export on. Accepts 'cpu', 'cuda', or 'auto'.")
parser.add_argument("--verbose", action="store_true", help="Print MiVOLO meta information during loading.")
args = parser.parse_args()


# load model and image processor
config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
mivolo_model = MiVOLO(
        str(args.checkpoint),
        # device=str(args.device),
        half=True,
        disable_faces=args.disable_faces,
        use_persons=not args.without_persons,
        verbose=args.verbose,
    )

image_processor = AutoImageProcessor.from_pretrained(model_path, trust_remote_code=True)
# mivolo_model.to(device='cuda')

# load test image
image = cv2.imread('/workspace/MCDNOHA_SP001.jpg')

# face crops
x1, y1, x2, y2 = [625,  46, 686, 121]
faces_crops = [image[y1:y2, x1:x2]]  # may be [None] if bodies_crops is not None

# body crops
x1, y1, x2, y2 = [534,  16, 790, 559]
bodies_crops = [image[y1:y2, x1:x2]]  # may be [None] if faces_crops is not None

# prepare BGR inputs
faces_input = image_processor(images=faces_crops)["pixel_values"]
body_input = image_processor(images=bodies_crops)["pixel_values"]

faces_input = faces_input.to(dtype=torch.float16, device=mivolo_model.device)
body_input = body_input.to(dtype=torch.float16, device=mivolo_model.device)

# inference
concat_input = torch.cat((faces_input, body_input), dim=1)
output = mivolo_model.inference(concat_input)
# output = mivolo_model.inference(faces_input)


def fill_in_results(self, output, faces_inds, bodies_inds):
    if self.meta.only_age:
        age_output = output
        gender_probs, gender_indx = None, None
    else:
        age_output = output[:, 2]
        gender_output = output[:, :2].softmax(-1)
        gender_probs, gender_indx = gender_output.topk(1)

    assert output.shape[0] == len(faces_inds) == len(bodies_inds)

    # per face
    for index in range(output.shape[0]):
        face_ind = faces_inds[index]
        body_ind = bodies_inds[index]

        # get_age
        age = age_output[index].item()
        age = age * (self.meta.max_age - self.meta.min_age) + self.meta.avg_age
        age = round(age, 2)

        print(f"\tage: {age}")

        if gender_probs is not None:
            gender = "male" if gender_indx[index].item() == 0 else "female"
            gender_score = gender_probs[index].item()

            print(f"\tgender: {gender} [{int(gender_score * 100)}%]")

# print results
fill_in_results(mivolo_model, output, [0], [0])