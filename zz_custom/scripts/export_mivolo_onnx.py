#!/usr/bin/env python3
import argparse
import pathlib
import sys

import torch
import torch.nn.functional as F
from mivolo.model.mi_volo import MiVOLO
from torch.nn.modules.utils import _pair
from torch.onnx import register_custom_op_symbolic, symbolic_helper


class MiVOLOOnnxExportWrapper(torch.nn.Module):
    """
    Wrap bare MiVOLO classifier to expose a concat_input -> logits signature.
    """

    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, concat_input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        logits = self.base_model(concat_input)
        return logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MiVOLO checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("/workspace/models/model_only_age_imdb_4.29.pth.tar"),
        help="Path to MiVOLO PyTorch checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("/workspace/zz_custom/model_only_age_imdb_4.29.onnx"),
        help="Destination path for the exported ONNX file.",
    )
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version.")
    parser.add_argument(
        "--precision",
        choices=("fp16", "fp32"),
        default="fp32",
        help="Precision to export. fp16 requires CUDA because CPU kernels lack half support.",
    )
    parser.add_argument("--device", default="auto", help="Device to run export on. Accepts 'cpu', 'cuda', or 'auto'.")
    parser.add_argument("--batch-size", type=int, default=1, help="Dummy batch size used for tracing.")
    parser.add_argument(
        "--static-batch",
        action="store_true",
        help="Export with a fixed batch size (disables dynamic axis on the batch dimension).",
    )
    parser.add_argument("--disable-faces", action="store_true", help="Disable face branch even if checkpoint supports it.")
    parser.add_argument(
        "--without-persons",
        action="store_true",
        default=False,
        help="Disable person branch even if checkpoint was trained with persons.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print MiVOLO meta information during loading.")
    return parser.parse_args()


def register_col2im_symbolic(opset_version: int) -> None:
    """
    Torch's default symbolic for aten::col2im assumes `output_size` is a tensor.
    In our model it is a static list, so we register a slightly more permissive variant.
    """

    def _col2im_symbolic(g, input, output_size, kernel_size, dilation, padding, stride):
        def _expand_padding(pads):
            expanded = []
            for pad in pads:
                expanded.extend([pad, pad])
            return expanded

        padding = symbolic_helper._maybe_get_const(padding, "is")
        dilation = symbolic_helper._maybe_get_const(dilation, "is")
        stride = symbolic_helper._maybe_get_const(stride, "is")

        if isinstance(padding, (list, tuple)):
            adjusted_padding = _expand_padding(padding)
        else:
            raise RuntimeError("Padding for aten::col2im must be static.")

        output_dims = symbolic_helper._maybe_get_const(output_size, "is")
        output_size_value = output_size
        if isinstance(output_dims, (list, tuple)):
            num_dimensional_axis = len(output_dims)
            output_size_value = g.op("Constant", value_t=torch.tensor(output_dims, dtype=torch.long))
        else:
            tensor_sizes = symbolic_helper._get_tensor_sizes(output_size)
            if tensor_sizes is not None:
                num_dimensional_axis = tensor_sizes[0]
            else:
                num_dimensional_axis = 2  # fold works on 2D spatial dims

        if not adjusted_padding:
            adjusted_padding = [0, 0] * num_dimensional_axis

        if not isinstance(dilation, (list, tuple)):
            dilation = [1] * num_dimensional_axis

        if not isinstance(stride, (list, tuple)):
            stride = [1] * num_dimensional_axis

        return g.op(
            "Col2Im",
            input,
            output_size_value,
            kernel_size,
            dilations_i=dilation,
            pads_i=adjusted_padding,
            strides_i=stride,
        )

    register_custom_op_symbolic("aten::col2im", _col2im_symbolic, opset_version)


def _fold_via_slicing(
    input_tensor: torch.Tensor,
    output_size: tuple[int, int],
    kernel_size: tuple[int, int],
    dilation: tuple[int, int],
    padding: tuple[int, int],
    stride: tuple[int, int],
) -> torch.Tensor:
    output_h, output_w = output_size
    kernel_h, kernel_w = kernel_size
    dilation_h, dilation_w = dilation
    padding_h, padding_w = padding
    stride_h, stride_w = stride

    assert dilation_h == dilation_w == 1, "Fold replacement only supports dilation=1"
    batch, channels, num_locs = input_tensor.shape
    patches_per_loc = kernel_h * kernel_w
    assert channels % patches_per_loc == 0, "Input channels must be divisible by kernel area"
    out_channels = channels // patches_per_loc

    h_out = (output_h + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
    w_out = (output_w + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
    assert num_locs == h_out * w_out, "Input spatial locations mismatch expected fold output"

    patches = input_tensor.view(batch, out_channels, kernel_h * kernel_w, h_out, w_out)
    patches = patches.view(batch * out_channels, kernel_h * kernel_w, h_out, w_out)

    weight = input_tensor.new_zeros((kernel_h * kernel_w, 1, kernel_h, kernel_w))
    for idx in range(kernel_h * kernel_w):
        weight[idx, 0, idx // kernel_w, idx % kernel_w] = 1.0

    expected_h = (h_out - 1) * stride_h - 2 * padding_h + dilation_h * (kernel_h - 1) + 1
    expected_w = (w_out - 1) * stride_w - 2 * padding_w + dilation_w * (kernel_w - 1) + 1
    extra_h = max(0, output_h - expected_h)
    extra_w = max(0, output_w - expected_w)
    output_padding = (min(extra_h, stride_h - 1), min(extra_w, stride_w - 1))

    output = F.conv_transpose2d(
        patches,
        weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=dilation,
        output_padding=output_padding,
        groups=kernel_h * kernel_w,
    )
    output = output.view(batch, out_channels, kernel_h * kernel_w, output.shape[-2], output.shape[-1]).sum(dim=2)
    _, _, current_h, current_w = output.shape
    if current_h > output_h:
        output = output[:, :, :output_h, :]
    elif current_h < output_h:
        pad_h = output_h - current_h
        output = F.pad(output, (0, 0, 0, pad_h))
    if current_w > output_w:
        output = output[:, :, :, :output_w]
    elif current_w < output_w:
        pad_w = output_w - current_w
        output = F.pad(output, (0, pad_w, 0, 0))
    return output


def patch_fold_for_export() -> None:
    orig_fold = F.fold

    def _fold_wrapper(input_tensor, output_size, kernel_size, dilation=1, padding=0, stride=1):
        if torch.onnx.is_in_onnx_export():
            output_size_pair = _pair(output_size)
            kernel_size_pair = _pair(kernel_size)
            dilation_pair = _pair(dilation)
            padding_pair = _pair(padding)
            stride_pair = _pair(stride)
            return _fold_via_slicing(input_tensor, output_size_pair, kernel_size_pair, dilation_pair, padding_pair, stride_pair)
        return orig_fold(input_tensor, output_size, kernel_size, dilation, padding, stride)

    F.fold = _fold_wrapper  # type: ignore[assignment]


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    patch_fold_for_export()
    register_col2im_symbolic(args.opset)

    if args.device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(args.device)

    precision = torch.float16 if args.precision == "fp16" else torch.float32
    if precision == torch.float16 and torch_device.type != "cuda":
        print("FP16 export requires CUDA. Falling back to FP32.", file=sys.stderr)
        precision = torch.float32

    mivolo = MiVOLO(
        str(args.checkpoint),
        device=str(torch_device),
        half=precision == torch.float16,
        disable_faces=args.disable_faces,
        use_persons=not args.without_persons,
        verbose=args.verbose,
    )

    wrapper = MiVOLOOnnxExportWrapper(mivolo.model).to(torch_device)

    dummy_input = torch.randn(
        args.batch_size,
        mivolo.meta.in_chans,
        mivolo.meta.input_size,
        mivolo.meta.input_size,
        dtype=precision,
        device=torch_device,
    )
    print(f"Dummy input shape: {dummy_input.shape}")

    dynamic_axes = None
    if not args.static_batch:
        dynamic_axes = {"concat_input": {0: "batch"}, "logits": {0: "batch"}}

    torch.onnx.export(
        wrapper,
        dummy_input,
        args.output.as_posix(),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["concat_input"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
    )
    print(f"Exported MiVOLO ONNX model -> {args.output}")


if __name__ == "__main__":
    raise SystemExit(main())
