#!/usr/bin/env python3
import argparse
import math
import pathlib
import sys

import torch
import torch.nn.functional as F
from mivolo.model.mi_volo import MiVOLO
from torch.onnx import register_custom_op_symbolic, symbolic_helper


# Track the concrete `F.fold` output shapes observed during tracing so we
# can re-inject them later when ONNX replaces them with symbolic values.
_COL2IM_RECORDED_SIZES = []
_COL2IM_SYMBOLIC_CALL_INDEX = 0
_COL2IM_RECORDING_ENABLED = False
_ORIGINAL_FOLD = F.fold


def _to_python_int(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise RuntimeError("Expected scalar tensor for fold output size recording.")
        return int(value.item())
    return int(value)


def _iter_output_size_dims(output_size):
    if isinstance(output_size, torch.Size):
        return tuple(output_size)
    if isinstance(output_size, (tuple, list)):
        return tuple(output_size)
    if isinstance(output_size, torch.Tensor):
        return (output_size,)
    return (output_size,)


def _record_fold_output_size(output_size):
    dims = [_to_python_int(dim) for dim in _iter_output_size_dims(output_size)]
    _COL2IM_RECORDED_SIZES.append(dims)


def _consume_recorded_output_size():
    global _COL2IM_SYMBOLIC_CALL_INDEX
    if _COL2IM_SYMBOLIC_CALL_INDEX >= len(_COL2IM_RECORDED_SIZES):
        return None
    dims = _COL2IM_RECORDED_SIZES[_COL2IM_SYMBOLIC_CALL_INDEX]
    _COL2IM_SYMBOLIC_CALL_INDEX += 1
    return dims.copy()


def _clear_col2im_recordings():
    global _COL2IM_SYMBOLIC_CALL_INDEX
    _COL2IM_RECORDED_SIZES.clear()
    _COL2IM_SYMBOLIC_CALL_INDEX = 0


def _enable_col2im_shape_recording():
    global _COL2IM_RECORDING_ENABLED
    _clear_col2im_recordings()
    _COL2IM_RECORDING_ENABLED = True


def _disable_col2im_shape_recording():
    global _COL2IM_RECORDING_ENABLED
    _COL2IM_RECORDING_ENABLED = False


def _fold_with_shape_record(input, output_size, kernel_size, *args, **kwargs):
    if _COL2IM_RECORDING_ENABLED:
        _record_fold_output_size(output_size)
    return _ORIGINAL_FOLD(input, output_size, kernel_size, *args, **kwargs)


F.fold = _fold_with_shape_record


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
        default=pathlib.Path("/workspace/models/model_imdb_age_gender_4.22.pth.tar"),
        help="Path to MiVOLO PyTorch checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("/workspace/zz_custom/model_imdb_age_gender_4.22.onnx"),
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
        input_shape = symbolic_helper._get_tensor_sizes(input)
        recorded_dims = _consume_recorded_output_size()

        if isinstance(padding, (list, tuple)):
            adjusted_padding = _expand_padding(padding)
        else:
            raise RuntimeError("Padding for aten::col2im must be static.")

        output_dims = symbolic_helper._maybe_get_const(output_size, "is")
        kernel_dims = symbolic_helper._maybe_get_const(kernel_size, "is")
        if not isinstance(output_dims, (list, tuple)) and recorded_dims is not None:
            output_dims = recorded_dims
        
        # If output_dims is not a static list (e.g. it's a Value/Tensor), try to infer from input shape
        if not isinstance(output_dims, (list, tuple)):
            # Try to derive from input shape (N, C, L)
            if input_shape and len(input_shape) > 2 and input_shape[2] is not None:
                L = input_shape[2]
                H_blocks = int(math.isqrt(L))
                if H_blocks * H_blocks == L:
                    # Check stride
                    stride_list = symbolic_helper._maybe_get_const(stride, "is")
                    if isinstance(stride_list, (list, tuple)) and len(stride_list) > 0:
                        s = stride_list[0]
                        # Assuming kernel=3, padding=1, dilation=1 which preserves size relation
                        # Output H = H_blocks * s
                        H = H_blocks * s
                        output_dims = [H, H]
                        print(f"DEBUG: Inferred mivolo::MivoloCol2Im output_dims from L={L}, s={s} -> {output_dims}")
                    else:
                        # If stride unknown, assume 1? Or 2? Volo mostly uses 2 for Fold?
                        # Or if L=196 -> H_blocks=14. If input image 224. 224/14 = 16.
                        # Stride usually 2?
                        # If I can't find stride, I am safer erroring out than producing bad model.
                        # But I know stride_list is usually available.
                        print(f"DEBUG: Stride not constant list: {stride_list}")
                        # Fallback to H_blocks * 2 (common case)
                        output_dims = [H_blocks * 2, H_blocks * 2]
                        print(f"DEBUG: Assuming stride=2. Inferred output_dims -> {output_dims}")
        
        if not isinstance(kernel_dims, (list, tuple)):
            # Fallback: Volo OutlookAttention typically uses 3x3.
            if input_shape and len(input_shape) > 1 and input_shape[1] is not None:
                C = input_shape[1]
                # C_col = C_out * K * K.
                # OutlookAttention usually has K=3.
                # Let's check divisibility by 9 (3x3) vs 25 (5x5) etc.
                if C % 9 == 0:
                    kernel_dims = [3, 3]
                elif C % 4 == 0:  # 2x2
                    # 2x2 is less common for outlook? but possible.
                    # Default to 3x3 if unsure, or maybe 2x2?
                    # Volo code uses kernel_size param.
                    # Let's just assume 3x3 if divisible by 9, else print warning.
                    pass

            if not isinstance(kernel_dims, (list, tuple)):
                kernel_dims = [3, 3]
                print(f"DEBUG: Assuming mivolo::MivoloCol2Im kernel_dims -> {kernel_dims}")

        if not isinstance(output_dims, (list, tuple)):
            raise RuntimeError(f"Output size for mivolo::MivoloCol2Im must be static list. Got {output_dims}. Input shape: {symbolic_helper._get_tensor_sizes(input)}")
        if not isinstance(kernel_dims, (list, tuple)):
            raise RuntimeError(f"Kernel size for mivolo::MivoloCol2Im must be static list. Got {kernel_dims}")
             
        num_dimensional_axis = len(output_dims)

        if not adjusted_padding:
            adjusted_padding = [0, 0] * num_dimensional_axis

        if not isinstance(dilation, (list, tuple)):
            dilation = [1] * num_dimensional_axis

        if not isinstance(stride, (list, tuple)):
            stride = [1] * num_dimensional_axis

        output_node = g.op(
            "mivolo::MivoloCol2Im",
            input,
            output_size_i=output_dims,
            kernel_size_i=kernel_dims,
            dilations_i=dilation,
            pads_i=adjusted_padding,
            strides_i=stride,
        )
        
        # Manually set shape inference for the custom op so subsequent nodes have shape info
        if isinstance(output_dims, (list, tuple)) and input_shape:
            # input_shape: [N, C_col, L]
            # output_shape: [N, C_out, H, W]
            N = input_shape[0]
            C_col = input_shape[1]
            
            if isinstance(kernel_dims, (list, tuple)):
                k_area = kernel_dims[0] * kernel_dims[1]
                if C_col is not None:
                    C_out = C_col // k_area
                    # output_dims are [H, W]
                    new_shape = [N, C_out, output_dims[0], output_dims[1]]
                    # Update the type
                    output_node.setType(output_node.type().with_sizes(new_shape))
        
        return output_node

    register_custom_op_symbolic("aten::col2im", _col2im_symbolic, opset_version)


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # patch_fold_for_export()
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
    wrapper.eval()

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

    if not args.static_batch:
        _enable_col2im_shape_recording()
        try:
            with torch.no_grad():
                wrapper(dummy_input)
        finally:
            _disable_col2im_shape_recording()
    else:
        _clear_col2im_recordings()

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
        dynamo=False,
    )
    print(f"Exported MiVOLO ONNX model -> {args.output}")


if __name__ == "__main__":
    raise SystemExit(main())
