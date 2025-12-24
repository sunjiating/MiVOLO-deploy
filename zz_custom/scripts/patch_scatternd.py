#!/usr/bin/env python3
import argparse
from pathlib import Path

import onnx
from onnx import helper


def main():
    parser = argparse.ArgumentParser(description="Set reduction='add' on ScatterND nodes.")
    parser.add_argument("--onnx", type=Path, default=Path("/workspace/zz_custom/mivolo_fp32.onnx"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    output_path = args.output or args.onnx
    model = onnx.load(args.onnx.as_posix())
    count = 0
    for node in model.graph.node:
        if node.op_type == "ScatterND":
            count += 1
            attr = next((a for a in node.attribute if a.name == "reduction"), None)
            if attr:
                attr.s = b"add"
            else:
                node.attribute.append(helper.make_attribute("reduction", "add"))
    if count == 0:
        print("No ScatterND nodes found; nothing to patch.")
    else:
        onnx.save(model, output_path.as_posix())
        print(f"Patched {count} ScatterND nodes in {output_path}")


if __name__ == "__main__":
    main()
