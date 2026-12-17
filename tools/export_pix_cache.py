"""Offline batch-one incremental export for the pinned Pix2Text MFR 1.5 decoder."""
import argparse
import hashlib
from pathlib import Path

import onnx
from onnx import TensorProto as T, helper as h


def subset(source, nodes, inputs, outputs, name):
    """Trace dependencies backwards, dropping full-prefix mask and unused weights."""
    required = {v.name for v in outputs}
    kept = []
    for node in reversed(nodes):
        if required.intersection(node.output):
            kept.append(node)
            required.update(node.input)
    weights = [v for v in source.graph.initializer if v.name in required]
    graph = h.make_graph(kept[::-1], name, inputs, outputs, weights)
    model = h.make_model(graph, opset_imports=source.opset_import, ir_version=source.ir_version)
    onnx.checker.check_model(model)
    return model


def export(path, output, *, int8=False):
    expected = dict(line.split()[::-1] for line in
                    Path(__file__).with_name("pix.sha256").read_text().splitlines())
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected["decoder_model.onnx"]:
        raise ValueError("Expected the pinned MFR decoder")
    model = onnx.load(path, load_external_data=False)
    tensor = h.make_tensor_value_info
    inputs = [tensor("input_ids", T.INT64, [1, 1]), tensor("position", T.INT64, [1, 1])]
    outputs = [model.graph.output[0]]
    cross = []
    token = []
    projection = []
    # Encoder-attention K/V need only be computed once per crop. The original
    # dynamic reshape reads batch size from a decoder state. Fix it to one.
    shape = h.make_tensor("shape", T.INT64, [4], [1, -1, 8, 32])
    flat = h.make_tensor("flat", T.INT64, [3], [8, -1, 32])
    projection.extend([h.make_node("Constant", [], ["shape"], value=shape),
                       h.make_node("Constant", [], ["flat"], value=flat)])
    for n in model.graph.node:
        name = n.name
        if name.endswith("/embed_positions/Gather_1"):
            n.input[1] = "position"
        if "/encoder_attn/" in name:
            if name.endswith(("/Reshape", "/Reshape_1")):
                n.input[1] = "shape"
            if name.endswith(("/Reshape_4", "/Reshape_5")):
                n.input[1] = "flat"
                cross.append(tensor(n.output[0], T.FLOAT, [8, "source_length", 32]))
                projection.append(n)
                continue
        projection.append(n)
        if "/self_attn/" in name:
            if name.endswith(("/Reshape_4", "/Reshape_5")):
                label = str(len(outputs)-1)
                past, current = "past_" + label, "current_" + label
                joined = n.output[0]
                n.output[0] = current
                inputs.append(tensor(past, T.FLOAT, [8, "past_length", 32]))
                outputs.append(tensor(joined, T.FLOAT, [8, "present_length", 32]))
                token.extend([n, h.make_node("Concat", [past, current], [joined], axis=1)])
                continue
            if name.endswith("/Softmax"):
                # The single query can attend to all cached positions and itself.
                n.input[0] = name.rsplit("/", 1)[0] + "/MatMul_output_0"
        token.append(n)
    if len(cross) != 12 or len(outputs) != 13:
        raise ValueError("Unexpected attention layout")
    context = subset(model, projection, [model.graph.input[1]], cross, "encoder_kv")
    step = subset(model, token, inputs + cross, outputs, "one_token")
    output.mkdir(mode=0o700)
    for graph, name in ((context, "context.onnx"), (step, "step.onnx")):
        if int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic
            quantize_dynamic(graph, str(output / name), weight_type=QuantType.QInt8,
                             op_types_to_quantize=["MatMul"])
        else:
            onnx.save(graph, output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--int8", action="store_true", help="Quantize decoder MatMul weights only")
    args = parser.parse_args()
    export(args.decoder, args.output, int8=args.int8)
