"""Retarget a fully convolutional Neural SSR ONNX to a new fixed resolution.

This preserves every trained weight and graph node. PyTorch's ONNX exporter
builds each decoder Resize size from the current N/C shape plus a constant H/W
pair copied from the corresponding encoder skip. Both the public graph shape
and those four spatial constants therefore need to be retargeted together.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


def _set_shape(value_info: onnx.ValueInfoProto, shape: tuple[int, ...]) -> None:
    dimensions = value_info.type.tensor_type.shape.dim
    if len(dimensions) != len(shape):
        raise ValueError(
            f"Expected {len(shape)} dimensions for {value_info.name}, "
            f"found {len(dimensions)}"
        )
    for dimension, value in zip(dimensions, shape):
        dimension.ClearField("dim_param")
        dimension.dim_value = value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata(model: onnx.ModelProto) -> dict[str, str]:
    return {entry.key: entry.value for entry in model.metadata_props}


def _initializer_sha256(model: onnx.ModelProto) -> str:
    digest = hashlib.sha256()
    for initializer in model.graph.initializer:
        digest.update(initializer.name.encode("utf-8"))
        digest.update(initializer.SerializeToString())
    return digest.hexdigest()


def _replace_metadata(model: onnx.ModelProto, values: dict[str, str]) -> None:
    del model.metadata_props[:]
    for key, value in sorted(values.items()):
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value


def _pyramid_skip_sizes(height: int, width: int, levels: int) -> list[tuple[int, int]]:
    """Return deepest-to-shallowest skip sizes for ceil-mode 2x pooling."""

    sizes = [(height, width)]
    for _ in range(levels):
        previous_height, previous_width = sizes[-1]
        sizes.append(((previous_height + 1) // 2, (previous_width + 1) // 2))
    return list(reversed(sizes[:-1]))


def _constant_value(node: onnx.NodeProto) -> onnx.AttributeProto:
    if node.op_type != "Constant":
        raise ValueError(f"Expected Constant node, got {node.op_type}: {node.name}")
    for attribute in node.attribute:
        if attribute.name == "value" and attribute.HasField("t"):
            return attribute
    raise ValueError(f"Constant node has no tensor value: {node.name}")


def _retarget_resize_constants(
    model: onnx.ModelProto,
    old_height: int,
    old_width: int,
    new_height: int,
    new_width: int,
) -> list[dict[str, object]]:
    producers = {
        output: node
        for node in model.graph.node
        for output in node.output
        if output
    }
    resize_nodes = [node for node in model.graph.node if node.op_type == "Resize"]
    old_targets = _pyramid_skip_sizes(old_height, old_width, len(resize_nodes))
    new_targets = _pyramid_skip_sizes(new_height, new_width, len(resize_nodes))
    changes: list[dict[str, object]] = []

    if not (len(resize_nodes) == len(old_targets) == len(new_targets)):
        raise ValueError("Resize count does not match the encoder pyramid depth")
    for resize, expected_old, replacement in zip(
        resize_nodes, old_targets, new_targets
    ):
        if len(resize.input) < 4 or not resize.input[3]:
            raise ValueError(f"Resize node has no sizes input: {resize.name}")
        concat = producers.get(resize.input[3])
        if concat is None or concat.op_type != "Concat":
            raise ValueError(
                f"Resize sizes are not produced by the expected Concat: {resize.name}"
            )
        spatial_constants: list[tuple[onnx.NodeProto, onnx.AttributeProto]] = []
        for name in concat.input:
            producer = producers.get(name)
            if producer is None or producer.op_type != "Constant":
                continue
            attribute = _constant_value(producer)
            value = numpy_helper.to_array(attribute.t)
            if value.shape == (2,):
                spatial_constants.append((producer, attribute))
        if len(spatial_constants) != 1:
            raise ValueError(
                f"Expected one H/W Constant feeding {concat.name}, "
                f"found {len(spatial_constants)}"
            )
        constant, attribute = spatial_constants[0]
        actual_old = tuple(int(value) for value in numpy_helper.to_array(attribute.t))
        if actual_old != expected_old:
            raise ValueError(
                f"Unexpected spatial size in {constant.name}: "
                f"expected {expected_old}, found {actual_old}"
            )
        replacement_array = np.asarray(replacement, dtype=np.int64)
        attribute.t.CopyFrom(numpy_helper.from_array(replacement_array))
        changes.append(
            {
                "resize": resize.name,
                "constant": constant.name,
                "old_hw": list(actual_old),
                "new_hw": list(replacement),
            }
        )
    return changes


def retarget(
    source: Path,
    output: Path,
    *,
    height: int,
    width: int,
) -> Path:
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    source = source.resolve()
    output = output.resolve()
    if source == output:
        raise ValueError("source and output must be different files")

    model = onnx.load(source)
    initializer_sha256 = _initializer_sha256(model)
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise ValueError("Neural SSR ONNX must have exactly one input and output")
    input_info = model.graph.input[0]
    output_info = model.graph.output[0]
    input_shape = [
        dimension.dim_value
        for dimension in input_info.type.tensor_type.shape.dim
    ]
    output_shape = [
        dimension.dim_value
        for dimension in output_info.type.tensor_type.shape.dim
    ]
    if input_shape[:2] != [1, 15] or output_shape[:2] != [1, 3]:
        raise ValueError(
            "Expected [1,15,H,W] -> [1,3,H,W], got "
            f"{input_shape} -> {output_shape}"
        )

    resize_nodes = [node for node in model.graph.node if node.op_type == "Resize"]
    if not resize_nodes:
        raise ValueError("Expected a fully convolutional graph with Resize nodes")

    resize_changes = _retarget_resize_constants(
        model,
        old_height=input_shape[2],
        old_width=input_shape[3],
        new_height=height,
        new_width=width,
    )

    _set_shape(input_info, (1, 15, height, width))
    _set_shape(output_info, (1, 3, height, width))
    metadata = _metadata(model)
    metadata["moer_fixed_shape"] = json.dumps([1, 15, height, width])
    metadata["moer_retargeted_from"] = source.name
    _replace_metadata(model, metadata)

    if _initializer_sha256(model) != initializer_sha256:
        raise RuntimeError("A trained initializer changed while retargeting")

    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".retargeting")
    onnx.save(model, temporary)
    temporary.replace(output)

    session = ort.InferenceSession(
        str(output), providers=["CPUExecutionProvider"]
    )
    runtime_input = session.get_inputs()[0]
    runtime_output = session.get_outputs()[0]
    started = time.perf_counter()
    prediction = session.run(
        [runtime_output.name],
        {runtime_input.name: np.zeros((1, 15, height, width), dtype=np.float32)},
    )[0]
    inference_seconds = time.perf_counter() - started
    if prediction.shape != (1, 3, height, width):
        raise RuntimeError(f"Unexpected runtime output shape: {prediction.shape}")
    if not np.isfinite(prediction).all():
        raise RuntimeError("ONNX Runtime produced non-finite values")

    manifest_path = output.with_suffix(output.suffix + ".json")
    source_manifest_path = source.with_suffix(source.suffix + ".json")
    manifest = (
        json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest_path.is_file()
        else {}
    )
    manifest.setdefault("onnx", {})
    manifest["onnx"].update(
        {
            "path": str(output),
            "sha256": _sha256(output),
            "fixed_spatial_shape": True,
            "retargeted_from": str(source),
            "retargeted_without_weight_changes": True,
        }
    )
    manifest.setdefault("input", {})["shape"] = [1, 15, height, width]
    manifest.setdefault("output", {})["shape"] = [1, 3, height, width]
    if "numerical_validation" in manifest:
        manifest["source_export_numerical_validation"] = manifest.pop(
            "numerical_validation"
        )
    manifest["resolution_retarget_validation"] = {
        "onnx_checker_full_check": True,
        "onnxruntime_session_loaded": True,
        "onnxruntime_zero_input": {
            "output_shape": list(prediction.shape),
            "all_finite": True,
            "minimum": float(prediction.min()),
            "maximum": float(prediction.max()),
            "mean": float(prediction.mean()),
            "cpu_inference_seconds": inference_seconds,
        },
        "resize_node_count": len(resize_nodes),
        "resize_spatial_constants_updated": resize_changes,
        "trained_initializers_unchanged": True,
        "trained_initializers_sha256": initializer_sha256,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    arguments = parser.parse_args()
    manifest = retarget(
        arguments.source,
        arguments.output,
        height=arguments.height,
        width=arguments.width,
    )
    print(f"Wrote retargeted ONNX and manifest: {manifest}")


if __name__ == "__main__":
    main()
