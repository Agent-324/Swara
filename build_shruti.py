"""Prepare a single-step ONNX decoder for the local Swara mixer."""

import hashlib

from shruti_review import ROOT


def fuse(model):
    from onnx import helper, numpy_helper

    graph = model.graph
    producers = {name: node for node in graph.node for name in node.output}
    sinks = [
        n for n in graph.node if n.op_type == "Exp" and n.output[0].startswith("/mix.")
    ]
    if len(sinks) != 8:
        raise ValueError("Unknown Shruti mixer")
    drop = set()
    for sink in sinks:
        x = sink.input[0]
        for i in range(39, -1, -1):
            sub = producers[x]
            reduce = producers[sub.input[1]]
            if (
                sub.op_type != "Sub"
                or reduce.op_type != "ReduceLogSumExp"
                or reduce.input[0] != sub.input[0]
            ):
                raise ValueError("Unexpected normalization")
            axis = numpy_helper.to_array(
                producers[reduce.input[1]].attribute[0].t
            ).tolist()
            if axis != [-1 - i % 2] or any(
                a.name == "keepdims" and a.i != 1 for a in reduce.attribute
            ):
                raise ValueError("Unexpected axis")
            drop.update([x, sub.input[1]])
            x = sub.input[0]
        sink.CopyFrom(helper.make_node("Mix4", [x], list(sink.output), domain="swara"))
    keep = [n for n in graph.node if n.output[0] not in drop]
    if len(drop) != 640 or any(x in drop for n in keep for x in n.input):
        raise ValueError("Shared normalization outputs")
    del graph.node[:]
    graph.node.extend(keep)
    model.opset_import.append(helper.make_opsetid("swara", 1))


def build(folder):
    import onnx

    source = folder / "decoder.onnx"
    model = onnx.load(source)
    fuse(model)
    onnx.checker.check_model(model)
    onnx.save(model, folder / "single.onnx")
    (folder / "single.sha256").write_text(
        hashlib.sha256(source.read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    for code in ("ta", "ml", "ml-encoder", "ml-adapted"):
        if (ROOT / code / "decoder.onnx").is_file():
            build(ROOT / code)
