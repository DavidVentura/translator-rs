"""PP-OCRv6 tiny's recognizer body with a head that names the script of every 8 pixels.

The body is cut from the exported model where its features become one vector per slice, so
it starts out knowing 48-pixel text lines. It is all convolutions and takes any width.
"""

import onnx
import torch
from onnx.utils import Extractor
from onnx2torch import convert
from torch import nn

BODY_OUT = "p2o.pd_op.pool2d.0.0"
BODY_WIDTH = 160


def _body(path: str) -> nn.Module:
    model = onnx.load(path)
    alias, nodes = {}, []
    for node in model.graph.node:
        if node.op_type == "Identity":
            alias[node.output[0]] = alias.get(node.input[0], node.input[0])
        elif node.op_type == "Constant":
            tensor = node.attribute[0].t
            tensor.name = node.output[0]
            model.graph.initializer.append(tensor)
        else:
            nodes.append(node)
    for node in nodes:
        for i, name in enumerate(node.input):
            node.input[i] = alias.get(name, name)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model = onnx.shape_inference.infer_shapes(model)
    body = Extractor(model).extract_model([model.graph.input[0].name], [BODY_OUT])
    if any(a.name == "auto_pad" and a.s != b"NOTSET" for n in body.graph.node for a in n.attribute):
        raise ValueError("the body has implicit padding, which depends on the width")
    net = convert(body)
    # Weights that reach a layer through an Add or Mul arrive as buffers, which do not train.
    for module in net.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            continue
        for name, value in list(module._buffers.items()):
            if value is not None and value.is_floating_point() and value.numel() > 64:
                del module._buffers[name]
                module.register_parameter(name, nn.Parameter(value.clone()))
    return net


class _Context(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, (1, 5), padding=(0, 2 * dilation), dilation=(1, dilation), groups=width, bias=False),
            nn.BatchNorm2d(width), nn.Conv2d(width, width, 1, bias=False), nn.BatchNorm2d(width), nn.Hardswish(),
        )

    def forward(self, x):
        return x + self.net(x)


class ScriptNet(nn.Module):
    """N x 3 x 48 x W, BGR scaled to -1..1, to N x classes x W/8 scores."""

    def __init__(self, base: str, classes: int):
        super().__init__()
        self.body = _body(base)
        self.head = nn.Sequential(_Context(BODY_WIDTH, 1), _Context(BODY_WIDTH, 2), nn.Dropout(0.1), nn.Conv2d(BODY_WIDTH, classes, 1))

    def forward(self, x):
        return self.head(self.body(x))[:, :, 0]
