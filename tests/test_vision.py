# TomaLite-YOLO | vision release, 2026-12-24 | GPL-3.0 | see NOTICE.md
"""Validate architecture switches, gradients and loss state."""
from pathlib import Path
import pytest
import torch
import yaml

from models.vision import BiFPNNode, C3EMA
from models.yolo import Model
from utils.loss import ComputeLoss
from utils.wise_iou import wise_iou_v3, update_running_mean

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,ema,bifpn,wise", [
    ("baseline", 0, 0, False), ("ema", 2, 0, False), ("bifpn", 0, 4, False),
    ("wiou", 0, 0, True), ("ema_bifpn", 2, 4, False), ("full", 2, 4, True),
    ("lite", 0, 0, False), ("lite_bifpn", 0, 4, False),
])
def test_variant(name, ema, bifpn, wise):
    torch.manual_seed(1)
    model = Model(str(ROOT / f"models/{name}.yaml"))
    model.hyp = yaml.safe_load((ROOT / "data/hyp.scratch.yaml").read_text())
    model.gr = 1.0
    loss_fn = ComputeLoss(model)
    assert loss_fn.use_wiou == wise
    assert sum(isinstance(m, C3EMA) for m in model.modules()) == ema
    assert sum(isinstance(m, BiFPNNode) for m in model.modules()) == bifpn
    assert model.stride.tolist() == [8, 16, 32]
    inputs = torch.randn(2, 3, 128, 160)
    truth = torch.tensor([[0, 1, .42, .5, .23, .17], [1, 2, .1, .2, .1, .11]])
    value, parts = loss_fn(model.train()(inputs), truth)
    assert torch.isfinite(parts).all() and parts[0] > 0
    value.backward()
    for n, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    for m in model.modules():
        if isinstance(m, BiFPNNode):
            assert m.weight.grad.abs().sum() > 0
    before = loss_fn.wiou_mean.clone()
    if wise:
        assert before < 1
    with torch.no_grad():
        boxes, pred = model.eval()(inputs)
        assert boxes.shape == (2, 1260, 8)
        assert torch.isfinite(boxes).all()
        loss_fn(pred, truth)
        assert torch.equal(before, loss_fn.wiou_mean)


def test_wiou_geometry():
    a = torch.tensor([[0., 0., 2., 2.], [2., 3., 1., 2.]], requires_grad=True)
    b = torch.tensor([[0., 0., 2., 2.], [9., 8., 1., 2.]])
    loss, err = wise_iou_v3(a, b, torch.tensor(1.))
    assert loss[0] == 0 and loss[1] > 0
    assert err.tolist() == [0., 1.] and not err.requires_grad
    loss.sum().backward()
    assert torch.isfinite(a.grad).all() and a.grad[1, 0] < 0
    mean = torch.tensor(1.)
    update_running_mean(mean, [], 0.5)
    assert mean == 1
    update_running_mean(mean, [err], 0.5)
    assert mean == .75
