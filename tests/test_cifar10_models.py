"""Architecture invariants and a real optimizer/checkpoint path, without downloads."""
import pytest
import torch
from torch import nn

from src.models.cifar_resnet import CifarResNet, resnet20, resnet56, _OptionAShortcut, _BasicBlock
from src.utils import save_checkpoint, load_checkpoint


@pytest.fixture(autouse=True)
def cpu_threads():
    # Tiny batches are faster with one CPU thread; restore the caller's setting.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("constructor,depth,blocks,parameters", [
    (resnet20, 20, 3, 269722),
    (resnet56, 56, 9, 853018),
])
def test_architecture(constructor, depth, blocks, parameters):
    model = constructor().eval()
    assert sum(p.numel() for p in model.parameters()) == parameters
    assert sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in model.modules()) == depth
    assert [len(model.layer1), len(model.layer2), len(model.layer3)] == [blocks] * 3
    maps = []
    hooks = [stage.register_forward_hook(lambda module, args, out: maps.append(tuple(out.shape)))
             for stage in (model.layer1, model.layer2, model.layer3)]
    try:
        with torch.no_grad():
            logits = model(torch.randn(2, 3, 32, 32))
    finally:
        for hook in hooks:
            hook.remove()
    assert maps == [(2, 16, 32, 32), (2, 32, 16, 16), (2, 64, 8, 8)]
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()
    assert not any(isinstance(m, nn.Softmax) for m in model.modules())


def test_option_a_preserves_subsampled_channels_and_backpropagates():
    shortcut = _OptionAShortcut()
    inputs = torch.arange(16 * 4 * 4, dtype=torch.float32).reshape(1, 16, 4, 4)
    inputs.requires_grad_()
    out = shortcut(inputs)
    assert out.shape == (1, 32, 2, 2)
    assert not list(shortcut.parameters())
    assert torch.count_nonzero(out[:, :8]) == 0
    assert torch.count_nonzero(out[:, 24:]) == 0
    torch.testing.assert_close(out[:, 8:24], inputs[:, :, ::2, ::2], rtol=0, atol=0)
    out.sum().backward()
    expected = torch.zeros_like(inputs)
    expected[:, :, ::2, ::2] = 1
    torch.testing.assert_close(inputs.grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize("constructor", [resnet20, resnet56])
def test_optimizer_and_checkpoint(constructor, tmp_path):
    torch.manual_seed(42)
    model = constructor()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    inputs, targets = torch.randn(2, 3, 32, 32), torch.tensor([0, 9])
    before = model.fc.weight.detach().clone()
    loss = nn.functional.cross_entropy(model(inputs), targets)
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    optimizer.step()
    assert not torch.equal(before, model.fc.weight)
    model.eval()
    config = {"depth": model.depth, "num_classes": 10, "shortcut": "A"}
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, config)
    restored = constructor().eval()
    assert load_checkpoint(path, restored) == config
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(restored(inputs), model(inputs), rtol=0, atol=0)


@pytest.mark.parametrize("constructor", [resnet20, resnet56])
def test_explicit_class_count(constructor):
    with torch.no_grad():
        assert constructor(num_classes=7).eval()(torch.randn(1, 3, 32, 32)).shape == (1, 7)


@pytest.mark.parametrize("depth", [8, 18, 32, 20.0, True])
def test_reject_unsupported_depth(depth):
    with pytest.raises(ValueError, match="depth"):
        CifarResNet(depth)


@pytest.mark.parametrize("classes", [0, 1, 10.0, True])
def test_reject_invalid_class_count(classes):
    with pytest.raises(ValueError, match="num_classes"):
        resnet20(classes)


@pytest.mark.parametrize("shape", [(2, 1, 32, 32), (2, 3, 224, 224), (3, 32, 32), (0, 3, 32, 32)])
def test_reject_wrong_inputs(shape):
    with pytest.raises(ValueError, match="inputs"):
        resnet20()(torch.randn(*shape))


@pytest.mark.parametrize("transition", [False, True])
def test_zero_residual_branch_keeps_shortcut(transition):
    block = _BasicBlock(16, 32 if transition else 16, stride=2 if transition else 1).eval()
    # A zero residual must leave the skip path, followed by ReLU, intact.
    with torch.no_grad():
        block.conv1.weight.zero_()
        block.conv2.weight.zero_()
    inputs = torch.randn(2, 16, 4, 4)
    if transition:
        expected = torch.zeros(2, 32, 2, 2)
        expected[:, 8:24] = inputs[:, :, ::2, ::2].relu()
    else:
        expected = inputs.relu()
    with torch.no_grad():
        torch.testing.assert_close(block(inputs), expected, rtol=0, atol=0)
