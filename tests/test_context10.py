import torch
from scripts.experiments.train_context10 import Context


def test_context_isolation():
    x = torch.randn(2, 60, 17)
    mask = torch.ones(2, 60, 1)
    reference = Context('live')
    current = reference.market(x, mask)
    for mode in ('off', 'neutral', 'lag10'):
        model = Context(mode)
        model.load_state_dict(reference.state_dict())
        expected = torch.zeros_like(x)
        if mode == 'lag10':
            expected[:, -10:] = x[:, -20:-10]
        h = model.market(x, mask)
        torch.testing.assert_close(h, current)
        context = model.context_market(h)
        target = reference.context_market(reference.market(expected, mask))
        torch.testing.assert_close(context, torch.zeros_like(target) if mode == 'off' else target)
        assert not hasattr(model, 'other')
