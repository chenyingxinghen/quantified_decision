import torch

from core.models.market_gradient import make_market_gradient_model


def inputs():
    torch.manual_seed(77)
    stage = torch.randn(3, 60, 8); stage[..., -1] = 1
    industry = torch.randn(2, 60, 8); industry[..., -1] = 1
    return (torch.randn(3, 49), stage, industry, torch.randn(60, 17),
            torch.arange(3), torch.tensor([0, 1, 2]), torch.zeros(3, dtype=torch.long))


def test_identical_initialization_and_forward_values():
    control = make_market_gradient_model('temporal_multi', 7)
    isolated = make_market_gradient_model('market_detached', 7)
    for key, value in control.state_dict().items():
        torch.testing.assert_close(value, isolated.state_dict()[key], rtol=0, atol=0)
    x = inputs()
    for key, value in control.block_outputs(*x).items():
        torch.testing.assert_close(value, isolated.block_outputs(*x)[key], rtol=0, atol=0)


def test_market_loss_only_updates_head_when_isolated():
    x = inputs()
    for arm in ('temporal_multi', 'market_detached'):
        model = make_market_gradient_model(arm, 7)
        model.block_outputs(*x)['market'].square().mean().backward()
        assert model.market_path.weight.grad.abs().sum() > 0
        for module in (model.market, model.market_read):
            gradients = [p.grad for p in module.parameters()]
            if arm == 'market_detached':
                assert all(g is None for g in gradients)
            else:
                assert sum(g.abs().sum() for g in gradients if g is not None) > 0


def test_score_and_residual_gradients_unchanged():
    x = inputs()
    for key in ('score', 'residual'):
        models = [make_market_gradient_model(arm, 7)
                  for arm in ('temporal_multi', 'market_detached')]
        for model in models:
            model.block_outputs(*x)[key].square().mean().backward()
            assert sum(p.grad.abs().sum() for p in model.market.parameters()
                       if p.grad is not None) > 0
        for (name, p), (other, q) in zip(models[0].named_parameters(), models[1].named_parameters()):
            assert name == other
            if p.grad is None:
                assert q.grad is None
            else:
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
