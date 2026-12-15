import torch

from core.models.multibranch import gradient_audit, new_model


def test_extracted_models_preserve_registered_parameter_count_and_output_shape():
    rank = new_model("rank", 7)
    joint = new_model("joint", 7)
    assert sum(p.numel() for p in rank.parameters()) == 10_457
    assert sum(p.numel() for p in joint.parameters()) == 10_456
    x = torch.randn(8, 49)
    assert rank(x)[0].shape == (8,)
    assert rank(x)[1].shape == (8, 7)


def test_joint_rank_loss_reaches_all_declared_branches():
    model = new_model("joint", 7)
    batch = 8
    rank = torch.randn(batch, 49)
    stage = torch.randn(batch, 60, 8)
    industry = torch.randn(3, 60, 8)
    member = torch.tensor([0, 1, 2, 0, 1, 2, 3, 3])
    market = torch.randn(60, 17)
    norms = gradient_audit(model, (rank, stage, industry, member, market), torch.softmax(torch.randn(batch), 0), "joint")
    assert set(norms) == {"rank", "stage", "industry", "market"}
    assert all(value > 0 for value in norms.values())
