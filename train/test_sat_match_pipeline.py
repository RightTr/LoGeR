import torch

from loger.models.layers.spm import SatelliteProbabilisticMatchingHead
from train.sat_match import matching_distribution_loss, satellite_patch_centers_m
from train.sat_register import project_predicted_queries_to_dop, soft_registration_loss


def test_matching_logits_and_gradient():
    head = SatelliteProbabilisticMatchingHead(8, 8, 16)
    output = head(torch.randn(1, 2, 8), torch.randn(1, 4, 8),
                  torch.rand(1, 4, 2), (2, 2))
    assert output["logits"].shape == (1, 2, 5)
    torch.testing.assert_close(output["probabilities"].sum((-1, -2))
                               + output["no_match_probability"], torch.ones(1, 2))
    targets = {"grid_xy": torch.zeros(1, 2, 2),
               "valid": torch.tensor([[True, False]]),
               "negative_mask": torch.tensor([[False, True]]),
               "gsd_xy_m": torch.ones(1, 2)}
    loss = matching_distribution_loss(output["logits"], targets, (2, 2), 1.0)
    loss.backward()
    assert head.query[1].weight.grad.abs().sum() > 0
    assert head.no_match.weight.grad.abs().sum() > 0


def test_satellite_centers_and_north_direction():
    centers = satellite_patch_centers_m(
        torch.tensor([[100., 200., 127., 227.]]),
        torch.tensor([[28, 28]]), torch.tensor([[0, 0, 28, 28]]), (2, 2))
    torch.testing.assert_close(centers[0], torch.tensor([
        [107., 220.], [121., 220.], [107., 206.], [121., 206.]]))


def test_registration_multimodal_and_detached_matching():
    centers = torch.tensor([[[0., 0.], [10., 0.], [20., 0.]]])
    logits = torch.tensor([[[4., -8., 4., -10.]]], requires_grad=True)
    geometry = torch.tensor([[[0., 0.]]], requires_grad=True)
    kwargs = dict(sigma_m=2., min_reliable_queries=1,
                  min_spread_m=0., max_entropy_ratio=1.1)
    near = soft_registration_loss(logits, geometry, centers,
                                  torch.ones(1, 1, dtype=torch.bool), **kwargs)
    far = soft_registration_loss(logits, torch.tensor([[[10., 0.]]]), centers,
                                 torch.ones(1, 1, dtype=torch.bool), **kwargs)
    assert near["loss"] < far["loss"]
    near["loss"].backward()
    assert geometry.grad.abs().sum() > 0
    assert logits.grad is None
    skipped = soft_registration_loss(
        torch.tensor([[[-10., -10., -10., 10.]]]), geometry.detach(),
        centers, torch.ones(1, 1, dtype=torch.bool),
        min_reliable_queries=1, min_spread_m=0.)
    assert skipped["loss"] == 0
    assert skipped["skip_rate"] == 1


def test_registration_projection_skips_singular_satellite_pose():
    camera = torch.eye(4).reshape(1, 1, 4, 4).repeat(2, 1, 1, 1)
    local = torch.zeros(2, 1, 14, 14, 3)
    local[..., 2] = 1
    pose = torch.eye(4).reshape(1, 4, 4).repeat(2, 1, 1)
    prediction = {"raw_local_points": local, "raw_camera_poses": camera,
                  "satellite_geometry": {"pose": pose, "rho": torch.ones(2)}}
    args = (torch.zeros(2, dtype=torch.long), (1, 1),
            torch.tensor([[0., 0., 13., 13.]]).repeat(2, 1),
            torch.tensor([[14, 14]]).repeat(2, 1),
            torch.tensor([[0, 0, 14, 14]]).repeat(2, 1), (1, 1))
    xy, valid = project_predicted_queries_to_dop(prediction, *args)
    torch.testing.assert_close(xy, torch.full((2, 2, 2), 6.5))
    assert valid.all()
    singular = pose.clone()
    singular[:, :3, :3] = 0
    prediction["satellite_geometry"]["pose"] = singular
    xy, valid = project_predicted_queries_to_dop(prediction, *args)
    assert torch.isfinite(xy).all()
    assert not valid.any()
