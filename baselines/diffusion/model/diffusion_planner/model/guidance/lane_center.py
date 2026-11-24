import torch


def lane_center_guidance_fn(x, t, cond, inputs, *args, **kwargs) -> torch.Tensor:
    """
    Simple drivable-area penalty:
    if ego future points are outside route lane boundaries, add penalty.
    """
    B, _, _, _ = x.shape
    ego_xy = x[:, 0, 1:, :2]  # [B, T, 2]

    route_lanes = inputs["route_lanes"]      # [B, R, V, D]
    route_xy = route_lanes[..., :2]          # [B, R, V, 2]
    route_tan = route_lanes[..., 2:4]        # [B, R, V, 2]
    route_left = route_lanes[..., 4:6]       # [B, R, V, 2]
    route_right = route_lanes[..., 6:8]      # [B, R, V, 2]
    route_valid = route_lanes.abs().sum(dim=-1) > 1e-6  # [B, R, V]

    # only apply guidance in middle diffusion stage
    mask_diffusion_time = ((t < 0.15) & (t > 0.005)).to(x.dtype).view(-1)

    penalties = []
    for b in range(B):
        pts = route_xy[b][route_valid[b]]      # [N, 2]
        tan = route_tan[b][route_valid[b]]     # [N, 2]
        lvec = route_left[b][route_valid[b]]   # [N, 2]
        rvec = route_right[b][route_valid[b]]  # [N, 2]

        if pts.numel() == 0:
            penalties.append(torch.zeros((), device=x.device, dtype=x.dtype))
            continue

        # nearest route point for each timestep
        d = torch.cdist(ego_xy[b], pts)  # [T, N]
        nn_idx = d.argmin(dim=1)         # [T]

        center = pts[nn_idx]             # [T, 2]
        tvec = tan[nn_idx]               # [T, 2]
        l = lvec[nn_idx]                 # [T, 2]
        r = rvec[nn_idx]                 # [T, 2]

        tvec = tvec / (torch.norm(tvec, dim=-1, keepdim=True) + 1e-6)
        nvec = torch.stack([-tvec[:, 1], tvec[:, 0]], dim=-1)  # [T, 2]

        rel = ego_xy[b] - center
        lat = (rel * nvec).sum(dim=-1)  # signed lateral offset

        left_w = torch.clamp((l * nvec).sum(dim=-1), min=0.2)
        right_w = torch.clamp(-(r * nvec).sum(dim=-1), min=0.2)

        out_left = torch.relu(lat - left_w)
        out_right = torch.relu(-lat - right_w)
        out_amount = out_left + out_right

        penalties.append((out_amount ** 2).mean())

    penalty = torch.stack(penalties)  # [B]
    penalty = (penalty * mask_diffusion_time).mean()

    # wrapper maximizes energy -> return negative penalty
    return -2.0 * penalty
