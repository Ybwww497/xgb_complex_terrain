"""XGB 腿部正运动学，尺寸来自 xgb_ct/assets/xgb.xml。"""

import torch

# 关节顺序 FAR, FBL, RAR, RBL × (ABAD, HIP, KNEE)；FAR/RAR 在右侧（y < 0）。
_HIP_X, _HIP_Y, _ABAD_LEN = 0.17449, 0.062, 0.0974
_THIGH, _SHANK, _FOOT_RADIUS = 0.2, 0.21366, 0.03
_SIDE = (-1.0, 1.0, -1.0, 1.0)
_FRONT = (1.0, 1.0, -1.0, -1.0)


def foot_positions(joint_pos: torch.Tensor) -> torch.Tensor:
  """[B, 12] 关节角 → [B, 4, 3] 足端球心在机身坐标系中的位置。"""
  q = joint_pos.view(-1, 4, 3)
  abad, hip, knee = q[..., 0], q[..., 1], q[..., 1] + q[..., 2]
  side = torch.tensor(_SIDE, device=q.device)
  front = torch.tensor(_FRONT, device=q.device)
  x = front * _HIP_X - _THIGH * torch.sin(hip) - _SHANK * torch.sin(knee)
  z = -_THIGH * torch.cos(hip) - _SHANK * torch.cos(knee)
  y = side * _ABAD_LEN
  c, s = torch.cos(abad), torch.sin(abad)
  return torch.stack([x, side * _HIP_Y + c * y - s * z, s * y + c * z], dim=-1)


def foot_drop(joint_pos: torch.Tensor, gravity_b: torch.Tensor) -> torch.Tensor:
  """机身原点比最低的脚底高多少，m。不依赖地图，开局空图时也可用。[自定]"""
  down = torch.nn.functional.normalize(gravity_b, dim=-1)
  depth = torch.einsum("bij,bj->bi", foot_positions(joint_pos), down)
  return depth.max(dim=-1).values + _FOOT_RADIUS
