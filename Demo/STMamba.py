import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


class AnatomicalSpatialModule(nn.Module):
    def __init__(self, joint_num=39, in_channels=3, embed_dim=64):
        super().__init__()
        self.joint_num = joint_num
        self.embed_dim = embed_dim

        self.joint_encoder = nn.Sequential(
            nn.Linear(in_channels, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, embed_dim)
        )

        self.spatial_pos_embed = nn.Parameter(torch.randn(1, 1, joint_num, embed_dim) * 0.02)

        self.groups = {
            'head': [0, 1, 2],
            'torso': [3, 4, 5, 6, 7, 8],
            'left_arm': [9, 10, 11, 12, 13, 14, 15, 16],
            'right_arm': [17, 18, 19, 20, 21, 22, 23, 24],
            'left_leg': [25, 26, 27, 28, 29, 30, 31],
            'right_leg': [32, 33, 34, 35, 36, 37, 38]
        }

        self.register_buffer('local_mask', self.create_local_mask(joint_num))

        all_indices = []
        for _, indices in self.groups.items():
            all_indices.extend(indices)
        assert sorted(all_indices) == list(range(joint_num)), "分组索引不正确"

    def create_local_mask(self, joint_num):
        mask = torch.eye(joint_num)

        connections = [
            (3, 4), (4, 5), (5, 6), (6, 7), (7, 8),
            (2, 3), (1, 2), (0, 1),
            (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16),
            (8, 17), (17, 18), (18, 19), (19, 20), (20, 21), (21, 22), (22, 23), (23, 24),
            (7, 25), (25, 26), (26, 27), (27, 28), (28, 29), (29, 30), (30, 31),
            (7, 32), (32, 33), (33, 34), (34, 35), (35, 36), (36, 37), (37, 38),
            (9, 17), (25, 32), (28, 35), (31, 38)
        ]

        for i, j in connections:
            if 0 <= i < joint_num and 0 <= j < joint_num:
                mask[i, j] = 1.0
                mask[j, i] = 1.0

        return mask

    def forward(self, x):
        B, T, J, C = x.shape

        x_joint = self.joint_encoder(x)

        x_joint = x_joint + self.spatial_pos_embed[:, :, :J, :]

        x_flat = x_joint.reshape(B * T, J, self.embed_dim)

        adj = self.local_mask[:J, :J].to(x.device)
        adj = adj / adj.sum(dim=-1, keepdim=True).clamp_min(1.0)

        x_ctx = torch.einsum('ij,bjd->bid', adj, x_flat)
        x_flat = x_flat + x_ctx

        x_joint = x_flat.reshape(B, T, J, self.embed_dim)

        group_features = []
        for group_indices in self.groups.values():
            group_joints = x_joint[:, :, group_indices, :]
            group_mean = torch.mean(group_joints, dim=2)
            group_features.append(group_mean)

        x_grouped = torch.stack(group_features, dim=2)
        return x_grouped


class BidirectionalMambaBlock(nn.Module):
    def __init__(self, embed_dim, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)

        self.depthwise_conv = nn.Conv1d(
            embed_dim, embed_dim, kernel_size=3,
            padding=1, groups=embed_dim, bias=False
        )

        self.forward_mamba = Mamba(
            d_model=embed_dim,
            d_state=32,
            d_conv=4,
            expand=expand
        )

        self.backward_mamba = Mamba(
            d_model=embed_dim,
            d_state=32,
            d_conv=4,
            expand=expand
        )

        self.fusion = nn.Sequential(
            nn.Linear(2 * embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.GELU()
        )

    def forward(self, x, scan_mask=None):
        B, L, D = x.shape
        residual = x

        conv_res = x.transpose(1, 2).unsqueeze(-1)
        conv_res = F.conv2d(
            conv_res,
            self.depthwise_conv.weight.unsqueeze(-1),
            padding=(1, 0),
            groups=D
        )
        conv_res = conv_res.squeeze(-1).transpose(1, 2)

        x_norm = self.norm(x + conv_res)

        x_forward = self.forward_mamba(x_norm)

        x_backward = self.backward_mamba(x_norm.flip(1)).flip(1)

        x_out = self.fusion(torch.cat([x_forward, x_backward], dim=-1))

        if scan_mask is not None:
            scan_mask = scan_mask.to(x.device)
            scan_mask = scan_mask / scan_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            x_out = torch.matmul(scan_mask, x_out)

        return residual + x_out


class TemporalPyramidMamba(nn.Module):
    def __init__(self, embed_dim=64, max_frames=300, group_num=6, expand=2):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_frames = max_frames
        self.group_num = group_num

        self.temporal_pos_embed = nn.Parameter(torch.randn(1, max_frames, 1, embed_dim) * 0.02)
        self.group_pos_embed = nn.Parameter(torch.randn(1, 1, group_num, embed_dim) * 0.02)

        self.mamba_level1 = BidirectionalMambaBlock(embed_dim, expand)
        self.mamba_level2 = BidirectionalMambaBlock(embed_dim, expand)
        self.mamba_level3 = BidirectionalMambaBlock(embed_dim, expand)

        self.avg_pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.avg_pool4 = nn.AvgPool1d(kernel_size=2, stride=2)

        self.register_buffer('group_mask', self.create_group_mask(group_num))
        self.register_buffer('time_mask', self.create_time_mask(max_frames))

    def create_time_mask(self, max_frames):
        mask = torch.eye(max_frames)
        for i in range(1, max_frames):
            mask[i, i - 1] = 1
            if i < max_frames - 1:
                mask[i, i + 1] = 1
        return mask

    def create_group_mask(self, group_num):
        mask = torch.eye(group_num)
        connections = [
            (0, 1),
            (1, 2), (1, 3), (1, 4), (1, 5),
            (2, 3),
            (4, 5),
            (2, 4), (3, 5)
        ]
        for i, j in connections:
            if i < group_num and j < group_num:
                mask[i, j] = 1
                mask[j, i] = 1
        return mask

    def _add_temporal_group_pos(self, x):
        B, T, G, D = x.shape
        assert G == self.group_num, f"group_num mismatch: got {G}, expected {self.group_num}"

        pos_t = self.temporal_pos_embed[:, :, 0, :]
        pos_t = pos_t.permute(0, 2, 1)
        pos_t = F.interpolate(pos_t, size=T, mode='linear', align_corners=False)
        pos_t = pos_t.permute(0, 2, 1).unsqueeze(2)
        pos_t = pos_t.expand(-1, -1, G, -1)

        pos_g = self.group_pos_embed[:, :, :G, :]
        pos_g = pos_g.expand(-1, T, -1, -1)

        return x + pos_t + pos_g

    def create_global_local_mask(self, T, G, device):
        time_mask = self.time_mask[:T, :T].to(device)
        group_mask = self.group_mask[:G, :G].to(device)

        global_spatial = torch.kron(torch.eye(T, device=device), group_mask)
        local_temporal = torch.kron(time_mask, torch.eye(G, device=device))

        scan_mask = global_spatial + local_temporal
        scan_mask = scan_mask + torch.eye(T * G, device=device)
        scan_mask = scan_mask.clamp(0, 1)
        return scan_mask

    def _apply_tg_fusion(self, x, B, T_i, G, D):
        x_4d = x.reshape(B, G, T_i, D).permute(0, 2, 1, 3)
        x_flat = x_4d.reshape(B, T_i * G, D)
        scan_mask = self.create_global_local_mask(T_i, G, x_flat.device)
        scan_mask = scan_mask / scan_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        x_fused = torch.matmul(scan_mask, x_flat)
        x_out = x_fused.reshape(B, T_i, G, D).permute(0, 2, 1, 3).reshape(B * G, T_i, D)
        return x_out

    def forward(self, x):
        B, T, G, D = x.shape
        L = T

        x = self._add_temporal_group_pos(x)

        x_l1_in = x.permute(0, 2, 1, 3).reshape(B * G, T, D)
        x_l1 = self.mamba_level1(x_l1_in)
        x_l1 = self._apply_tg_fusion(x_l1, B, T, G, D)

        x_down2 = x.permute(0, 2, 3, 1).reshape(B * G, D, T)
        x_down2 = self.avg_pool2(x_down2).transpose(1, 2)
        x_l2 = self.mamba_level2(x_down2)
        T2 = x_l2.shape[1]
        x_l2 = self._apply_tg_fusion(x_l2, B, T2, G, D)

        x_down4 = x_down2.transpose(1, 2)
        x_down4 = self.avg_pool4(x_down4).transpose(1, 2)
        x_l3 = self.mamba_level3(x_down4)
        T4 = x_l3.shape[1]
        x_l3 = self._apply_tg_fusion(x_l3, B, T4, G, D)

        x_l2_up = F.interpolate(
            x_l2.transpose(1, 2), size=L, mode='linear', align_corners=False
        ).transpose(1, 2)

        x_l3_up = F.interpolate(
            x_l3.transpose(1, 2), size=L, mode='linear', align_corners=False
        ).transpose(1, 2)

        x_fused = x_l1 + x_l2_up + x_l3_up

        x_out = x_fused.reshape(B, G, L, D).permute(0, 2, 1, 3)
        return x_out


class SpatialTemporalPoseMamba(nn.Module):
    def __init__(self, joint_num=39, in_channels=3, embed_dim=64, max_frames=300, expand=2, dropout=0.3, num_classes=10):
        super().__init__()

        self.spatial_module = AnatomicalSpatialModule(
            joint_num=joint_num,
            in_channels=in_channels,
            embed_dim=embed_dim
        )

        self.temporal_pyramid = TemporalPyramidMamba(
            embed_dim=embed_dim,
            max_frames=max_frames,
            group_num=6,
            expand=expand
        )

        self.classification_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        spatial_feat = self.spatial_module(x)
        temporal_feat = self.temporal_pyramid(spatial_feat)

        pooled_feat = temporal_feat.mean(dim=(1, 2))

        output = self.classification_head(pooled_feat)
        return output
