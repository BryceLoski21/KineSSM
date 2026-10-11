import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


class AnatomicalSpatialModule(nn.Module):
    """
    解剖学分组空间特征提取模块
    - 关节级特征编码
    - 关节空间位置编码
    - 基于骨架拓扑的局部邻接增强
    - 解剖学分组池化
    """
    def __init__(self, joint_num=25, in_channels=3, embed_dim=64):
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

        # 关节级可学习空间位置编码
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, 1, joint_num, embed_dim) * 0.02)

        # 解剖学分组定义（25个关节 -> 6个组）
        self.groups = {
            'head': [3],
            'torso': [0, 1, 2, 20],
            'left_arm': [4, 5, 6, 7, 21, 22],
            'right_arm': [8, 9, 10, 11, 23, 24],
            'left_leg': [12, 14, 15, 16],
            'right_leg': [13, 17, 18, 19]
        }

        # 骨架局部邻接矩阵
        self.register_buffer('local_mask', self.create_local_mask(joint_num))

        # 验证分组索引
        all_indices = []
        for _, indices in self.groups.items():
            all_indices.extend(indices)
        assert sorted(all_indices) == list(range(joint_num)), "分组索引不正确"

    def create_local_mask(self, joint_num):
        """
        创建局部空间邻接矩阵
        返回: (J, J)
        """
        mask = torch.eye(joint_num)

        connections = [
            (0, 1), (1, 2), (2, 3), (1, 20), (20, 2),
            (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (7, 22),
            (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (11, 24),
            (0, 12), (0, 13), (12, 13),
            (12, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19),
            (4, 8), (14, 17), (15, 18), (16, 19)
        ]

        for i, j in connections:
            if i < joint_num and j < joint_num:
                mask[i, j] = 1
                mask[j, i] = 1
        return mask

    def forward(self, x):
        """
        输入: (B, T, J, 3)
        输出: (B, T, 6, D)
        """
        B, T, J, C = x.shape

        # 关节特征编码
        x_joint = self.joint_encoder(x)  # (B, T, J, D)

        # 添加关节空间位置编码
        x_joint = x_joint + self.spatial_pos_embed[:, :, :J, :]

        # 基于局部邻接的上下文增强
        # 将 (B, T, J, D) 展平为 (B*T, J, D)
        x_flat = x_joint.reshape(B * T, J, self.embed_dim)

        adj = self.local_mask[:J, :J].to(x.device)
        adj = adj / adj.sum(dim=-1, keepdim=True).clamp_min(1.0)

        # (B*T, J, D)
        x_ctx = torch.einsum('ij,bjd->bid', adj, x_flat)
        x_flat = x_flat + x_ctx

        x_joint = x_flat.reshape(B, T, J, self.embed_dim)

        # 解剖学分组池化
        group_features = []
        for group_indices in self.groups.values():
            group_joints = x_joint[:, :, group_indices, :]   # (B, T, len(group), D)
            group_mean = torch.mean(group_joints, dim=2)     # (B, T, D)
            group_features.append(group_mean)

        x_grouped = torch.stack(group_features, dim=2)  # (B, T, 6, D)
        return x_grouped


class BidirectionalMambaBlock(nn.Module):
    """
    双向 Mamba 块：
    - 深度可分离卷积残差路径
    - 前向 / 反向 Mamba
    - 双向特征融合
    - 可选 scan_mask
    """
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
        """
        输入: (B, L, D)
        scan_mask: (L, L) 或 None
        """
        B, L, D = x.shape
        residual = x

        # 深度可分离卷积残差
        conv_res = x.transpose(1, 2).unsqueeze(-1)  # (B, D, L, 1)
        conv_res = F.conv2d(
            conv_res,
            self.depthwise_conv.weight.unsqueeze(-1),  # (D, 1, 3, 1)
            padding=(1, 0),
            groups=D
        )
        conv_res = conv_res.squeeze(-1).transpose(1, 2)  # (B, L, D)

        x_norm = self.norm(x + conv_res)

        # 前向扫描
        x_forward = self.forward_mamba(x_norm)

        # 反向扫描
        x_backward = self.backward_mamba(x_norm.flip(1)).flip(1)

        # 双向融合
        x_out = self.fusion(torch.cat([x_forward, x_backward], dim=-1))  # (B, L, D)

        # 全局-局部扫描掩码
        if scan_mask is not None:
            scan_mask = scan_mask.to(x.device)
            scan_mask = scan_mask / scan_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            x_out = torch.matmul(scan_mask, x_out)  # (B, L, D)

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


class KineSSM(nn.Module):
    """
    串行空间 -> 时间 KineSSM 架构
    - 空间分组模块：关节位置编码 + 局部邻接增强
    - 时间金字塔模块：时间位置编码 + T×G 全局-局部扫描掩码
    - 分类头（6类动作识别）
    """
    def __init__(self, joint_num=25, in_channels=3, embed_dim=64, max_frames=194, expand=2, dropout=0.3, num_classes=6):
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
        """
        输入: (B, T, J, C)
        输出: (B, num_classes)
        """
        spatial_feat = self.spatial_module(x)         # (B, T, 6, D)
        temporal_feat = self.temporal_pyramid(spatial_feat)  # (B, T, 6, D)

        # 全局池化：对时间维和组维同时求均值
        pooled_feat = temporal_feat.mean(dim=(1, 2))  # (B, D)

        output = self.classification_head(pooled_feat)     # (B, num_classes)
        return output


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    batch_sizes = [1, 16, 32]
    time_steps = [100, 221]
    joint_num = 25
    embed_dim = 64
    num_classes = 6

    for B in batch_sizes:
        for T in time_steps:
            print(f"\n测试: B={B}, T={T}")
            input_data = torch.randn(B, T, joint_num, 3).to(device)

            model = KineSSM(
                joint_num=joint_num,
                embed_dim=embed_dim,
                max_frames=221,
                expand=2,
                dropout=0.3,
                num_classes=num_classes
            ).to(device)

            output = model(input_data)
            print(f"输入形状: {input_data.shape}")
            print(f"输出形状: {output.shape}")

            assert output.shape == (B, num_classes), f"输出形状错误: {output.shape}"
            assert output.dtype == torch.float32, "输出类型错误"
            assert output.device == device, "输出设备错误"

    print("\n所有测试通过!")
