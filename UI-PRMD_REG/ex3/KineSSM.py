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
            'head': [0, 1, 2],
            'torso': [3, 4, 5, 6, 7, 8],
            'left_arm': [9, 10, 11, 12, 13, 14, 15, 16],
            'right_arm': [17, 18, 19, 20, 21, 22, 23, 24],
            'left_leg': [25, 26, 27, 28, 29, 30, 31],
            'right_leg': [32, 33, 34, 35, 36, 37, 38]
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
        创建局部空间邻接矩阵 (J, J)
        这里使用与 UI-PRMD 39 关节语义一致的骨架连接近似拓扑。
        """
        mask = torch.eye(joint_num)

        # 这里的连接关系按“脊柱-躯干-四肢”语义组织
        # 若你有更精确的 Vicon 关节拓扑，可直接替换此列表
        connections = [
            # 躯干 / 脊柱
            (3, 4), (4, 5), (5, 6), (6, 7), (7, 8),

            # 头部连接
            (2, 3), (1, 2), (0, 1),

            # 左臂
            (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16),

            # 右臂
            (8, 17), (17, 18), (18, 19), (19, 20), (20, 21), (21, 22), (22, 23), (23, 24),

            # 左腿
            (7, 25), (25, 26), (26, 27), (27, 28), (28, 29), (29, 30), (30, 31),

            # 右腿
            (7, 32), (32, 33), (33, 34), (34, 35), (35, 36), (36, 37), (37, 38),

            # 跨侧增强
            (9, 17), (25, 32), (28, 35), (31, 38)
        ]

        for i, j in connections:
            if 0 <= i < joint_num and 0 <= j < joint_num:
                mask[i, j] = 1.0
                mask[j, i] = 1.0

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
    """
    多尺度时间金字塔 Mamba
    - 对每个解剖学组独立做时间建模
    - 在时间维度上添加可学习位置编码
    - 在每个时间尺度（T, T/2, T/4）内部进行 T×G 全局-局部扫描融合
    """
    def __init__(self, embed_dim=64, max_frames=213, group_num=6, expand=2):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_frames = max_frames
        self.group_num = group_num

        self.temporal_pos_embed = nn.Parameter(torch.randn(1, max_frames, 1, embed_dim) * 0.02)
        self.group_pos_embed = nn.Parameter(torch.randn(1, 1, group_num, embed_dim) * 0.02)

        # 三个时间尺度的 Mamba 块
        self.mamba_level1 = BidirectionalMambaBlock(embed_dim, expand)
        self.mamba_level2 = BidirectionalMambaBlock(embed_dim, expand)
        self.mamba_level3 = BidirectionalMambaBlock(embed_dim, expand)

        self.avg_pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.avg_pool4 = nn.AvgPool1d(kernel_size=2, stride=2)

        # 6个解剖学组之间的局部拓扑（用于全局-局部扫描掩码）
        self.register_buffer('group_mask', self.create_group_mask(group_num))

        # 时间局部拓扑
        self.register_buffer('time_mask', self.create_time_mask(max_frames))

    def create_time_mask(self, max_frames):
        mask = torch.eye(max_frames)
        for i in range(1, max_frames):
            mask[i, i - 1] = 1
            if i < max_frames - 1:
                mask[i, i + 1] = 1
        return mask

    def create_group_mask(self, group_num):
        """
        基于人体解剖学关系构造 6×6 组间局部连接
        组顺序必须和 AnatomicalSpatialModule 中一致：
        0=head, 1=torso, 2=left_arm, 3=right_arm, 4=left_leg, 5=right_leg
        """
        mask = torch.eye(group_num)
        connections = [
            (0, 1),  # head - torso
            (1, 2), (1, 3), (1, 4), (1, 5),  # torso - limbs
            (2, 3),  # left_arm - right_arm
            (4, 5),  # left_leg - right_leg
            (2, 4), (3, 5)  # 上下肢同侧近邻（可选增强）
        ]
        for i, j in connections:
            if i < group_num and j < group_num:
                mask[i, j] = 1
                mask[j, i] = 1
        return mask

    def _add_temporal_group_pos(self, x):
        """
        给 (B, T, G, D) 添加时间位置编码和组位置编码
        """
        B, T, G, D = x.shape
        assert G == self.group_num, f"group_num mismatch: got {G}, expected {self.group_num}"

        # 时间位置编码：插值到当前 T
        pos_t = self.temporal_pos_embed[:, :, 0, :]  # (1, max_frames, D)
        pos_t = pos_t.permute(0, 2, 1)               # (1, D, max_frames)
        pos_t = F.interpolate(pos_t, size=T, mode='linear', align_corners=False)  # (1, D, T)
        pos_t = pos_t.permute(0, 2, 1).unsqueeze(2)   # (1, T, 1, D)
        pos_t = pos_t.expand(-1, -1, G, -1)           # (1, T, G, D)

        # 组位置编码
        pos_g = self.group_pos_embed[:, :, :G, :]     # (1, 1, G, D)
        pos_g = pos_g.expand(-1, T, -1, -1)           # (1, T, G, D)

        return x + pos_t + pos_g

    def create_global_local_mask(self, T, G, device):
        """
        生成 T×G 级别的全局-局部扫描掩码
        - 全局空间: kron(I_T, group_mask)
        - 局部时间: kron(time_mask, I_G)
        """
        time_mask = self.time_mask[:T, :T].to(device)
        group_mask = self.group_mask[:G, :G].to(device)

        global_spatial = torch.kron(torch.eye(T, device=device), group_mask)       # (T*G, T*G)
        local_temporal = torch.kron(time_mask, torch.eye(G, device=device))        # (T*G, T*G)

        scan_mask = global_spatial + local_temporal
        scan_mask = scan_mask + torch.eye(T * G, device=device)
        scan_mask = scan_mask.clamp(0, 1)
        return scan_mask

    def _apply_tg_fusion(self, x, B, T_i, G, D):
        """
        在单个时间尺度上执行 T×G 全局-局部扫描融合
        输入: x (B*G, T_i, D)
        输出: (B*G, T_i, D)
        """
        # reshape: (B*G, T_i, D) → (B, T_i, G, D)
        x_4d = x.reshape(B, G, T_i, D).permute(0, 2, 1, 3)  # (B, T_i, G, D)
        # 展平: (B, T_i*G, D)
        x_flat = x_4d.reshape(B, T_i * G, D)
        # 构造掩码
        scan_mask = self.create_global_local_mask(T_i, G, x_flat.device)
        # 矩阵乘法（行归一化后聚合）
        scan_mask = scan_mask / scan_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        x_fused = torch.matmul(scan_mask, x_flat)  # (B, T_i*G, D)
        # 恢复: (B, T_i*G, D) → (B*G, T_i, D)
        x_out = x_fused.reshape(B, T_i, G, D).permute(0, 2, 1, 3).reshape(B * G, T_i, D)
        return x_out

    def forward(self, x):
        """
        输入: (B, T, G, D)
        输出: (B, T, G, D)
        """
        B, T, G, D = x.shape
        L = T

        # 加位置编码
        x = self._add_temporal_group_pos(x)

        # ---- Level 1: 原始时间尺度 ----
        x_l1_in = x.permute(0, 2, 1, 3).reshape(B * G, T, D)   # (B*G, T, D)
        x_l1 = self.mamba_level1(x_l1_in)
        x_l1 = self._apply_tg_fusion(x_l1, B, T, G, D)          # T×G 融合

        # ---- Level 2: T/2 ----
        x_down2 = x.permute(0, 2, 3, 1).reshape(B * G, D, T)   # (B*G, D, T)
        x_down2 = self.avg_pool2(x_down2).transpose(1, 2)     # (B*G, T/2, D)
        x_l2 = self.mamba_level2(x_down2)
        T2 = x_l2.shape[1]
        x_l2 = self._apply_tg_fusion(x_l2, B, T2, G, D)       # T×G 融合

        # ---- Level 3: T/4 ----
        x_down4 = x_down2.transpose(1, 2)                     # (B*G, D, T/2)
        x_down4 = self.avg_pool4(x_down4).transpose(1, 2)     # (B*G, T/4, D)
        x_l3 = self.mamba_level3(x_down4)
        T4 = x_l3.shape[1]
        x_l3 = self._apply_tg_fusion(x_l3, B, T4, G, D)       # T×G 融合

        # ---- 上采样回原始时间尺度 ----
        x_l2_up = F.interpolate(
            x_l2.transpose(1, 2), size=L, mode='linear', align_corners=False
        ).transpose(1, 2)  # (B*G, T, D)

        x_l3_up = F.interpolate(
            x_l3.transpose(1, 2), size=L, mode='linear', align_corners=False
        ).transpose(1, 2)  # (B*G, T, D)

        # 金字塔融合
        x_fused = x_l1 + x_l2_up + x_l3_up  # (B*G, T, D)

        # 恢复为 (B, T, G, D)
        x_out = x_fused.reshape(B, G, L, D).permute(0, 2, 1, 3)  # (B, T, G, D)
        return x_out


class KineSSM(nn.Module):
    """
    串行空间 -> 时间 KineSSM 架构
    - 空间分组模块：关节位置编码 + 局部邻接增强
    - 时间金字塔模块：时间位置编码 + T×G 全局-局部扫描掩码
    - 回归头
    """
    def __init__(self, joint_num=25, in_channels=3, embed_dim=64, max_frames=213, expand=2, dropout=0.3):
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

        self.regression_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        """
        输入: (B, T, J, 3)
        输出: (B, 1)
        """
        spatial_feat = self.spatial_module(x)         # (B, T, 6, D)
        temporal_feat = self.temporal_pyramid(spatial_feat)  # (B, T, 6, D)

        # 全局池化：对时间维和组维同时求均值
        pooled_feat = temporal_feat.mean(dim=(1, 2))  # (B, D)

        output = self.regression_head(pooled_feat)     # (B, 1)
        return output


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    batch_sizes = [1, 16, 32]
    time_steps = [100, 194]
    joint_num = 25
    embed_dim = 64

    for B in batch_sizes:
        for T in time_steps:
            print(f"\n测试: B={B}, T={T}")
            input_data = torch.randn(B, T, joint_num, 3).to(device)

            model = KineSSM(
                joint_num=joint_num,
                embed_dim=embed_dim,
                max_frames=194,
                expand=2,
                dropout=0.3
            ).to(device)

            output = model(input_data)
            print(f"输入形状: {input_data.shape}")
            print(f"输出形状: {output.shape}")

            assert output.shape == (B, 1), f"输出形状错误: {output.shape}"
            assert output.dtype == torch.float32, "输出类型错误"
            assert output.device == device, "输出设备错误"

    print("\n所有测试通过!")