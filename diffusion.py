import torch
import torch.nn as nn

class PhysicsDiffusionLoss(nn.Module):
    def __init__(self, D=1.0, lambda_=0.1, alpha=0.1):
        super().__init__()
        self.D = D        # 扩散系数 (公式中的D)
        self.lambda_ = lambda_  # 衰减系数 (公式中的λ)
        self.alpha = alpha    # 物理损失权重 (公式中的α)

    def forward(self, u_prev, u_curr, laplacian, S_t):
        """
        计算物理扩散损失，并返回加权后的损失
        :param u_prev: 上一时间步隐变量 u_{t-1}, shape=(B, N, d) 或 (N, d)
        :param u_curr: 当前时间步隐变量 u_t, shape=(B, N, d) 或 (N, d)
        :param laplacian: 拉普拉斯矩阵 L, shape=(N, N)
        :param S_t: 第t时间步的新闻特征 (event_cnt), 对应公式中的S_t, shape=(N, K) 或 (B, N, K)
        :return: weighted_physics_loss (标量), physics_loss (标量)
        """
        # 处理批次维度
        has_batch_dim = u_prev.dim() == 3
        if has_batch_dim:
            B, N, d = u_prev.shape
        else:
            N, d = u_prev.shape
            B = 1
            u_prev = u_prev.unsqueeze(0)
            u_curr = u_curr.unsqueeze(0)
            if S_t.dim() == 2:
                S_t = S_t.unsqueeze(0)
        
        # 1. 计算实际变化：Δu_actual = u_t - u_{t-1} (公式左边)
        delta_u_actual = u_curr - u_prev  # shape=(B, N, d)

        # 2. 计算扩散项：-D * L @ u_{t-1} (公式中的扩散项)
        # 对每个批次进行处理
        diffusion_term = []
        for i in range(B):
            # 批次i的u_prev: (N, d)
            batch_u_prev = u_prev[i]
            # 计算 L @ u_prev: (N, N) @ (N, d) = (N, d)
            batch_diffusion = -self.D * torch.matmul(laplacian, batch_u_prev)
            diffusion_term.append(batch_diffusion)
        diffusion_term = torch.stack(diffusion_term, dim=0)  # shape=(B, N, d)

        # 3. 计算驱动项：S_t @ W (公式中的驱动项，W是可学习权重)
        if has_batch_dim:
            K = S_t.shape[2]
        else:
            # 注意：S_t可能已经被添加了批次维度，所以需要取最后一个维度
            K = S_t.shape[-1]
        
        if not hasattr(self, 'W') or self.W.shape[0] != K:
            # 动态创建或更新W的形状
            self.W = nn.Parameter(torch.randn(K, d, device=u_prev.device))  # W: (K, d)
        else:
            # 确保W在正确的设备上
            if self.W.device != u_prev.device:
                self.W = self.W.to(u_prev.device)
        
        # 计算 S_t @ W
        if has_batch_dim:
            drive_term = []
            for i in range(B):
                batch_S_t = S_t[i]  # (N, K)
                batch_drive = torch.matmul(batch_S_t, self.W)  # (N, K) @ (K, d) = (N, d)
                drive_term.append(batch_drive)
            drive_term = torch.stack(drive_term, dim=0)  # shape=(B, N, d)
        else:
            drive_term = torch.matmul(S_t, self.W)  # (N, K) @ (K, d) = (N, d)

        # 4. 计算衰减项：-λ * u_{t-1} (公式中的衰减项)
        decay_term = -self.lambda_ * u_prev  # shape=(B, N, d)

        # 5. 计算期望变化：Δu_expected = 扩散项 + 驱动项 + 衰减项 (公式右边)
        delta_u_expected = diffusion_term + drive_term + decay_term  # shape=(B, N, d)

        # 6. 计算物理损失：MSE(Δu_actual - Δu_expected) (公式中的L_physics)
        physics_loss = torch.mean((delta_u_actual - delta_u_expected) ** 2)

        # 7. 加权后的物理损失：α * L_physics (融入总损失)
        weighted_physics_loss = self.alpha * physics_loss

        return weighted_physics_loss, physics_loss

# ---------------------- 测试用例（符号对齐） ----------------------
if __name__ == "__main__":
    # 模拟输入
    N = 100  # 100个城市方格 (区域数)
    d = 64   # 隐变量特征维度
    u_prev = torch.randn(N, d)  # u_{t-1}：上一时间步隐变量
    u_curr = torch.randn(N, d)  # u_t：当前时间步隐变量
    # 模拟归一化拉普拉斯矩阵 L (简化版，实际需按邻接关系计算)
    laplacian = torch.eye(N) * 1.0
    for i in range(N-1):
        laplacian[i, i+1] = -0.25
        laplacian[i+1, i] = -0.25
    S_t = torch.randint(0, 10, (N, 4)).float()  

    # 初始化损失函数
    physics_loss_fn = PhysicsDiffusionLoss(D=1.0, lambda_=0.1, alpha=0.1)
    
    print("=== 基础测试 ===")
    # 计算损失
    weighted_loss, raw_loss = physics_loss_fn(u_prev, u_curr, laplacian, S_t)
    print(f"原始物理损失 L_physics: {raw_loss.item():.4f}")
    print(f"加权后物理损失 α*L_physics: {weighted_loss.item():.4f}")
    
    print("\n=== 场景1：无外部驱动（S_t=0）===\n预期：驱动项为0，隐变量趋向平滑和衰减")
    S_t_zero = torch.zeros((N, 4))
    weighted_loss, raw_loss = physics_loss_fn(u_prev, u_curr, laplacian, S_t_zero)
    print(f"无驱动损失: {raw_loss.item():.4f}")
    
    print("\n=== 场景2：无空间扩散（L=0）===\n预期：扩散项为0，只剩驱动项和衰减项")
    laplacian_zero = torch.zeros((N, N))
    weighted_loss, raw_loss = physics_loss_fn(u_prev, u_curr, laplacian_zero, S_t)
    print(f"无扩散损失: {raw_loss.item():.4f}")
    
    print("\n=== 场景3：批次维度测试 ===")
    # 批次维度输入
    batch_size = 8
    u_prev_batch = torch.randn(batch_size, N, d)
    u_curr_batch = torch.randn(batch_size, N, d)
    S_t_batch = torch.randint(0, 10, (batch_size, N, 4)).float()
    weighted_loss, raw_loss = physics_loss_fn(u_prev_batch, u_curr_batch, laplacian, S_t_batch)
    print(f"批次损失: {raw_loss.item():.4f}")
    
    print("\n=== 梯度稳定性测试 ===")
    # 测试梯度反传
    u_prev.requires_grad_(True)
    u_curr.requires_grad_(True)
    weighted_loss, raw_loss = physics_loss_fn(u_prev, u_curr, laplacian, S_t)
    weighted_loss.backward()
    grad_u_prev = u_prev.grad.norm().item()
    grad_u_curr = u_curr.grad.norm().item()
    print(f"梯度范数 - u_prev: {grad_u_prev:.4f}, u_curr: {grad_u_curr:.4f}")
    print(f"梯度范数合理范围: < 10 (无爆炸/消失)")