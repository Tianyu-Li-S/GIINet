class GlobalContextModule(nn.Module):

    def __init__(self, channels, reduction_ratio=8):
        super().__init__()
        
        # 使用分组卷积减少计算量
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, 
                              groups=channels, dilation=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=2, 
                              groups=channels, dilation=2)
        
        # 简化的门控机制
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # 多尺度特征提取
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        
        # 拼接特征
        multi_scale = torch.cat([feat1, feat2], dim=1)
        
        # 生成门控权重
        gate_weights = self.gate_conv(multi_scale)
        
        # 应用门控
        enhanced = x * gate_weights
        
        return x + enhanced  # 残差连接