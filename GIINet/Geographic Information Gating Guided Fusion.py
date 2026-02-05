class QueryGuidedGatedAttention(nn.Module):

    def __init__(self, c1, reduction_ratio=16, kernel_size=7):

        super().__init__()
        

        self.rgb_channels = c1 // 2
        self.dem_channels = c1 // 2
        
        self.channel_attention = QueryChannelAttention(
            self.rgb_channels, self.dem_channels, reduction_ratio
        )
        
     
        self.spatial_attention = QuerySpatialAttention(
            self.rgb_channels, self.dem_channels, kernel_size
        )
        

        self.fusion = nn.Sequential(
            nn.Conv2d(c1, c1, 3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
       
        # 分割RGB和DEM特征
        rgb_feat = x[:, :self.rgb_channels, :, :]
        dem_feat = x[:, self.rgb_channels:, :, :]
        
        # 先应用通道注意力
        channel_attended = self.channel_attention(rgb_feat, dem_feat)
        
        # 再应用空间注意力
        spatial_attended = self.spatial_attention(channel_attended)
        
        # 最终融合
        output = self.fusion(spatial_attended)
        
        return output + x  # 残差连接


class QueryChannelAttention(nn.Module):
    """查询引导的通道注意力"""
    def __init__(self, query_channels, key_channels, reduction_ratio=16):
        super().__init__()
        self.query_channels = query_channels
        self.key_channels = key_channels
        
  
        self.query_compress = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(query_channels, query_channels // reduction_ratio, 1),
            nn.ReLU(inplace=True)
        )

        self.key_compress = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(key_channels, key_channels // reduction_ratio, 1),
            nn.ReLU(inplace=True)
        )

        self.attention_generator = nn.Sequential(
            nn.Linear(query_channels // reduction_ratio + key_channels // reduction_ratio,
                     key_channels),
            nn.Sigmoid()
        )
        
    def forward(self, query_feat, key_feat):

        B, C_q, H, W = query_feat.shape
        _, C_k, _, _ = key_feat.shape
        
        # 压缩查询特征 (RGB)
        query_pooled = self.query_compress(query_feat).view(B, -1)  # [B, C_q//r]
        
        # 压缩键特征 (DEM)
        key_pooled = self.key_compress(key_feat).view(B, -1)  # [B, C_k//r]
        
        # 生成通道注意力权重
        combined = torch.cat([query_pooled, key_pooled], dim=1)  # [B, (C_q+C_k)//r]
        channel_weights = self.attention_generator(combined)  # [B, C_k]
        channel_weights = channel_weights.view(B, C_k, 1, 1)  # [B, C_k, 1, 1]
        
        # 应用通道注意力到DEM特征
        attended_dem = key_feat * channel_weights
        
        # 拼接RGB和注意力加权的DEM特征
        output = torch.cat([query_feat, attended_dem], dim=1)
        
        return output
class QuerySpatialAttention(nn.Module):
    """查询引导的空间注意力"""
    def __init__(self, query_channels, key_channels, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        
        # 使用查询和键特征的交互生成空间注意力
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: 输入特征图 [B, C, H, W] (已包含RGB和DEM)
        Returns:
            空间注意力加权的特征图
        """
        # 假设x的前半部分是RGB特征，后半部分是DEM特征
        B, C, H, W = x.shape
        mid = C // 2
        
        rgb_feat = x[:, :mid, :, :]
        dem_feat = x[:, mid:, :, :]
        
        # 计算RGB和DEM特征的均值和最大值
        rgb_mean = torch.mean(rgb_feat, dim=1, keepdim=True)  # [B, 1, H, W]
        rgb_max, _ = torch.max(rgb_feat, dim=1, keepdim=True)  # [B, 1, H, W]
        
        dem_mean = torch.mean(dem_feat, dim=1, keepdim=True)  # [B, 1, H, W]
        dem_max, _ = torch.max(dem_feat, dim=1, keepdim=True)  # [B, 1, H, W]
        

        spatial_input = torch.cat([
            rgb_mean,      # RGB均值
            dem_max        # DEM最大值 (突出DEM中的显著特征)
        ], dim=1)
        
        spatial_weights = self.conv(spatial_input)  # [B, 1, H, W]
        
        # 应用空间注意力
        output = x * spatial_weights
        
        return output
