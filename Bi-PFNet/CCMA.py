class CCMA(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels
        
  
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.gmp = nn.AdaptiveMaxPool2d((1, 1))  #
        

        self.channel_attention = nn.Sequential(
            Conv(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            Conv(channels // reduction, channels, 1)
        )
        

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        

        self.conv_hw = nn.Sequential(
            Conv(channels, channels // 2, (3, 1)),
            Conv(channels // 2, channels, (3, 1))
        )
        
        self.conv_pool_hw = Conv(channels, channels, 1)
        
 
        self.fusion_weights = nn.Parameter(torch.ones(3) / 3) 
        
    def forward(self, x):
        b, c, h, w = x.size()
        

        gap_feat = self.gap(x)
        gmp_feat = self.gmp(x)
        channel_feat = (gap_feat + gmp_feat) / 2
        channel_attn = self.channel_attention(channel_feat).sigmoid()

        x_pool_h = self.pool_h(x)  # [b, c, h, 1]
        x_pool_w = self.pool_w(x).permute(0, 1, 3, 2)  # [b, c, w, 1]

        x_pool_hw = torch.cat([x_pool_h, x_pool_w], dim=2)  # [b, c, h+w, 1]
        x_pool_hw = self.conv_hw(x_pool_hw)
        

        x_pool_h, x_pool_w = torch.split(x_pool_hw, [h, w], dim=2)
        x_pool_hw_weight = self.conv_pool_hw(x_pool_hw).sigmoid()
        x_pool_h_weight, x_pool_w_weight = torch.split(x_pool_hw_weight, [h, w], dim=2)

        x_pool_h = x_pool_h * x_pool_h_weight
        x_pool_w = x_pool_w * x_pool_w_weight
        

        spatial_attn = x_pool_h.sigmoid() * x_pool_w.permute(0, 1, 3, 2).sigmoid()

        channel_weight = self.fusion_weights[0]
        spatial_weight = self.fusion_weights[1]
        residual_weight = self.fusion_weights[2]
        
        output = (x * channel_attn * channel_weight + 
                 x * spatial_attn * spatial_weight + 
                 x * residual_weight)
        
        return output