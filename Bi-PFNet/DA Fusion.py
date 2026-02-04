class SimpleFusionConv(nn.Module):

    
    def __init__(self, c1: int, c2: int, k: int = 3):

        super().__init__()
        
        self.depthwise = nn.Conv2d(c1, c1, k, padding=k//2, groups=c1, bias=False)
        self.pointwise = nn.Conv2d(c1, c2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c2)
        self.act = nn.ReLU(inplace=True)
        

        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, max(c2 // 16, 4), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c2 // 16, 4), c2, 1, bias=False),
            nn.Sigmoid()
        )
        

        self.use_residual = (c1 == c2)
        if self.use_residual:
            self.residual_conv = nn.Conv2d(c1, c2, 1, bias=False)
    
    def forward(self, x):
        identity = x
        

        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn1(x)
        x = self.act(x)

        attention = self.channel_attention(x)
        x = x * attention
        

        if self.use_residual:
            if identity.shape != x.shape:
                identity = self.residual_conv(identity)
            x = x + identity
        
        return x