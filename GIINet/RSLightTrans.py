class LightFeatureTransform(nn.Module):

    def __init__(self, dim, reduction=4, use_attention=True):
        super(LightFeatureTransform, self).__init__()
        self.dim = dim
        self.use_attention = use_attention

        self.depthwise = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.pointwise = nn.Conv2d(dim, dim, 1, bias=True)
        

        self.bn = nn.BatchNorm2d(dim)
        self.act = nn.SiLU(inplace=True)

        if use_attention:

            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, max(dim // reduction, 8), 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(dim // reduction, 8), dim, 1, bias=False),
                nn.Sigmoid()
            )

            self.spatial_attention = nn.Sequential(
                nn.Conv2d(dim, 1, 7, padding=3, groups=1, bias=False),
                nn.Sigmoid()
            )
        

        self.residual_scale = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, x):
        identity = x

        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        

        if self.use_attention:

            ca = self.channel_attention(x)
            x = x * ca
            

            sa = self.spatial_attention(x)
            x = x * sa

        x = x + self.residual_scale * identity
        
        return x