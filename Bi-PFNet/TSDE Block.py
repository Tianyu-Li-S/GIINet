class C3k2_RFCBAMConv(nn.Module):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            C3k_RFCBAMConv(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck_RFCBAMConv(self.c, self.c, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    
class C3k_RFCBAMConv(C3k):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e, k)
        c_ = int(c2 * e)
        
        self.m = nn.Sequential(*(Bottleneck_RFCBAMConv(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))

class Bottleneck_RFCBAMConv(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = RFCBAMConv(c_, c2, k[1])
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
    
class RFCBAMConv(nn.Module):
    
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv
        
        if kernel_size % 2 == 0:
            assert "the kernel_size must be odd."
        
        self.kernel_size = kernel_size
        self.stride = stride

        self.generate = nn.Conv2d(
            in_channel, in_channel * (kernel_size**2),
            kernel_size, padding=kernel_size//2, stride=stride,
            groups=in_channel, bias=False
        )

        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channel, max(in_channel // 16, 4), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(in_channel // 16, 4), in_channel, 1, bias=False),
            nn.Sigmoid()
        )

        self.get_weight = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )
        

        self.conv = Conv(in_channel, out_channel, k=kernel_size, s=kernel_size, p=0)
        
    def forward(self, x):
        from einops import rearrange
        
        b, c = x.shape[0:2]
        

        channel_attention = self.se(x)
   
        generate_feature = self.generate(x)
        
        h, w = generate_feature.shape[2:]
        generate_feature = generate_feature.view(b, c, self.kernel_size**2, h, w)
 
        generate_feature = generate_feature * channel_attention.unsqueeze(2)

        unfold_feature = rearrange(
            generate_feature, 
            'b c (n1 n2) h w -> b c (h n1) (w n2)', 
            n1=self.kernel_size, n2=self.kernel_size
        )
        

        max_feature, _ = torch.max(x, dim=1, keepdim=True)
        mean_feature = torch.mean(x, dim=1, keepdim=True)
        receptive_field_attention = self.get_weight(torch.cat((max_feature, mean_feature), dim=1))
        

        receptive_field_attention = nn.functional.interpolate(
            receptive_field_attention, 
            size=unfold_feature.shape[2:], 
            mode='nearest'
        )

        conv_data = unfold_feature * receptive_field_attention

        return self.conv(conv_data)