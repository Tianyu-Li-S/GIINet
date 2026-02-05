class C3k2_DEConv(nn.Module):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            C3k_DEConv(self.c, self.c, 2, shortcut, g) if c3k
            else Bottleneck_DEConv(self.c, self.c, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    
class Bottleneck_DEConv(Bottleneck):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        self.cv2 = DEConv(c_)

class C3k_DEConv(C3k):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e, k)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(Bottleneck_DEConv(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


class DEConv(nn.Module):
    def __init__(self, dim, reduction=4):
        super(DEConv, self).__init__()

        hidden_dim = max(dim // reduction, 8)  

        self.conv_cd = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim, 1, bias=True)  
        )

        self.conv_hd = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim, 1, bias=True)
        )

        self.conv_vd = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim, 1, bias=True)
        )
        

        self.conv_ad = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim, 1, bias=True)
        )
        

        self.conv_std = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim, 1, bias=True)
        )
        

        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, 5, 1),
            nn.Sigmoid()
        )
        
        self.bn = nn.BatchNorm2d(dim)
        self.act = nn.ReLU(inplace=True)
        
    def forward(self, x):

        identity = x
        

        feat_cd = self.conv_cd(x)
        feat_hd = self.conv_hd(x)
        feat_vd = self.conv_vd(x)
        feat_ad = self.conv_ad(x)
        feat_std = self.conv_std(x)
        

        se_weights = self.se(x)  # [B, 5, 1, 1]
        

        w_cd = se_weights[:, 0:1, :, :]
        w_hd = se_weights[:, 1:2, :, :]
        w_vd = se_weights[:, 2:3, :, :]
        w_ad = se_weights[:, 3:4, :, :]
        w_std = se_weights[:, 4:5, :, :]

        fused = w_cd * feat_cd + w_hd * feat_hd + w_vd * feat_vd + w_ad * feat_ad + w_std * feat_std
        

        output = fused + identity

        output = self.bn(output)
        output = self.act(output)
        
        return output