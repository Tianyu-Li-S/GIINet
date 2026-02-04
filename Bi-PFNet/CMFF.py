class BottleneckFusionConv(nn.Module):

    
    def __init__(self, c1: int, c2: int, k: int = 3, expansion: float = 0.5):

        super().__init__()
        

        hidden_dim = int(c1 * expansion)
        

        self.conv1 = nn.Conv2d(c1, hidden_dim, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.act1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, k, padding=k//2, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.act2 = nn.ReLU(inplace=True)
        
        self.conv3 = nn.Conv2d(hidden_dim, c2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)

        self.shortcut = nn.Conv2d(c1, c2, 1, bias=False) if c1 != c2 else nn.Identity()
        
        self.final_act = nn.ReLU(inplace=True)
    
    def forward(self, x):
        identity = x
        

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act2(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        

        identity = self.shortcut(identity)

        out = out + identity
        out = self.final_act(out)
        
        return out
