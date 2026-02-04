class Down(nn.Module):
    
    def __init__(self, c1: int, c2: int, k: int, s: int):
        super().__init__()
        
        self.rgb_enhance = nn.Sequential(
            Conv(c1, c1 // 4, 1),  
            nn.ReLU(inplace=True),
            Conv(c1 // 4, c1, 3, p=1), 
            LightweightAttention(c1)  
        )
        

        self.cv1 = GSConvE(c1, c2)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)
        

        self.fusion_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c2 // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2 // 4, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):

        enhanced_rgb = self.rgb_enhance(x)
        

        x_down = self.cv2(self.cv1(x))
        

        fusion_weight = self.fusion_gate(x_down)
        

        enhanced_down = self.cv2(self.cv1(enhanced_rgb))
        

        output = x_down * fusion_weight + enhanced_down * (1 - fusion_weight)
        
        return output