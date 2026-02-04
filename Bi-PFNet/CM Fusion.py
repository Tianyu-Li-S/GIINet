class C3k2_AdditiveBlock_CGLU_MM(nn.Module):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            C3k_AdditiveBlock_CGLU_MM(self.c, self.c, 2, shortcut, g) if c3k
            else AdditiveBlock_CGLU_MM(self.c)
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    
class C3k_AdditiveBlock_CGLU_MM(C3k):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e, k)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(AdditiveBlock_CGLU_MM(c_) for _ in range(n)))

class AdditiveBlock_CGLU_MM(nn.Module):

    def __init__(self, dim, mlp_ratio=4, attn_bias=False, drop=0, drop_path=0, 
                 act_layer=nn.GELU, norm_layer=nn.BatchNorm2d, depth_enhance=True):
        super().__init__()
        self.dim = dim
        self.depth_enhance = depth_enhance
        

        self.local_perception = LocalIntegration(dim, ratio=1, act_layer=act_layer, norm_layer=norm_layer)

        self.cross_modal_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid()
        )
        
        self.norm1 = norm_layer(dim)
        

        self.attn = MultiModalAdditiveTokenMixer(
            dim, attn_bias=attn_bias, proj_drop=drop, depth_enhance=depth_enhance
        )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        

        self.mlp = ConvolutionalGLU(dim)
        

        if depth_enhance:
            self.depth_attention = DepthAwareAttention(dim)
        
    def forward(self, x, depth_feat=None):


        x_local = self.local_perception(x)
        

        if depth_feat is not None and x.shape == depth_feat.shape:

            gate_input = torch.cat([x, depth_feat], dim=1)
            gate_weights = self.cross_modal_gate(gate_input)

            fused_feat = x * gate_weights + depth_feat * (1 - gate_weights)
            x = x + fused_feat
        else:
            x = x + x_local

        x = x + self.drop_path(self.attn(self.norm1(x), depth_feat))
        

        if self.depth_enhance and depth_feat is not None:
            x = self.depth_attention(x, depth_feat)
        

        x = x + self.drop_path(self.mlp(self.norm2(x)))
        
        return x