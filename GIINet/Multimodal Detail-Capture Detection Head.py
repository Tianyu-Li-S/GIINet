class Detect_LSCD(nn.Module):
    """YOLOv8 Detect head with Lightweight Shared Convolutional Detection.

    Key features:
    - Shared convolutional layers across detection heads to reduce parameters
    - GroupNorm instead of BatchNorm for better performance
    - Learnable scale parameters for each detection layer
    - Depthwise separable convolution for efficiency

    Args:
        nc: Number of classes
        hidc: Hidden channels for intermediate layers
        ch: Input channels from backbone/neck for each detection layer
    """

    dynamic = False  # force grid reconstruction
    export = False  # export mode
    shape = None
    anchors = torch.empty(0)  # init
    strides = torch.empty(0)  # init

    def __init__(self, nc=80, hidc=256, ch=()):
        """Initialize LSCD detection layer with specified number of classes and channels."""
        super().__init__()
        self.nc = nc  # number of classes
        self.nl = len(ch)  # number of detection layers
        self.reg_max = 16  # DFL channels
        self.no = nc + self.reg_max * 4  # number of outputs per anchor
        self.stride = torch.zeros(self.nl)  # strides computed during build

        # Per-layer input convolution
        self.conv = nn.ModuleList(nn.Sequential(Conv_GN(x, hidc, 3)) for x in ch)

        # Shared convolution across all layers (key innovation for parameter reduction)
        self.share_conv = nn.Sequential(
            Conv_GN_Enhanced(hidc, hidc, 3, g=hidc),  # Depthwise separable conv
            Conv_GN_Enhanced(hidc, hidc, 1)
        )

        # Output heads
        self.cv2 = nn.Conv2d(hidc, 4 * self.reg_max, 1)  # bbox prediction
        self.cv3 = nn.Conv2d(hidc, self.nc, 1)  # class prediction

        # Learnable scale for each detection layer
        self.scale = nn.ModuleList(Scale(1.0) for x in ch)
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        for i in range(self.nl):
            x[i] = self.conv[i](x[i])
            x[i] = self.share_conv(x[i])
            x[i] = torch.cat((self.scale[i](self.cv2(x[i])), self.cv3(x[i])), 1)

        if self.training:  # Training path
            return x

        # Inference path
        shape = x[0].shape  # BCHW
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        if self.export and self.format in ("saved_model", "pb", "tflite", "edgetpu", "tfjs"):
            box = x_cat[:, : self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4 :]
        else:
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        dbox = self.decode_bboxes(box)

        if self.export and self.format in ("tflite", "edgetpu"):
            # Precompute normalization factor to increase numerical stability
            img_h = shape[2]
            img_w = shape[3]
            img_size = torch.tensor([img_w, img_h, img_w, img_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * img_size)
            dbox = dist2bbox(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2], xywh=True, dim=1)

        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # Detect() module
        m.cv2.bias.data[:] = 1.0  # box
        m.cv3.bias.data[: m.nc] = math.log(5 / m.nc / (640 / 16) ** 2)  # cls

    def decode_bboxes(self, bboxes):
        """Decode bounding boxes."""
        return dist2bbox(self.dfl(bboxes), self.anchors.unsqueeze(0), xywh=True, dim=1) * self.strides

class Conv_GN_Enhanced(nn.Module):
    """增强的卷积层，结合GroupNorm和通道注意力"""
    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k//2, groups=g, bias=False)
        self.gn = nn.GroupNorm(min(32, c2), c2)  # 最多32组
        self.act = nn.SiLU() if act else nn.Identity()
        
        # 轻量通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, max(c2 // 16, 4), 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(max(c2 // 16, 4), c2, 1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.conv(x)
        x = self.gn(x)
        ca = self.channel_attention(x)
        x = x * ca
        return self.act(x)


class MultiScaleFeatureFusion(nn.Module):
    """多尺度特征融合模块，用于检测头"""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.channels = channels
        
        # 空间金字塔池化快速版
        self.sppf = nn.Sequential(
            Conv(channels, channels, 3),
            Conv(channels, channels, 3),
            Conv(channels, channels, 1)
        )
        
        # 跨尺度特征融合
        self.cross_scale_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.GroupNorm(min(32, channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(min(32, channels), channels),
            nn.SiLU()
        )
        
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, 1, 3, padding=1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x_list):
        """
        Args:
            x_list: 三个不同尺度的特征图 [P3, P4, P5]
        Returns:
            融合后的特征图列表
        """
        outputs = []
        
        for i, x in enumerate(x_list):
            # 每个尺度单独处理
            feat = self.sppf(x)
            
            # 如果是中间尺度(P4)，融合相邻尺度信息
            if i == 1 and len(x_list) == 3:  # P4层
                # 上采样P5和下采样P3特征
                p5_up = F.interpolate(x_list[2], size=x.shape[-2:], mode='bilinear', align_corners=False)
                p3_down = F.interpolate(x_list[0], size=x.shape[-2:], mode='bilinear', align_corners=False)
                
                # 融合
                fused = self.cross_scale_fusion(torch.cat([feat, p5_up], dim=1))
                fused = fused + p3_down  # 残差连接
                feat = feat + 0.5 * fused  # 加权融合
            
            # 空间注意力
            spatial_att = self.spatial_attention(feat)
            feat = feat * spatial_att
            
            outputs.append(feat)
        
        return outputs


class Scale(nn.Module):
    """可学习的尺度参数"""
    def __init__(self, init_value=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(init_value))
    
    def forward(self, x):
        return x * self.scale
