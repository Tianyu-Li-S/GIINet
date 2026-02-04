class Detect_LSCD(nn.Module):
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, hidc=256, ch=()):
        """
        Args:
            nc: 类别数
            hidc: 隐藏层通道数
            ch: 输入通道列表（来自多模态融合的特征）
        """
        super().__init__()
        self.nc = nc
        self.nl = len(ch)  # 检测层数
        self.reg_max = 16  # DFL通道数
        self.no = nc + self.reg_max * 4  # 每个锚点的输出数
        self.stride = torch.zeros(self.nl)
        
        # ========== 核心设计：极简高效 ==========
        
        # 1. 特征适配卷积 - 针对不同尺度的融合特征
        self.adapt_conv = nn.ModuleList(
            nn.Sequential(
                Conv_GN(x, hidc, 1),  # 1x1卷积统一通道
                Conv_GN(hidc, hidc, 3),  # 3x3卷积提取特征
            ) for x in ch
        )
        
        # 2. 轻量级特征增强 - 极简设计
        self.light_enhance = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(hidc, hidc // 2, 3, padding=1, groups=hidc // 2),  # 分组卷积
                nn.BatchNorm2d(hidc // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidc // 2, hidc, 1),  # 恢复通道
            ) for _ in ch
        )
        
        # 3. 分离的回归和分类头 - 保持原设计
        self.reg_head = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(hidc, hidc // 2, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidc // 2, 4 * self.reg_max, 1)
            ) for _ in ch
        )
        
        self.cls_head = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(hidc, hidc // 2, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidc // 2, self.nc, 1)
            ) for _ in ch
        )
        
        # 4. 尺度调整
        self.scale = nn.ModuleList(Scale(1.0) for _ in ch)
        
        # 5. DFL
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        
        # 初始化偏置
        self._init_bias()

    def _init_bias(self):
        """初始化偏置"""
        for i in range(self.nl):
            self.reg_head[i][-1].bias.data[:] = 1.0  # 回归头偏置
            self.cls_head[i][-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / 16) ** 2)  # 分类头偏置

    def forward(self, x):
        """前向传播 - 保持原始输出格式"""
        outputs = []
        
        for i in range(self.nl):
            # 1. 特征适配
            feat = self.adapt_conv[i](x[i])
            
            # 2. 轻量增强
            feat = feat + self.light_enhance[i](feat) * 0.1  # 小权重残差
            
            # 3. 分离回归和分类
            reg = self.reg_head[i](feat)
            cls = self.cls_head[i](feat)
            
            # 4. 尺度调整和拼接
            reg_scaled = self.scale[i](reg)
            output = torch.cat((reg_scaled, cls), 1)
            outputs.append(output)
        
        if self.training:
            return outputs
        
        # ========== 推理路径 ==========
        shape = outputs[0].shape
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in outputs], 2)
        
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(outputs, self.stride, 0.5))
            self.shape = shape
        
        # 分离回归和分类结果
        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        
        # 解码边界框
        dbox = self.decode_bboxes(box)
        
        if self.export and self.format in ("tflite", "edgetpu"):
            img_h = shape[2]
            img_w = shape[3]
            img_size = torch.tensor([img_w, img_h, img_w, img_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * img_size)
            dbox = dist2bbox(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2], xywh=True, dim=1)
        
        # 拼接最终结果
        y = torch.cat((dbox, cls.sigmoid()), 1)
        
        return y if self.export else (y, outputs)

    def decode_bboxes(self, bboxes):

        return dist2bbox(self.dfl(bboxes), self.anchors.unsqueeze(0), xywh=True, dim=1) * self.strides
