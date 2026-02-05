class CrossModalTransform(nn.Module):

    def __init__(self, c1, c2=None, *args, **kwargs):

        super(CrossModalTransform, self).__init__()
        
     
        if c2 is None:
            c2 = c1
        
    
        modality = 'rgb'
        if args:
       
            for arg in args:
                if isinstance(arg, str) and arg in ['rgb', 'dem']:
                    modality = arg
                    break
        
        self.modality = modality
        self.dim = c2
        
   
        self.base_transform = nn.Sequential(
            nn.Conv2d(c2, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c2, 1, bias=True)
        )
        
 
        if modality == 'rgb':

            self.modal_specific = nn.Sequential(
                nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=False),  
                nn.BatchNorm2d(c2),
                nn.SiLU(inplace=True)
            )
        else:  
            self.modal_specific = nn.Sequential(
                nn.Conv2d(c2, c2, 3, padding=1, bias=False),
                nn.BatchNorm2d(c2),
                nn.SiLU(inplace=True)
            )
            
            self.register_buffer('sobel_x', torch.tensor([
                [-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]
            ]).unsqueeze(0).unsqueeze(0).float())
            
            self.register_buffer('sobel_y', torch.tensor([
                [-1, -2, -1],
                [0, 0, 0],
                [1, 2, 1]
            ]).unsqueeze(0).unsqueeze(0).float())
        
 
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(c2 * 2, 2, 1, bias=False),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x):

        base_feat = self.base_transform(x)
        

        modal_feat = self.modal_specific(x)
        

        if self.modality == 'dem':
            grad_x = F.conv2d(x, self.sobel_x.repeat(x.size(1), 1, 1, 1), 
                            padding=1, groups=x.size(1))
            grad_y = F.conv2d(x, self.sobel_y.repeat(x.size(1), 1, 1, 1), 
                            padding=1, groups=x.size(1))
            grad_magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
            

            if grad_magnitude.shape[-2:] != modal_feat.shape[-2:]:
                grad_magnitude = F.interpolate(grad_magnitude, 
                                             size=modal_feat.shape[-2:], 
                                             mode='bilinear', 
                                             align_corners=False)
            

            modal_feat = modal_feat + 0.2 * grad_magnitude
        

        combined = torch.cat([base_feat, modal_feat], dim=1)
        gate_weights = self.fusion_gate(combined)
        
        w_base = gate_weights[:, 0:1]
        w_modal = gate_weights[:, 1:2]
        
        fused = w_base * base_feat + w_modal * modal_feat
        
        return fused