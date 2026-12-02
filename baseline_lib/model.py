"""Engineering baseline adapted from the supplied UACANet code; no ESAM."""
import torch
from torch import nn
from torch.nn import functional as F
from .backbones.Res2Net_v1b import res2net50_v1b_26w_4s
from .modules.context_module import PAA_e
from .modules.decoder_module import PAA_d
from .modules.attention_module import UACA


class Baseline(nn.Module):
    def __init__(self, variant="A"): 
        super().__init__()
        c = 32
        self.resnet = res2net50_v1b_26w_4s(pretrained=False, output_stride=32)
        self.context2, self.context3, self.context4 = PAA_e(512,c), PAA_e(1024,c), PAA_e(2048,c)
        self.decoder = PAA_d(c)
        self.attention2, self.attention3, self.attention4 = UACA(c*2,c), UACA(c*2,c), UACA(c*2,c)
        if variant not in ("A", "B", "C", "B2", "C2"):
            raise ValueError(variant)
        self.gates = nn.ModuleList([SpatialGate(c, variant[0]) for _ in range(1 if variant.endswith("2") else 3)]) if variant != "A" else nn.ModuleList()

    def forward(self, x):
        size = x.shape[-2:]
        r = self.resnet
        x = r.maxpool(r.relu(r.bn1(r.conv1(x))))
        x = r.layer1(x)
        x2 = r.layer2(x)
        x3 = r.layer3(x2)
        x4 = r.layer4(x3)
        x2, x3, x4 = self.context2(x2), self.context3(x3), self.context4(x4)
        if len(self.gates)==1:
            x2 = self.gates[0](x2)
        elif len(self.gates)==3:
            x2, x3, x4 = [g(v) for g,v in zip(self.gates,(x2,x3,x4))]
        up = lambda v, shape: F.interpolate(v,size=shape,mode='bilinear',align_corners=False)
        f5, a5 = self.decoder(x4,x3,x2)
        f4, a4 = self.attention4(torch.cat((x4,up(f5,x4.shape[-2:])),dim=1),a5)
        f3, a3 = self.attention3(torch.cat((x3,up(f4,x3.shape[-2:])),dim=1),a4)
        _, a2 = self.attention2(torch.cat((x2,up(f3,x2.shape[-2:])),dim=1),a3)
        return [up(a,size) for a in (a2,a3,a4,a5)]


def segmentation_loss(outputs, target):
    """Four-output mean: BCE plus spatial soft IoU, computed in float32."""
    losses=[]
    for logits in outputs:
        logits=logits.float()
        bce=F.binary_cross_entropy_with_logits(logits,target)
        prob=logits.sigmoid()
        inter=(prob*target).sum(dim=(1,2,3))
        union=(prob+target-prob*target).sum(dim=(1,2,3))
        losses.append(bce+(1-(inter+1)/(union+1)).mean())
    return torch.stack(losses).mean()


class SpatialGate(nn.Module):
    """Matched scalar spatial gates; only the fixed descriptor differs.

    B uses mean absolute feature magnitude; C uses mean Sobel magnitude.
    Both descriptors are normalized by their per-image spatial mean.
    Gate = 2*sigmoid(conv3x3(descriptor)); zero initialization is identity.
    """
    def __init__(self, channels, variant):
        super().__init__()
        self.variant = variant
        self.channels = channels
        self.projection = nn.Conv2d(1,1,3,padding=1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        k = torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/8
        self.register_buffer('sobel_x',k[None,None].repeat(channels,1,1,1))
        self.register_buffer('sobel_y',k.T[None,None].repeat(channels,1,1,1))

    def forward(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            z=x.float()
            if self.variant=='C':
                zpad=F.pad(z,(1,1,1,1),mode='replicate')
                gx=F.conv2d(zpad,self.sobel_x,groups=self.channels)
                gy=F.conv2d(zpad,self.sobel_y,groups=self.channels)
                descriptor=(gx.square()+gy.square()+1e-6).sqrt().mean(1,keepdim=True)
            else:
                descriptor=z.abs().mean(1,keepdim=True)
            descriptor=descriptor/(descriptor.mean((2,3),keepdim=True)+1e-6)
            weight=2*self.projection(descriptor).sigmoid()
        return x*weight.to(x.dtype)
