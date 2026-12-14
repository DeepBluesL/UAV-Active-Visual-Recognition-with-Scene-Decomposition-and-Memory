"""Exact checkpoints, input adapters and a shared target classifier training recipe."""
from .. import fit  # sets cuBLAS configuration before CUDA initialization
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from torchvision import models
import timm

from .common import CHECKPOINTS, checkpoint, side, require
from demo.classifier import MEAN, STD


def setup():
    fit.configure()
    fit.MEAN,fit.STD = (torch.as_tensor(x,device='cuda').unsqueeze(0) for x in (MEAN,STD))
    return dict(torch=str(torch.__version__),torchvision=str(torchvision.__version__),
                timm=str(timm.__version__),numpy=str(np.__version__),device=torch.cuda.get_device_name())


def vit_small(state,size):
    """Non-register DINOv2. Reproduce Meta's +0.1 scale-factor bicubic interpolation."""
    grid = size//14
    require(grid*14==size and state['pos_embed'].shape==(1,1370,384),'Wrong patch grid')
    pos = state['pos_embed']
    scale = (grid+.1)/37
    patch = F.interpolate(pos[:,1:].transpose(1,2).reshape(1,384,37,37),
                          scale_factor=(scale,scale),mode='bicubic',antialias=False)
    require(patch.shape[-2:]==(grid,grid),'Position interpolation mismatch')
    state = dict(state)
    state['pos_embed'] = torch.cat([pos[:,:1],patch.flatten(2).transpose(1,2)],1)
    state.pop('mask_token')  # input pixels are masked directly, with all tokens present
    net = timm.create_model('vit_small_patch14_dinov2',img_size=size,num_classes=0,
                            pretrained=False)
    net.load_state_dict(state,strict=True)
    require(net.global_pool=='token' and net.norm.eps==1.e-6,'Unexpected CLS readout')
    return net


def encoder(name,scale):
    weights = torch.load(checkpoint(name),map_location='cpu',weights_only=True)
    size = side(name,scale)
    if name=='dino':
        net = vit_small(weights,size)
    else:
        net = {'convnext':models.convnext_tiny,'swin':models.swin_t,
               'r50v2':models.resnet50}[name](weights=None)
        net.load_state_dict(weights,strict=True)
        if name=='convnext':
            net.classifier[-1] = nn.Identity()
        elif name=='swin':
            net.head = nn.Identity()
        else:
            net.fc = nn.Identity()
    if size!=128:
        net = nn.Sequential(nn.Upsample(size=(size,size),mode='bicubic',align_corners=False),net)
    return net.to('cuda',memory_format=torch.channels_last).eval()


def classifier(name,seed):
    net = encoder(name,'native')
    torch.manual_seed(seed)
    head = nn.Linear(CHECKPOINTS[name][2],5).cuda()
    return nn.Sequential(net,head)


@torch.inference_mode()
def profile(net):
    """An already normalized crop through the input adapter and embedding, excluding I/O."""
    x = torch.zeros(1,3,128,128,device='cuda').contiguous(memory_format=torch.channels_last)
    for _ in range(25):
        F.normalize(net(x),dim=1)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(100):
        start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        F.normalize(net(x),dim=1)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return dict(n=len(times),p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),
                extra_mib=(torch.cuda.max_memory_allocated()-before)/2**20,
                parameter_mib=sum(p.numel()*p.element_size() for p in net.parameters())/2**20,
                parameters=sum(p.numel() for p in net.parameters()))
