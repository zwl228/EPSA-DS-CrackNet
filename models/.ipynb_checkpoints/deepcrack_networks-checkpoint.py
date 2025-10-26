#DUC

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .AG import GridAttentionBlock2D
from .networks import get_norm_layer, init_net
from torchvision import models
from .FF import FF
#from .crackformer import Trans_EB

up_kwargs = {'mode': 'bilinear', 'align_corners': True}

class SEWeightModule(nn.Module):

    def __init__(self, channels, reduction=16):
        super(SEWeightModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels//reduction, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels//reduction, channels, kernel_size=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.avg_pool(x)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        weight = self.sigmoid(out)

        return weight
      
   
def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1, groups=1):
    """standard convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                     padding=padding, dilation=dilation, groups=groups, bias=False)

def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class PSAModule(nn.Module):

    def __init__(self, inplans, planes, conv_kernels=[3, 5, 7, 9], stride=1, conv_groups=[1, 4, 8, 16]):
        super(PSAModule, self).__init__()
        self.conv_1 = conv(inplans, planes//4, kernel_size=conv_kernels[0], padding=conv_kernels[0]//2,
                            stride=stride, groups=conv_groups[0])
        self.conv_2 = conv(inplans, planes//4, kernel_size=conv_kernels[1], padding=conv_kernels[1]//2,
                            stride=stride, groups=conv_groups[1])
        self.conv_3 = conv(inplans, planes//4, kernel_size=conv_kernels[2], padding=conv_kernels[2]//2,
                            stride=stride, groups=conv_groups[2])
        self.conv_4 = conv(inplans, planes//4, kernel_size=conv_kernels[3], padding=conv_kernels[3]//2,
                            stride=stride, groups=conv_groups[3])
        self.se = SEWeightModule(planes // 4)
        self.split_channel = planes // 4
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        batch_size = x.shape[0]
        x1 = self.conv_1(x)
        x2 = self.conv_2(x)
        x3 = self.conv_3(x)
        x4 = self.conv_4(x)

        feats = torch.cat((x1, x2, x3, x4), dim=1)
        feats = feats.view(batch_size, 4, self.split_channel, feats.shape[2], feats.shape[3])

        x1_se = self.se(x1)
        x2_se = self.se(x2)
        x3_se = self.se(x3)
        x4_se = self.se(x4)

        x_se = torch.cat((x1_se, x2_se, x3_se, x4_se), dim=1)
        attention_vectors = x_se.view(batch_size, 4, self.split_channel, 1, 1)
        attention_vectors = self.softmax(attention_vectors)
        feats_weight = feats * attention_vectors
        for i in range(4):
            x_se_weight_fp = feats_weight[:, i, :, :]
            if i == 0:
                out = x_se_weight_fp
            else:
                out = torch.cat((x_se_weight_fp, out), 1)

        return out


class EPSABlock(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, downsample=None, norm_layer=None, conv_kernels=[3, 5, 7, 9],
                 conv_groups=[1, 4, 8, 16]):
        super(EPSABlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = norm_layer(planes)
        self.conv2 = PSAModule(planes, planes, stride=stride, conv_kernels=conv_kernels, conv_groups=conv_groups)
        self.bn2 = norm_layer(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out

      
class DUC(nn.Module):
    def __init__(self, inplanes, planes, upscale_factor=2):
        super(DUC, self).__init__()
        self.relu = nn.ReLU()
        self.conv1 = nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, groups=in_channel)
        self.bn1 = nn.BatchNorm2d(inplanes)
        self.conv2 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=1, padding=0, groups=1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pixel_shuffle(x)
        return x
      
  
class DeepCrackNet(nn.Module):
    # def __init__(self, in_nc, num_classes, ngf, norm='batch'):
    def __init__(self, block, layers, num_classes=1,norm='batch', zero_init_residual=False):
        super(DeepCrackNet, self).__init__()
        norm_layer = get_norm_layer(norm_type=norm)

        self.inplanes = 64
        self.layer0 = nn.Sequential(*self._conv_block(3, 64, norm_layer, num_block=2))
        self.layer1 = self._make_layers(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layers(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layers(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layers(block, 512, layers[3], stride=2)
        #self.trans = Trans_EB(256, 256)        

        self.AG = GridAttentionBlock2D(in_channels=128, inter_channels=64, gating_channels=512, mode='concatenation',
                                       sub_sample_factor=(1, 1))

        self.side_conv1 = nn.Conv2d(64, num_classes, kernel_size=1, stride=1, bias=False)
        self.side_conv2 = nn.Conv2d(256, num_classes, kernel_size=1, stride=1, bias=False)
        self.side_conv3 = nn.Conv2d(512, num_classes, kernel_size=1, stride=1, bias=False)
        self.side_conv4 = nn.Conv2d(256, num_classes, kernel_size=1, stride=1, bias=False)
        self.side_conv5 = nn.Conv2d(256, num_classes, kernel_size=1, stride=1, bias=False)

        #self.fuse_conv = nn.Conv2d(num_classes * 3, num_classes, kernel_size=1, stride=1, bias=False)
        self.maxpool = nn.MaxPool2d(2, stride=2)
        self.ff = FF([128, 512, 1024], width=128, norm_layer=norm_layer, up_kwargs=up_kwargs)
        self.duc1 = DUC(128, 256, upscale_factor=2)
        self.duc2 = DUC(256, 512, upscale_factor=4)
        

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layers(self, block, planes, num_blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, num_blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def _conv_block(self, in_nc, out_nc, norm_layer, num_block=2, kernel_size=3,
        stride=1, padding=1, bias=False):
        conv = []
        for i in range(num_block):
            cur_in_nc = in_nc if i == 0 else out_nc
            conv += [nn.Conv2d(cur_in_nc, out_nc, kernel_size=kernel_size, stride=stride,
                               padding=padding, bias=bias),
                     norm_layer(out_nc),
                     nn.ReLU(True)]
        return conv

    def forward(self, x):
        h, w = x.size()[2:]

        conv1 = self.layer0(x)
        conv1_1 = self.maxpool(conv1)
        conv2 = self.layer1(conv1_1)
        conv3 = self.layer2(conv2)
        conv4 = self.layer3(conv3)
        conv5 = self.layer4(conv4)       
                
        #t = self.trans(out)
        #t = self.trans(t)
        #t = self.trans(t)

        side5=self.ff(conv2,conv4,conv5)
        side4, sigma = self.AG(conv2, conv4)
        
        side5 = self.duc1(side5)
        side4 = self.duc1(side4)
        side3 = self.duc2(conv3)
        side2 = self.duc1(conv2)
        
        side_output5 = self.side_conv5(side5)        
        side_output2 = self.side_conv2(side2)
        side_output3 = self.side_conv3(side3)
        side_output4 = self.side_conv4(side4)               
        side_output1 = self.side_conv1(conv1)

        # upsampling side output features
        #side_output2 = F.interpolate(side_output2, size=(h, w), mode='bilinear',align_corners=True)  # self.up2(side_output2)
        #side_output3 = F.interpolate(side_output3, size=(h, w), mode='bilinear',align_corners=True)  # self.up4(side_output3)
        #side_output4 = F.interpolate(side_output4, size=(h, w), mode='bilinear',align_corners=True)  # self.up8(side_output4)
        #side_output5 = F.interpolate(side_output5, size=(h, w), mode='bilinear',align_corners=True)  # self.up16(side_output5)

        # fused = self.fuse_conv(torch.cat([side_output1,
        #                                   side_output2,
        #                                   side_output3,
        #                                   ], dim=1))
        fused = side_output1+side_output2+side_output3+side_output4+side_output5
        return side_output1, side_output2, side_output3, side_output4, side_output5, fused



def define_deepcrack(in_nc,
                     num_classes,
                     ngf,
                     norm='batch',
                     init_type='xavier',
                     init_gain=0.02,
                     gpu_ids=[]):
    net =  DeepCrackNet(EPSABlock, [3, 4, 6, 3],num_classes,norm)
    return init_net(net, init_type, init_gain, gpu_ids)


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, logits=False, size_average=True):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits
        self.size_average = size_average
        self.criterion = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, inputs, targets):
        BCE_loss = self.criterion(inputs, targets)
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        if self.size_average:
            return F_loss.mean()
        else:
            return F_loss.sum()
