"""CFNONet model-only excerpt from LithoBench cfnoilt.py, commit 9c74e82.

MIT License

Copyright (c) 2023 Su Zheng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

def conv2d(chIn, chOut, kernel_size, stride, padding, bias=True, norm=True, relu=False):
    layers = []
    layers.append(nn.Conv2d(chIn, chOut, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias))
    if norm:
        layers.append(nn.BatchNorm2d(chOut, affine=bias))
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def deconv2d(chIn, chOut, kernel_size, stride, padding, output_padding, bias=True, norm=True, relu=False):
    layers = []
    layers.append(nn.ConvTranspose2d(chIn, chOut, kernel_size=kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias))
    if norm:
        layers.append(nn.BatchNorm2d(chOut, affine=bias))
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def sepconv2d(chIn, chOut, kernel_size, stride, padding, bias=True, norm=True, relu=False):
    layers = []
    layers.append(nn.Conv2d(chIn, chOut, groups=chIn, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias))
    if norm:
        layers.append(nn.BatchNorm2d(chOut, affine=bias))
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def repeat2d(n, chIn, chOut, kernel_size, stride, padding, bias=True, norm=True, relu=False):
    layers = []
    for idx in range(n):
        layers.append(nn.Conv2d(chIn if idx == 0 else chOut, chOut, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(chOut, affine=bias))
        if relu:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def split(x, size=16):
    return rearrange(x, 'b c (h s1) (w s2) -> b (h w) (s1 s2 c)', s1=size, s2=size)


def apply_complex(fr, fi, input):
    return torch.complex(fr(input.real)-fi(input.imag), fr(input.imag)+fi(input.real))


class ComplexLinear(nn.Module):

    def __init__(self, in_features, out_features):
        super(ComplexLinear, self).__init__()
        self.fc_r = nn.Linear(in_features, out_features)
        self.fc_i = nn.Linear(in_features, out_features)

    def forward(self, input):
        return apply_complex(self.fc_r, self.fc_i, input)


class CFNO(nn.Module):
    def __init__(self, c=1, d=16, k=16, s=1, size=(128, 128)):
        super().__init__()
        self.c = c
        self.d = d
        self.k = k
        self.s = s
        self.size = size
        self.fc = ComplexLinear(self.c*(self.k**2), self.d)
        self.conv = sepconv2d(self.d, self.d, kernel_size=2*self.s+1, stride=1, padding="same", relu=False)

    def forward(self, x):
        batchsize = x.shape[0]
        c = x.shape[1]
        h = x.shape[2]//self.k
        w = x.shape[3]//self.k
        patches = split(x, self.k)
        patches = patches.view(-1, self.c*(self.k**2))
        fft = torch.fft.fft(patches, dim=-1)
        fc = self.fc(fft)
        ifft = torch.fft.ifft(fc).real
        ifft = rearrange(ifft, '(b h w) d -> b d h w', h=h, w=w)
        conved = self.conv(ifft)
        return F.interpolate(conved, size=self.size)


class CFNONet(nn.Module):
    def __init__(self):
        super().__init__()

        self.cfno0 = CFNO(c=1, d=16, k=16, s=1)
        self.cfno1 = CFNO(c=1, d=32, k=32, s=1)
        self.cfno2 = CFNO(c=1, d=64, k=64, s=1)

        self.conv0a = conv2d(1, 32, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv0b = repeat2d(2, 32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv1a = conv2d(32, 64, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv1b = repeat2d(2, 64, 64, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv2a = conv2d(64, 128, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv2b = repeat2d(2, 128, 128, kernel_size=3, stride=1, padding=1, relu=True)
        self.branch = nn.Sequential(self.conv0a, self.conv0b, self.conv1a, self.conv1b, self.conv2a, self.conv2b)

        self.deconv0a = deconv2d(16+32+64+128, 128, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True)
        self.deconv0b = repeat2d(2, 128, 128, kernel_size=3, stride=1, padding=1, relu=True)
        self.deconv1a = deconv2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True)
        self.deconv1b = repeat2d(2, 64, 64, kernel_size=3, stride=1, padding=1, relu=True)
        self.deconv2a = deconv2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True)
        self.deconv2b = repeat2d(2, 32, 32, kernel_size=3, stride=1, padding=1, relu=True)

        self.conv3 = conv2d(32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv4 = conv2d(32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv5 = conv2d(32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv6 = conv2d(32, 1,  kernel_size=3, stride=1, padding=1, norm=False, relu=False)

        self.sigmoid = nn.Sigmoid()

        self.tail = nn.Sequential(self.deconv0a, self.deconv0b, self.deconv1a, self.deconv1b, self.deconv2a, self.deconv2b,
                                  self.conv3, self.conv4, self.conv5, self.conv6, self.sigmoid)

    def forward(self, x):

        br0 = self.cfno0(x)
        br1 = self.cfno1(x)
        br2 = self.cfno2(x)
        br3 = self.branch(x)

        feat = torch.cat([br0, br1, br2, br3], dim=1)
        result = self.tail(feat)

        return result
