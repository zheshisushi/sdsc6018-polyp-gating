import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .layers import *


class reverse_attention(nn.Module):
    """
    反向注意力模块
    功能：通过反向掩码突出背景区域，抑制已检测到的前景
    原理：使用 (1 - sigmoid(map)) 作为注意力权重，关注非目标区域
    应用：帮助模型发现被遗漏的目标区域
    """
    def __init__(self, in_channel, channel, depth=3, kernel_size=3):
        super(reverse_attention, self).__init__()
        self.conv_in = conv(in_channel, channel, 1)  # 输入通道调整
        # 多层卷积处理
        self.conv_mid = nn.ModuleList()
        for i in range(depth):
            self.conv_mid.append(conv(channel, channel, kernel_size))
        self.conv_out = conv(channel, 1, 3 if kernel_size == 3 else 1)  # 输出预测图

    def forward(self, x, map):
        """
        前向传播
        参数：
            x: 输入特征图
            map: 当前预测图
        返回：
            x: 处理后的特征
            out: 更新后的预测图
        """
        # 将预测图调整到与特征图相同尺寸
        map = F.interpolate(map, size=x.shape[-2:], mode='bilinear', align_corners=False)
        # 反向注意力：关注非目标区域
        rmap = -1 * (torch.sigmoid(map)) + 1
        
        # 应用反向注意力权重
        x = rmap.expand(-1, x.shape[1], -1, -1).mul(x)
        x = self.conv_in(x)
        # 多层特征处理
        for conv_mid in self.conv_mid:
            x = F.relu(conv_mid(x))
        out = self.conv_out(x)
        # 残差连接：新预测 + 原预测
        out = out + map

        return x, out

class simple_attention(nn.Module):
    """
    简单注意力模块
    功能：使用当前预测图作为注意力权重，增强目标区域特征
    原理：sigmoid(map) 作为注意力权重，突出高置信度区域
    """
    def __init__(self, in_channel, channel, depth=3, kernel_size=3):
        super(simple_attention, self).__init__()
        self.conv_in = conv(in_channel, channel, 1)
        self.conv_mid = nn.ModuleList()
        for i in range(depth):
            self.conv_mid.append(conv(channel, channel, kernel_size))
        self.conv_out = conv(channel, 1, 1)

    def forward(self, x, map):
        """
        前向传播：使用预测图引导特征增强
        """
        map = F.interpolate(map, size=x.shape[-2:], mode='bilinear', align_corners=False)
        # 正向注意力：关注目标区域
        amap = torch.sigmoid(map)
        
        # 应用注意力权重
        x = amap.expand(-1, x.shape[1], -1, -1).mul(x)
        x = self.conv_in(x)
        for conv_mid in self.conv_mid:
            x = F.relu(conv_mid(x))
        out = self.conv_out(x)
        out = out + map

        return x, out

class CA(nn.Module):
    """
    上下文注意力模块 (Context Attention)
    功能：通过前景/背景上下文信息计算注意力权重
    原理：
    1. 根据预测图分离前景和背景区域
    2. 计算前景和背景的全局上下文向量
    3. 使用Query-Key-Value机制计算注意力
    """
    def __init__(self, in_channel, channel):
        super(CA, self).__init__()
        self.channel = channel

        # Query-Key-Value网络
        self.conv_query = nn.Sequential(conv(in_channel, channel, 3, relu=True),
                                        conv(channel, channel, 3, relu=True))
        self.conv_key = nn.Sequential(conv(in_channel, channel, 1, relu=True),
                                      conv(channel, channel, 1, relu=True))
        self.conv_value = nn.Sequential(conv(in_channel, channel, 1, relu=True),
                                        conv(channel, channel, 1, relu=True))

        # 输出处理网络
        self.conv_out1 = conv(channel, channel, 3, relu=True)
        self.conv_out2 = conv(in_channel + channel, channel, 3, relu=True)
        self.conv_out3 = conv(channel, channel, 3, relu=True)
        self.conv_out4 = conv(channel, 1, 1)

    def forward(self, x, map):
        """
        前向传播：基于前景/背景上下文的注意力计算
        """
        b, c, h, w = x.shape
        
        # 计算前景/背景概率
        map = F.interpolate(map, size=x.shape[-2:], mode='bilinear', align_corners=False)
        fg = torch.sigmoid(map)  # 前景概率
        
        # 将概率转换为前景/背景掩码
        p = fg - .5
        fg = torch.clip(p, 0, 1)  # 前景区域 (p > 0.5)
        bg = torch.clip(-p, 0, 1)  # 背景区域 (p < 0.5)

        prob = torch.cat([fg, bg], dim=1)  # 合并前景背景概率

        # 重塑特征和概率张量
        f = x.flatten(2).transpose(1, 2)  # [B, HW, C]
        prob = prob.view(b, 2, h * w)  # [B, 2, HW]
        
        # 计算上下文向量：加权平均特征
        context = torch.bmm(prob, f).permute(0, 2, 1).unsqueeze(3)  # [B, C, 2, 1]

        # 计算Query, Key, Value
        query = self.conv_query(x).view(b, self.channel, -1).permute(0, 2, 1)  # [B, HW, C]
        key = self.conv_key(context).view(b, self.channel, -1)  # [B, C, 2]
        value = self.conv_value(context).view(b, self.channel, -1).permute(0, 2, 1)  # [B, 2, C]

        # 计算注意力相似度
        sim = torch.bmm(query, key)  # [B, HW, 2]
        sim = (self.channel ** -.5) * sim  # 缩放
        sim = F.softmax(sim, dim=-1)  # 归一化

        # 计算精炼后的特征
        context = torch.bmm(sim, value).permute(0, 2, 1).contiguous().view(b, -1, h, w)
        context = self.conv_out1(context)

        # 特征融合和输出
        x = torch.cat([x, context], dim=1)
        x = self.conv_out2(x)
        x = self.conv_out3(x)
        out = self.conv_out4(x)
        out = out + map  # 残差连接
        return x, out

class UACA(nn.Module):
    """
    不确定性感知上下文注意力模块 (Uncertainty-Aware Context Attention)
    功能：UACANet的核心创新模块
    特点：
    1. 引入混淆区域(confusion area)概念
    2. 处理前景、背景、混淆三类区域
    3. 专门处理边界不清晰的不确定区域
    
    原理：
    - 前景区域：高置信度的目标区域
    - 背景区域：高置信度的非目标区域  
    - 混淆区域：置信度接近0.5的不确定区域
    """
    def __init__(self, in_channel, channel):
        super(UACA, self).__init__()
        self.channel = channel

        # Query-Key-Value网络架构
        self.conv_query = nn.Sequential(conv(in_channel, channel, 3, relu=True),
                                        conv(channel, channel, 3, relu=True))
        self.conv_key = nn.Sequential(conv(in_channel, channel, 1, relu=True),
                                      conv(channel, channel, 1, relu=True))
        self.conv_value = nn.Sequential(conv(in_channel, channel, 1, relu=True),
                                        conv(channel, channel, 1, relu=True))

        # 特征处理和输出网络
        self.conv_out1 = conv(channel, channel, 3, relu=True)
        self.conv_out2 = conv(in_channel + channel, channel, 3, relu=True)
        self.conv_out3 = conv(channel, channel, 3, relu=True)
        self.conv_out4 = conv(channel, 1, 1)

    def forward(self, x, map):
        """
        前向传播：不确定性感知的注意力计算
        
        核心创新：三类区域的概率计算
        - fg: 前景区域 (p > 0.5)
        - bg: 背景区域 (p < 0.5)  
        - cg: 混淆区域 (p ≈ 0.5)
        """
        b, c, h, w = x.shape
        
        # 计算类别概率
        map = F.interpolate(map, size=x.shape[-2:], mode='bilinear', align_corners=False)
        fg = torch.sigmoid(map)  # 前景概率
        
        # 关键创新：三类区域划分
        p = fg - .5  # 将概率中心化到0
        
        fg = torch.clip(p, 0, 1)      # 前景区域：p > 0
        bg = torch.clip(-p, 0, 1)     # 背景区域：p < 0
        cg = .5 - torch.abs(p)        # 混淆区域：|p| 接近0，即原概率接近0.5

        # 三类概率图
        prob = torch.cat([fg, bg, cg], dim=1)  # [B, 3, H, W]

        # 重塑张量用于矩阵运算
        f = x.flatten(2).transpose(1, 2)      # [B, HW, C]
        prob = prob.view(b, 3, h * w)  # [B, 3, HW]
        
        # 计算三类上下文向量
        context = torch.bmm(prob, f).permute(0, 2, 1).unsqueeze(3)  # [B, C, 3, 1]

        # Query-Key-Value注意力机制
        query = self.conv_query(x).view(b, self.channel, -1).permute(0, 2, 1)  # [B, HW, C]
        key = self.conv_key(context).view(b, self.channel, -1)  # [B, C, 3]
        value = self.conv_value(context).view(b, self.channel, -1).permute(0, 2, 1)  # [B, 3, C]

        # 计算注意力权重
        sim = torch.bmm(query, key)  # [B, HW, 3] - 每个像素对三类上下文的相似度
        sim = (self.channel ** -.5) * sim  # 缩放因子
        sim = F.softmax(sim, dim=-1)  # 归一化注意力权重

        # 计算精炼特征
        context = torch.bmm(sim, value).permute(0, 2, 1).contiguous().view(b, -1, h, w)
        context = self.conv_out1(context)

        # 特征融合和最终输出
        x = torch.cat([x, context], dim=1)  # 原特征 + 上下文特征
        x = self.conv_out2(x)
        x = self.conv_out3(x)
        out = self.conv_out4(x)
        out = out + map  # 残差连接
        return x, out