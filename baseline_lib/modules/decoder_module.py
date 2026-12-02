"""
解码器模块
功能：定义用于特征解码和上采样的各种解码器结构
包含：PPD渐进式解码器、简单解码器、PAA解码器等
应用：在UACANet等网络中将编码器提取的多尺度特征融合并解码为最终的分割结果
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import *

class PPD(nn.Module):
    """
    渐进式像素解码器 (Progressive Pixel Decoder)
    功能：通过渐进式的特征融合和上采样生成高质量的分割结果
    特点：
    - 多尺度特征的逐步融合
    - 使用乘法注意力机制增强特征
    - 渐进式上采样保持细节信息
    应用：作为UACANet的主要解码器，生成最终的分割掩码
    """
    def __init__(self, channel):
        """
        初始化PPD解码器
        参数：
            channel: 特征通道数
        """
        super(PPD, self).__init__()
        self.relu = nn.ReLU(True)

        # 双线性插值上采样函数
        self.upsample = lambda img, size: F.interpolate(img, size=size, mode='bilinear', align_corners=True)
        
        # 上采样卷积层：用于处理不同尺度的特征
        self.conv_upsample1 = conv(channel, channel, 3)  # 处理f1到f2尺度的特征
        self.conv_upsample2 = conv(channel, channel, 3)  # 处理f1到f3尺度的特征
        self.conv_upsample3 = conv(channel, channel, 3)  # 处理f2到f3尺度的特征
        self.conv_upsample4 = conv(channel, channel, 3)  # 额外的f1特征处理
        self.conv_upsample5 = conv(2 * channel, 2 * channel, 3)  # 处理融合后的特征

        # 特征拼接后的卷积层
        self.conv_concat2 = conv(2 * channel, 2 * channel, 3)  # 融合f1和f2特征
        self.conv_concat3 = conv(3 * channel, 3 * channel, 3)  # 融合所有特征
        
        # 最终输出层
        self.conv4 = conv(3 * channel, 3 * channel, 3)  # 特征精炼
        self.conv5 = conv(3 * channel, 1, 1, bn=False, bias=True)  # 生成单通道分割掩码

    def forward(self, f1, f2, f3):
        """
        前向传播：渐进式特征解码
        参数：
            f1: 高层特征（最小尺寸，语义信息丰富）
            f2: 中层特征（中等尺寸）
            f3: 低层特征（最大尺寸，细节信息丰富）
        返回：
            f3_2: 融合后的特征图
            out: 最终的分割预测结果
        """
        # 将高层特征上采样到不同尺度
        f1x2 = self.upsample(f1, f2.shape[-2:])  # f1上采样到f2尺寸
        f1x4 = self.upsample(f1, f3.shape[-2:])  # f1上采样到f3尺寸
        f2x2 = self.upsample(f2, f3.shape[-2:])  # f2上采样到f3尺寸

        # 第一阶段：使用乘法注意力融合特征
        f2_1 = self.conv_upsample1(f1x2) * f2  # f1指导f2特征增强
        f3_1 = self.conv_upsample2(f1x4) * self.conv_upsample3(f2x2) * f3  # 多尺度特征协同增强f3

        # 第二阶段：特征拼接和融合
        f1_2 = self.conv_upsample4(f1x2)  # 处理f1特征
        f2_2 = torch.cat([f2_1, f1_2], 1)  # 拼接增强后的f2和处理后的f1
        f2_2 = self.conv_concat2(f2_2)  # 融合f1和f2信息

        # 第三阶段：最终特征融合
        f2_2x2 = self.upsample(f2_2, f3.shape[-2:])  # 上采样到f3尺寸
        f2_2x2 = self.conv_upsample5(f2_2x2)  # 处理融合特征

        f3_2 = torch.cat([f3_1, f2_2x2], 1)  # 拼接所有处理后的特征
        f3_2 = self.conv_concat3(f3_2)  # 最终特征融合

        # 生成输出
        f3_2 = self.conv4(f3_2)  # 特征精炼
        out = self.conv5(f3_2)  # 生成分割掩码

        return f3_2, out

class simple_decoder(nn.Module):
    """
    简单解码器
    功能：通过直接特征拼接和卷积处理实现特征解码
    特点：结构简单，计算效率高，适合作为基线解码器
    应用：可替换其他复杂解码器，用于对比实验或轻量化模型
    注释：密集解码器，可以被其他解码器替换，如DSS、amulet等，在MSF之后使用
    """
    def __init__(self, channel):
        """
        初始化简单解码器
        参数：
            channel: 特征通道数
        """
        super(simple_decoder, self).__init__()
        # 特征处理卷积层序列
        self.conv1 = conv(channel * 3, channel, 3)  # 融合三个尺度的特征
        self.conv2 = conv(channel, channel, 3)      # 特征精炼层1
        self.conv3 = conv(channel, channel, 3)      # 特征精炼层2
        self.conv4 = conv(channel, channel, 3)      # 特征精炼层3
        self.conv5 = conv(channel, 1, 3, bn=False)  # 输出层，生成单通道掩码

        # 双线性插值上采样函数
        self.upsample = lambda img, size: F.interpolate(img, size=size, mode='bilinear', align_corners=True)
        
    def forward(self, f1, f2, f3):
        """
        前向传播：简单特征解码
        处理流程：
        1. 将所有特征上采样到相同尺寸
        2. 直接拼接特征
        3. 通过卷积序列处理融合特征
        参数：
            f1, f2, f3: 不同尺度的输入特征
        返回：
            f3: 处理后的特征图
            out: 分割预测结果
        """
        # 统一特征尺寸：都上采样到f3的尺寸
        f1 = self.upsample(f1, f3.shape[-2:])
        f2 = self.upsample(f2, f3.shape[-2:])
        
        # 直接拼接三个尺度的特征
        f3 = torch.cat([f1, f2, f3], dim=1)

        # 通过卷积序列处理融合特征
        f3 = self.conv1(f3)  # 降维并初步融合
        f3 = self.conv2(f3)  # 特征精炼
        f3 = self.conv3(f3)  # 进一步精炼
        f3 = self.conv4(f3)  # 最终精炼
        out = self.conv5(f3)  # 生成分割输出

        return f3, out

class PAA_d(nn.Module):
    """
    并行轴向注意力解码器 (Parallel Axial Attention Decoder)
    功能：结合并行轴向注意力机制的特征解码器
    特点：
    - 在简单解码器基础上增加轴向注意力
    - 分别计算水平和垂直方向的注意力
    - 增强空间特征表示能力
    应用：提供比简单解码器更强的特征表示能力，适用于复杂场景
    注释：密集解码器，可以被其他解码器替换，如DSS、amulet等，在MSF之后使用
    """
    def __init__(self, channel):
        """
        初始化PAA解码器
        参数：
            channel: 特征通道数
        """
        super(PAA_d, self).__init__()
        # 基础卷积层序列（与simple_decoder相同）
        self.conv1 = conv(channel * 3 ,channel, 3)  # 特征融合层
        self.conv2 = conv(channel, channel, 3)      # 注意力后处理层
        self.conv3 = conv(channel, channel, 3)      # 特征精炼层1
        self.conv4 = conv(channel, channel, 3)      # 特征精炼层2
        self.conv5 = conv(channel, 1, 3, bn=False)  # 输出层

        # 并行轴向注意力模块
        self.Hattn = self_attn(channel, mode='h')  # 水平方向注意力
        self.Wattn = self_attn(channel, mode='w')  # 垂直方向注意力

        # 双线性插值上采样函数
        self.upsample = lambda img, size: F.interpolate(img, size=size, mode='bilinear', align_corners=True)
        
    def forward(self, f1, f2, f3):
        """
        前向传播：并行轴向注意力解码
        处理流程：
        1. 特征上采样和拼接
        2. 初步特征融合
        3. 并行计算水平和垂直注意力
        4. 融合注意力结果并继续处理
        参数：
            f1, f2, f3: 不同尺度的输入特征
        返回：
            f3: 处理后的特征图
            out: 分割预测结果
        """
        # 统一特征尺寸并拼接
        f1 = self.upsample(f1, f3.shape[-2:])
        f2 = self.upsample(f2, f3.shape[-2:])
        f3 = torch.cat([f1, f2, f3], dim=1)
        f3 = self.conv1(f3)  # 初步特征融合

        # 并行轴向注意力处理
        Hf3 = self.Hattn(f3)  # 水平方向注意力增强
        Wf3 = self.Wattn(f3)  # 垂直方向注意力增强

        # 融合注意力结果并继续处理
        f3 = self.conv2(Hf3 + Wf3)  # 融合两个方向的注意力结果
        f3 = self.conv3(f3)  # 特征精炼
        f3 = self.conv4(f3)  # 进一步精炼
        out = self.conv5(f3)  # 生成最终输出

        return f3, out
