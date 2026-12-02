import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import *

class simple_context(nn.Module):
    """
    简单上下文模块
    功能：通过不同膨胀率的卷积捕获多尺度上下文信息
    原理：使用ASPP (Atrous Spatial Pyramid Pooling) 的简化版本
    应用：增强特征的感受野，获取更丰富的上下文信息
    """
    def __init__(self, in_channel, out_channel):
        super(simple_context, self).__init__()
        # 多分支膨胀卷积，捕获不同尺度的上下文
        self.branch0 = conv(in_channel, out_channel, 1)           # 1x1卷积，保持局部信息
        self.branch1 = conv(in_channel, out_channel, 3, dilation=3)  # 膨胀率3，中等感受野
        self.branch2 = conv(in_channel, out_channel, 3, dilation=5)  # 膨胀率5，较大感受野
        self.branch3 = conv(in_channel, out_channel, 3, dilation=7)  # 膨胀率7，最大感受野

        # 特征融合和残差连接
        self.conv_cat = conv(4 * out_channel, out_channel, 3, relu=True)  # 融合四个分支
        self.conv_res = conv(in_channel, out_channel, 1)  # 残差连接的通道调整

    def forward(self, x):
        """
        前向传播：多尺度特征提取和融合
        """
        # 四个分支并行处理，获取不同尺度的特征
        x0 = self.branch0(x)  # 局部特征
        x1 = self.branch1(x)  # 中等尺度特征
        x2 = self.branch2(x)  # 较大尺度特征
        x3 = self.branch3(x)  # 最大尺度特征

        # 特征拼接和融合
        x_cat = torch.cat([x0, x1, x2, x3], dim=1)
        x_cat = self.conv_cat(x_cat)

        # 残差连接：融合特征 + 原始特征
        x_cat = x_cat + self.conv_res(x)
        return x_cat

class RFB_kernel(nn.Module):
    """
    感受野块核心模块 (Receptive Field Block Kernel)
    功能：通过分离卷积和膨胀卷积增强感受野
    原理：
    1. 1x1卷积降维
    2. 分离的1xN和Nx1卷积
    3. 膨胀卷积扩大感受野
    """
    def __init__(self, in_channel, out_channel, receptive_size=3):
        super(RFB_kernel, self).__init__()
        self.conv0 = conv(in_channel, out_channel, 1)  # 通道调整
        # 分离卷积：先1xN再Nx1，减少参数量
        self.conv1 = conv(out_channel, out_channel, kernel_size=(1, receptive_size))
        self.conv2 = conv(out_channel, out_channel, kernel_size=(receptive_size, 1))
        # 膨胀卷积：扩大感受野
        self.conv3 = conv(out_channel, out_channel, 3, dilation=receptive_size)

    def forward(self, x):
        """
        前向传播：分离卷积 + 膨胀卷积
        """
        x = self.conv0(x)  # 通道调整
        x = self.conv1(x)  # 1xN卷积
        x = self.conv2(x)  # Nx1卷积
        x = self.conv3(x)  # 膨胀卷积
        return x

class RFB(nn.Module):
    """
    感受野块 (Receptive Field Block)
    功能：多分支感受野增强模块
    特点：结合不同尺寸的RFB_kernel，获取多尺度感受野
    """
    def __init__(self, in_channel, out_channel):
        super(RFB, self).__init__()
        self.relu = nn.ReLU(True)

        # 多分支感受野处理
        self.branch0 = conv(in_channel, out_channel, 1)  # 基础分支
        self.branch1 = RFB_kernel(in_channel, out_channel, 3)  # 小感受野
        self.branch2 = RFB_kernel(in_channel, out_channel, 5)  # 中感受野
        self.branch3 = RFB_kernel(in_channel, out_channel, 7)  # 大感受野

        # 特征融合
        self.conv_cat = conv(4 * out_channel, out_channel, 3)
        self.conv_res = conv(in_channel, out_channel, 1)  # 残差连接

    def forward(self, x):
        """
        前向传播：多尺度感受野特征提取
        """
        # 四个分支并行处理
        x0 = self.branch0(x)  # 基础特征
        x1 = self.branch1(x)  # 小尺度感受野特征
        x2 = self.branch2(x)  # 中尺度感受野特征
        x3 = self.branch3(x)  # 大尺度感受野特征

        # 特征融合和残差连接
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))
        x = self.relu(x_cat + self.conv_res(x))

        return x

class PAA_kernel(nn.Module):
    """
    并行轴向注意力核心模块 (Parallel Axial Attention Kernel)
    功能：结合分离卷积、膨胀卷积和轴向自注意力机制
    创新：在RFB_kernel基础上增加了并行的水平和垂直方向注意力
    """
    def __init__(self, in_channel, out_channel, receptive_size=3):
        super(PAA_kernel, self).__init__()
        # 基础卷积层
        self.conv0 = conv(in_channel, out_channel, 1)
        self.conv1 = conv(out_channel, out_channel, kernel_size=(1, receptive_size))
        self.conv2 = conv(out_channel, out_channel, kernel_size=(receptive_size, 1))
        self.conv3 = conv(out_channel, out_channel, 3, dilation=receptive_size)
        
        # 空间注意力机制
        self.Hattn = self_attn(out_channel, mode='h')  # 水平方向注意力
        self.Wattn = self_attn(out_channel, mode='w')  # 垂直方向注意力

    def forward(self, x):
        """
        前向传播：分离卷积 + 空间注意力 + 膨胀卷积
        """
        x = self.conv0(x)  # 通道调整
        x = self.conv1(x)  # 1xN卷积
        x = self.conv2(x)  # Nx1卷积

        # 空间注意力增强
        Hx = self.Hattn(x)  # 水平注意力
        Wx = self.Wattn(x)  # 垂直注意力

        # 膨胀卷积处理注意力增强后的特征
        x = self.conv3(Hx + Wx)
        return x

class PAA_e(nn.Module):
    """
    增强版并行轴向注意力聚合模块 (Parallel Axial Attention - Enhanced)
    功能：UACANet中使用的核心上下文聚合模块
    特点：
    1. 多分支PAA_kernel处理不同尺度
    2. 结合并行轴向注意力机制（水平+垂直方向）
    3. 残差连接保持信息流
    
    应用：在UACANet的context2, context3, context4中使用
    """
    def __init__(self, in_channel, out_channel):
        super(PAA_e, self).__init__()
        self.relu = nn.ReLU(True)

        # 多分支并行轴向注意力聚合
        self.branch0 = conv(in_channel, out_channel, 1)  # 基础分支
        self.branch1 = PAA_kernel(in_channel, out_channel, 3)  # 小尺度PAA
        self.branch2 = PAA_kernel(in_channel, out_channel, 5)  # 中尺度PAA
        self.branch3 = PAA_kernel(in_channel, out_channel, 7)  # 大尺度PAA

        # 特征融合网络
        self.conv_cat = conv(4 * out_channel, out_channel, 3)  # 融合四个分支
        self.conv_res = conv(in_channel, out_channel, 1)       # 残差连接

    def forward(self, x):
        """
        前向传播：多尺度并行轴向注意力聚合
        
        处理流程：
        1. 四个分支并行处理，获取不同尺度的注意力增强特征
        2. 特征拼接和融合
        3. 残差连接保持原始信息
        """
        # 多分支并行处理
        x0 = self.branch0(x)  # 基础特征
        x1 = self.branch1(x)  # 小尺度注意力特征
        x2 = self.branch2(x)  # 中尺度注意力特征
        x3 = self.branch3(x)  # 大尺度注意力特征

        # 特征融合和输出
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))
        x = self.relu(x_cat + self.conv_res(x))  # 残差连接

        return x
