"""
网络层模块
功能：定义深度学习网络中常用的基础层和注意力机制
包含：卷积层、自注意力层等核心组件
应用：在UACANet等网络中作为基础构建块使用
"""

import torch
import torch.nn as nn

class conv(nn.Module):
    """
    自定义卷积层类
    功能：创建包含卷积、批归一化、激活函数的复合层
    特点：支持灵活的padding模式、膨胀卷积、分组卷积等
    应用：作为网络的基础卷积单元，简化网络构建
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, groups=1, padding='same', bias=False, bn=True, relu=False):
        """
        初始化卷积层
        参数：
            in_channels: 输入通道数
            out_channels: 输出通道数  
            kernel_size: 卷积核大小
            stride: 步长
            dilation: 膨胀率（用于膨胀卷积）
            groups: 分组数（用于分组卷积）
            padding: 填充模式（'same', 'valid'或具体数值）
            bias: 是否使用偏置
            bn: 是否使用批归一化
            relu: 是否使用ReLU激活
        """
        super(conv, self).__init__()
        # 确保kernel_size是元组格式
        if '__iter__' not in dir(kernel_size):
            kernel_size = (kernel_size, kernel_size)
        if '__iter__' not in dir(stride):
            stride = (stride, stride)
        if '__iter__' not in dir(dilation):
            dilation = (dilation, dilation)

        # 根据padding模式计算填充大小
        if padding == 'same':
            # 'same'模式：保持输出尺寸与输入相同
            width_pad_size = kernel_size[0] + (kernel_size[0] - 1) * (dilation[0] - 1)
            height_pad_size = kernel_size[1] + (kernel_size[1] - 1) * (dilation[1] - 1)
        elif padding == 'valid':
            # 'valid'模式：不进行填充
            width_pad_size = 0
            height_pad_size = 0
        else:
            # 自定义填充大小
            if '__iter__' in dir(padding):
                width_pad_size = padding[0] * 2
                height_pad_size = padding[1] * 2
            else:
                width_pad_size = padding * 2
                height_pad_size = padding * 2

        # 计算最终的填充参数
        width_pad_size = width_pad_size // 2 + (width_pad_size % 2 - 1)
        height_pad_size = height_pad_size // 2 + (height_pad_size % 2 - 1)
        pad_size = (width_pad_size, height_pad_size)
        
        # 创建卷积层
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, pad_size, dilation, groups, bias=bias)
        self.reset_parameters()

        # 可选的批归一化层
        if bn is True:
            self.bn = nn.BatchNorm2d(out_channels)
        else:
            self.bn = None
        
        # 可选的ReLU激活层
        if relu is True:
            self.relu = nn.ReLU(inplace=True)
        else:
            self.relu = None

    def forward(self, x):
        """
        前向传播
        功能：依次执行卷积、批归一化、激活操作
        """
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

    def reset_parameters(self):
        """
        参数初始化
        功能：使用Kaiming正态分布初始化卷积层权重
        """
        nn.init.kaiming_normal_(self.conv.weight)


class self_attn(nn.Module):
    """
    自注意力机制模块
    功能：实现轴向自注意力，可以沿着高度(h)或宽度(w)方向计算注意力
    原理：将2D特征图沿指定轴展开，计算Query-Key-Value注意力，然后重塑回原始形状
    应用：在PAA_kernel中用于增强空间特征表示
    """
    def __init__(self, in_channels, mode='hw'):
        """
        初始化自注意力模块
        参数：
            in_channels: 输入通道数
            mode: 注意力计算模式
                  'h': 水平方向注意力
                  'w': 垂直方向注意力  
                  'hw': 全局注意力
        """
        super(self_attn, self).__init__()

        self.mode = mode

        # Query, Key, Value投影层，通道数降维到1/8以减少计算量
        self.query_conv = conv(in_channels, in_channels // 8, kernel_size=(1, 1))
        self.key_conv = conv(in_channels, in_channels // 8, kernel_size=(1, 1))
        self.value_conv = conv(in_channels, in_channels, kernel_size=(1, 1))

        # 可学习的权重参数，用于控制注意力的影响程度
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        前向传播：轴向自注意力计算
        功能：根据mode参数计算不同方向的注意力
        处理流程：
        1. 生成Query、Key、Value
        2. 根据mode重塑张量维度
        3. 计算注意力权重
        4. 应用注意力并与原始输入相加
        """
        batch_size, channel, height, width = x.size()

        # 根据mode确定注意力计算的轴
        axis = 1
        if 'h' in self.mode:
            axis *= height  # 包含高度维度
        if 'w' in self.mode:
            axis *= width   # 包含宽度维度

        view = (batch_size, -1, axis)

        # 生成Query、Key、Value并重塑维度
        projected_query = self.query_conv(x).view(*view).permute(0, 2, 1)
        projected_key = self.key_conv(x).view(*view)

        # 计算注意力权重矩阵
        attention_map = torch.bmm(projected_query, projected_key)
        attention = self.softmax(attention_map)
        
        # 应用注意力权重到Value
        projected_value = self.value_conv(x).view(*view)
        out = torch.bmm(projected_value, attention.permute(0, 2, 1))
        
        # 重塑回原始维度
        out = out.view(batch_size, channel, height, width)

        # 残差连接：注意力输出 + 原始输入
        out = self.gamma * out + x
        return out