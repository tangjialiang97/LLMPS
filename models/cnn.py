import torch
import torch.nn as nn

import torch
import torch.nn as nn
# class Res2Block1D(nn.Module):
#     def __init__(self, in_channels, out_channels, scales=4, kernel_size=3, stride=1, dilation=1):
#         """
#         Res2Net-like block for Conv1d.
#         :param in_channels: 输入通道数
#         :param out_channels: 输出通道数
#         :param scales: 分组数量（多尺度）
#         :param kernel_size: 卷积核大小
#         :param stride: 卷积步长
#         :param dilation: 膨胀率
#         """
#         super(Res2Block1D, self).__init__()
#         assert out_channels % scales == 0, "out_channels must be divisible by scales"
#         self.scales = scales
#         self.split_channels = out_channels // scales
#         self.dropout = nn.Dropout(0.5)
#         # 1x1卷积，用于调整输入通道数
#         self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)
#
#         # 分组卷积（多尺度）
#         self.convs = nn.ModuleList([
#             nn.Conv1d(self.split_channels, self.split_channels, kernel_size=kernel_size,
#                       stride=stride, padding=dilation, dilation=dilation, bias=False)
#             for _ in range(scales - 1)
#         ])
#
#         # 最后一个1x1卷积，用于整合输出
#         self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size=1, stride=1, bias=False)
#
#         # 激活函数
#         self.gelu = nn.GELU()
#
#     def forward(self, x):
#         # 初始卷积
#         residual = x
#         x = self.gelu(self.conv1(x))
#         x = self.dropout(x)
#         # 划分通道
#         splits = torch.split(x, self.split_channels, dim=1)
#         out = [splits[0]]  # 保留第一个部分直接作为输出
#
#         # 多尺度卷积
#         for i in range(1, self.scales):
#             if i == 1:
#                 out.append(self.dropout(self.gelu(self.convs[i - 1](splits[i]))))
#             else:
#                 out.append(self.dropout(self.gelu(self.convs[i - 1](splits[i] + out[-1]))))
#
#         # 融合所有部分
#         out = torch.cat(out, dim=1)
#
#         # 最终整合
#         out = self.conv3(out)
#         out += residual  # 跳跃连接
#         return self.gelu(out)
#
# # 主模型，堆叠多个 Res2Block1D
# class Res2Net1D(nn.Module):
#     def __init__(self, in_channels, middle_channels, num_blocks=2, scales=4):
#         super(Res2Net1D, self).__init__()
#         self.in_channels = in_channels
#         self.scales = scales
#         self.droupout = nn.Dropout(0.5)
#         # 初始卷积
#         self.conv1 = nn.Conv1d(in_channels, middle_channels, kernel_size=3, stride=1, padding=1, bias=False)
#         self.gelu = nn.GELU()
#
#         # 堆叠多个 Res2Block1D
#         self.layers = nn.Sequential(*[
#             Res2Block1D(middle_channels, middle_channels, scales=scales) for _ in range(num_blocks)
#         ])
#
#
#     def forward(self, x):
#         x = self.gelu(self.conv1(x))
#         x = self.droupout(x)
#         x = self.layers(x)
#         x = self.droupout(x)
#         return x
import numpy as np
import ptwt
import pywt
from scipy.interpolate import interp1d
import time
from pytorch_wavelets import DWT1DForward, DWT1DInverse  # or simply DWT1D, IDWT1D

# from torchinterp1d import torch_interpolate
class DFT_series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, top_k=5):
        super(DFT_series_decomp, self).__init__()
        self.top_k = top_k

    def forward(self, x):
        xf = torch.fft.rfft(x)
        freq = abs(xf)
        freq[0] = 0
        top_k_freq, top_list = torch.topk(freq, 5)
        xf[freq <= top_k_freq.min()] = 0
        x_season = torch.fft.irfft(xf)
        x_trend = x - x_season
        return x_season, x_trend
class WT_series_decomp(nn.Module):
    def __init__(self, wavelet='db4', level=4):
        super(WT_series_decomp, self).__init__()
        self.wavelet = wavelet
        self.level = level

    def forward(self, x):
        dwt = DWT1DForward(wave=self.wavelet, J=self.level).to(x.device)
        yl, yh = dwt(x)
        season_4_trend = [torch.zeros_like(c, device=x.device) for c in yh]
        dwt_inv = DWT1DInverse(wave='db4').to(x.device)
        x_trend = dwt_inv((yl, season_4_trend))
        x_season = x - x_trend
        return x_season, x_trend

# class WT_series_decomp(nn.Module):
#     def __init__(self, wavelet='db4', level=4):
#         super(WT_series_decomp, self).__init__()
#         self.wavelet = wavelet
#         self.level = level
#
#     def forward(self, x):
#         batch_size, num_var, var_len = x.shape
#         x = x.reshape(batch_size * num_var, var_len)
#         x_season, x_trend = [], []
#         for signal in x:
#             # trans signal to numpy
#             signal = signal.detach().cpu().numpy()
#             coeffs = pywt.wavedec(signal, self.wavelet, level=self.level)
#             t = np.linspace(0, 1, len(signal))
#             # 获取低频分量（趋势部分）和高频分量（周期性部分）
#             trend_component = coeffs[0]  # 最低频部分，趋势性
#             seasonality_components = coeffs[1:]  # 其余高频部分，周期性成分
#
#             # 重构信号的趋势部分
#             trend = pywt.waverec([trend_component] + [np.zeros_like(c) for c in seasonality_components], self.wavelet)
#
#             # 使用插值对季节性部分进行对齐，使其与原始信号长度一致
#             # 我们可以使用线性插值来扩展高频分量
#             season = np.zeros_like(t)
#
#             for component in seasonality_components:
#                 # 插值
#
#                 interp_func = interp1d(np.linspace(0, 1, len(component)), component, kind='linear',
#                                        fill_value='extrapolate')
#                 season += interp_func(t)  # 插值并累加
#             x_season.append(torch.tensor(season).float().to(x.device))
#             x_trend.append(torch.tensor(trend).float().to(x.device))
#         x_season = torch.stack(x_season).reshape(batch_size, num_var, var_len)
#         x_trend = torch.stack(x_trend).reshape(batch_size, num_var, var_len)
#         return x_season, x_trend

# import torch
# import torch.nn as nn
# import pywt
# import ptwt  # Assuming this is a custom or external library for wavelet transform
#
#
# class WT_series_decomp(nn.Module):
#     def __init__(self, wavelet='db4', level=4):
#         super(WT_series_decomp, self).__init__()
#         self.wavelet = wavelet
#         self.level = level
#
#     def forward(self, x):
#         s = time.time()
#         batch_size, num_var, var_len = x.shape
#         x = x.reshape(batch_size * num_var, var_len)  # Flatten to process each signal independently
#
#         # Create wavelet decomposition/reconstruction objects outside of the loop to save repeated computations
#         matrix_wavedec = ptwt.MatrixWavedec(pywt.Wavelet(self.wavelet), level=self.level)
#         matrix_waverec = ptwt.MatrixWaverec(pywt.Wavelet(self.wavelet))
#
#         # Initialize tensor for season and trend components for all signals in the batch
#         season_all = torch.zeros(batch_size * num_var, var_len, device=x.device)
#         trend_all = torch.zeros(batch_size * num_var, var_len, device=x.device)
#
#         # Create time vector only once (same for all signals)
#         t = torch.linspace(0, 1, var_len, device=x.device)
#
#         # Process all signals in parallel using vectorized operations
#         coeffs_list = [matrix_wavedec(signal) for signal in x]  # List of wavelet decomposition coefficients
#         print(time.time() - s)
#         for i, coeffs in enumerate(coeffs_list):
#             trend_component = coeffs[0]  # The lowest frequency part, trend component
#             seasonality_components = coeffs[1:]  # The remaining high-frequency parts, seasonal components
#
#             # Reconstruct the trend part using inverse wavelet transform
#             trend = matrix_waverec([trend_component] + [torch.zeros_like(c) for c in seasonality_components])
#             trend_all[i] = trend
#
#             # Interpolate the seasonal components
#             season = torch.zeros_like(t)
#             for component in seasonality_components:
#                 component = component.squeeze(0)  # Remove any extra dimensions
#                 season_tensor = torch_interpolate(
#                     torch.linspace(0, 1, len(component), device=x.device).detach(),
#                     component.detach(),
#                     t.detach()
#                 )
#                 season += season_tensor
#
#             season_all[i] = season
#
#         # Reshape the output back to the original shape
#         x_season = season_all.reshape(batch_size, num_var, var_len)
#         x_trend = trend_all.reshape(batch_size, num_var, var_len)
#         print(time.time() - s)
#
#         return x_season, x_trend


class Res2Block1D(nn.Module):
    def __init__(self, in_channels, out_channels, scales=4, kernel_size=3, stride=1, dilation=1, drop=True, sea_and_tre=True):
        """
        Res2Net-like block for Conv1d.
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        :param scales: 分组数量（多尺度）
        :param kernel_size: 卷积核大小
        :param stride: 卷积步长
        :param dilation: 膨胀率
        """
        super(Res2Block1D, self).__init__()
        assert out_channels % scales == 0, "out_channels must be divisible by scales"
        self.scales = scales
        self.split_channels = out_channels // scales

        # 1x1卷积，用于调整输入通道数
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)

        # 分组卷积（多尺度）
        self.convs = nn.ModuleList([
            nn.Conv1d(self.split_channels, self.split_channels, kernel_size=kernel_size,
                      stride=stride, padding=dilation, dilation=dilation, bias=False)
            for _ in range(scales - 1)
        ])

        # 最后一个1x1卷积，用于整合输出
        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size=1, stride=1, bias=False)

        # 激活函数
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(0.3)
        self.drop = drop
        self.sea_and_tre = sea_and_tre
        if self.sea_and_tre:
            self.decompsition = WT_series_decomp()
    def forward(self, x):
        # 初始卷积
        residual = x
        x = self.gelu(self.conv1(x))
        if self.drop:
            x = self.dropout(x)
        # 划分通道
        splits = torch.split(x, self.split_channels, dim=1)
        out = [splits[0]]  # 保留第一个部分直接作为输出

        # 多尺度卷积
        for i in range(1, self.scales):
            if i == 1:
                out.append(self.gelu(self.convs[i - 1](splits[i])))
            else:
                out.append(self.gelu(self.convs[i - 1](splits[i] + out[-1])))

        if self.sea_and_tre == True:
            x_season, x_trend = [], []
            for out_ in out:
                season, trend = self.decompsition(out_)
                x_season.append(season)
                x_trend.append(trend)
            # 从左到右融合season
            for i in range(1, len(x_season)):
                x_season[i] = x_season[i] + x_season[i - 1]
            # 从右到左融合trend
            for i in range(len(x_trend) - 2, -1, -1):
                x_trend[i] = x_trend[i] + x_trend[i + 1]
            # 融合
            for i in range(len(out)):
                out[i] = x_season[i] + x_trend[i]
        # 融合所有部分
        out = torch.cat(out, dim=1)
        if self.drop:
            out = self.dropout(out)
        # 最终整合
        out = self.conv3(out)
        out += residual  # 跳跃连接
        if self.drop:
            out = self.dropout(out)
        return self.gelu(out)


# 主模型，堆叠多个 Res2Block1D
class Res2Net1D(nn.Module):
    def __init__(self, in_channels, middle_channels, num_blocks=2, scales=4, drop=True):
        super(Res2Net1D, self).__init__()
        self.in_channels = in_channels
        self.scales = scales

        # 初始卷积
        self.conv1 = nn.Conv1d(in_channels, middle_channels, kernel_size=3, stride=1, padding=1, bias=False) # torch.Size([256, 64, 768])
        self.gelu = nn.GELU()

        # 堆叠多个 Res2Block1D
        self.layers = nn.Sequential(*[

            Res2Block1D(middle_channels, middle_channels, scales=scales) for _ in range(num_blocks)
        ])
        # self.linear = self.projection = nn.Linear(middle_channels, in_channels, bias=True)
        self.dropout = nn.Dropout(0.3)
        self.drop = drop

    def forward(self, x):
        x = self.gelu(self.conv1(x))
        if self.drop:
            x = self.dropout(x)
        x = self.layers(x)
        # x = x.permute(0, 2, 1)
        # x = self.linear(x)
        # x = x.permute(0, 2, 1)
        # x = self.conv2(x)
        # if self.drop:
        #     x = self.dropout(x)
        return x

if __name__ == "__main__":
    from torchviz import make_dot
    import time
    s = time.time()
    import torch

    model = Res2Net1D(2, 64, 2, 16)
    model = model.cuda()
    # 随便创建一个输入样本（这里根据你的输入维度）
    x = torch.randn(2, 2, 768)  # 假设batch size为1，输入维度为(256, 768)
    x = x.cuda()
    # 生成计算图
    y = model(x)
    print(y.shape)
    # make_dot(y, params=dict(model.named_parameters())).render("model_architecture", format="png")
    print(time.time() - s)

