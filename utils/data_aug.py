import numpy as np
from scipy.interpolate import interp1d

def linear_interpolation(time_series, num_points=2):
    """
    对时间序列进行线性插值。
    :param time_series: 原始时间序列 (1D array)
    :param num_points: 每两个点之间插入的点数
    :return: 插值后的时间序列
    """
    x_original = np.arange(len(time_series))
    x_interpolated = np.linspace(0, len(time_series) - 1, num=len(time_series) + (len(time_series) - 1) * num_points)
    interpolator = interp1d(x_original, time_series, kind='linear')
    return interpolator(x_interpolated)

def time_warping(time_series, factor=3):
    """
    对时间序列进行时间压缩或拉伸。
    :param time_series: 原始时间序列 (1D array)
    :param factor: 压缩因子（>1 表示压缩，<1 表示拉伸）
    :return: 时间扭曲后的时间序列
    """
    original_length = len(time_series)
    new_length = original_length // factor
    x_original = np.linspace(0, 1, num=original_length)
    x_warped = np.linspace(0, 1, num=new_length)
    warped_series = np.interp(x_warped, x_original, time_series)
    return warped_series

def noise_injection(time_series, mean=0, std=0.01):
    """
    向时间序列中注入高斯噪声。
    :param time_series: 原始时间序列 (1D array)
    :param mean: 噪声均值
    :param std: 噪声标准差
    :return: 加入噪声后的时间序列
    """
    noise = np.random.normal(loc=mean, scale=std, size=len(time_series))
    noisy_series = time_series + noise
    return noisy_series

time_series = np.array([1, 3, 7, 9])

# 插值
interpolated = linear_interpolation(time_series, num_points=3)

# 时间扭曲
warped = time_warping(interpolated, factor=2)

# 噪声注入
noisy = noise_injection(warped, mean=0, std=0.05)

print("Original:", time_series)
print("Interpolated:", interpolated)
print("Warped:", warped)
print("Noisy:", noisy)