import numpy as np
import pandas as pd
import torch
import os
import math
from datetime import datetime, timedelta

# log string
def log_string(log, string):
    log.write(string + '\n')
    log.flush()
    print(string)

# 根据网格坐标计算邻接矩阵
def compute_adjacency_matrix(num_regions, grid_size=None, connectivity='4'):
    """
    根据网格坐标计算邻接矩阵
    :param num_regions: 区域数量
    :param grid_size: 网格大小 (rows, cols)
    :param connectivity: 连接类型，'4' 或 '8'
    :return: 邻接矩阵 (num_regions, num_regions)
    """
    if grid_size is None:
        # 如果没有提供网格大小，使用平方根作为近似
        grid_size = (int(math.sqrt(num_regions)), int(math.sqrt(num_regions)))
    
    rows, cols = grid_size
    adjacency = np.zeros((num_regions, num_regions))
    
    # 构建网格坐标到区域ID的映射
    grid_to_region = {}
    region_to_grid = {}
    region_id = 0
    for i in range(rows):
        for j in range(cols):
            if region_id < num_regions:
                grid_to_region[(i, j)] = region_id
                region_to_grid[region_id] = (i, j)
                region_id += 1
    
    # 计算邻接关系
    for region_id in range(num_regions):
        if region_id in region_to_grid:
            i, j = region_to_grid[region_id]
            # 4邻接
            neighbors = []
            if i > 0:  # 上
                neighbors.append((i-1, j))
            if i < rows - 1:  # 下
                neighbors.append((i+1, j))
            if j > 0:  # 左
                neighbors.append((i, j-1))
            if j < cols - 1:  # 右
                neighbors.append((i, j+1))
            
            # 8邻接
            if connectivity == '8':
                if i > 0 and j > 0:  # 左上
                    neighbors.append((i-1, j-1))
                if i > 0 and j < cols - 1:  # 右上
                    neighbors.append((i-1, j+1))
                if i < rows - 1 and j > 0:  # 左下
                    neighbors.append((i+1, j-1))
                if i < rows - 1 and j < cols - 1:  # 右下
                    neighbors.append((i+1, j+1))
            
            # 填充邻接矩阵
            for neighbor in neighbors:
                if neighbor in grid_to_region:
                    neighbor_id = grid_to_region[neighbor]
                    if neighbor_id < num_regions:
                        adjacency[region_id, neighbor_id] = 1
    
    return adjacency

# 计算归一化拉普拉斯矩阵
def compute_laplacian(adjacency_matrix):
    """计算归一化拉普拉斯矩阵"""
    # 获取邻接矩阵的设备
    device = adjacency_matrix.device
    
    # 计算度矩阵
    degree_matrix = torch.diag(torch.sum(adjacency_matrix, dim=1))
    # 计算归一化拉普拉斯矩阵
    sqrt_degree = torch.diag(torch.pow(torch.sum(adjacency_matrix, dim=1), -0.5))
    # 处理可能的无穷值
    sqrt_degree[torch.isinf(sqrt_degree)] = 0.0
    # 确保单位矩阵在同一设备上
    eye = torch.eye(adjacency_matrix.shape[0], device=device)
    laplacian = eye - torch.matmul(torch.matmul(sqrt_degree, adjacency_matrix), sqrt_degree)
    return laplacian

# 加载GDELT数据
def load_gdelt_data(data_dir, cities=['东京', '纽约'], start_date='20120401', end_date='20130331'):
    """
    加载GDELT数据，返回每个区域每天的事件数量
    :param data_dir: 数据目录
    :param cities: 城市列表
    :param start_date: 开始日期，格式为'YYYYMMDD'
    :param end_date: 结束日期，格式为'YYYYMMDD'
    :return: 字典，键为城市，值为 (region_ids, dates, news_counts)
    """
    result = {}
    
    for city in cities:
        city_dir = os.path.join(data_dir, f'{city}新闻', f'{city}新闻数量')
        
        # 读取所有月份的文件
        all_data = []
        for filename in os.listdir(city_dir):
            if filename.endswith('.tsv'):
                filepath = os.path.join(city_dir, filename)
                df = pd.read_csv(filepath, sep='\t')
                all_data.append(df)
        
        # 合并所有数据
        if all_data:
            merged_df = pd.concat(all_data, ignore_index=True)
            
            # 转换日期格式
            merged_df['date'] = merged_df['date'].astype(str)
            
            # 过滤日期范围
            start = start_date
            end = end_date
            merged_df = merged_df[(merged_df['date'] >= start) & (merged_df['date'] <= end)]
            
            # 构建区域ID映射（基于grid_row和grid_col）
            merged_df['region_id'] = merged_df['grid_row'].astype(str) + '_' + merged_df['grid_col'].astype(str)
            
            # 获取唯一区域ID和日期
            region_ids = sorted(merged_df['region_id'].unique())
            dates = sorted(merged_df['date'].unique())
            
            # 构建区域ID到索引的映射
            region_id_to_idx = {rid: i for i, rid in enumerate(region_ids)}
            date_to_idx = {date: i for i, date in enumerate(dates)}
            
            # 构建新闻数量矩阵 (时间步, 区域数)
            num_dates = len(dates)
            num_regions = len(region_ids)
            news_counts = np.zeros((num_dates, num_regions))
            
            # 填充新闻数量
            for _, row in merged_df.iterrows():
                rid = row['region_id']
                date = row['date']
                count = row['news_count']
                
                if rid in region_id_to_idx and date in date_to_idx:
                    r_idx = region_id_to_idx[rid]
                    d_idx = date_to_idx[date]
                    news_counts[d_idx, r_idx] = count
            
            result[city] = (region_ids, dates, news_counts)
    
    return result

# 计算滞后特征
def compute_lagged_features(data, lags=[0, 1, 3, 7]):
    """
    计算滞后特征
    :param data: 输入数据，形状为 (时间步, 区域数)
    :param lags: 滞后天数列表
    :return: 滞后特征，形状为 (时间步, 区域数, len(lags))
    """
    num_steps, num_regions = data.shape
    num_lags = len(lags)
    
    # 初始化滞后特征矩阵
    lagged_features = np.zeros((num_steps, num_regions, num_lags))
    
    # 填充滞后特征
    for t in range(num_steps):
        for i, lag in enumerate(lags):
            if t >= lag:
                lagged_features[t, :, i] = data[t - lag, :]
            else:
                # 对于滞后超过当前时间步的情况，使用0填充
                lagged_features[t, :, i] = 0.0
    
    return lagged_features

# metric
def metric(pred, label):
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        mask = np.not_equal(label, 0)
        mask = mask.astype(np.float32)
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(pred, label)).astype(np.float32)
        rmse = np.square(mae)
        mape = np.divide(mae, label)
        mae = np.nan_to_num(mae * mask)
        mae = np.mean(mae)
        rmse = np.nan_to_num(rmse * mask)
        rmse = np.sqrt(np.mean(rmse))
        mape = np.nan_to_num(mape * mask)
        mape = np.mean(mape)
    return mae, rmse, mape

def seq2instance(data, P, Q):
    num_step, dims = data.shape
    num_sample = num_step - P - Q + 1
    x = np.zeros(shape = (num_sample, P, dims))
    y = np.zeros(shape = (num_sample, Q, dims))
    for i in range(num_sample):
        x[i] = data[i : i + P]
        y[i] = data[i + P : i + P + Q]
    return x, y

def loadData(args):
    # Traffic
    df = pd.read_hdf(args.traffic_file)
    Traffic = df.values
    # train/val/test 
    num_step = df.shape[0]
    train_steps = round(args.train_ratio * num_step)
    test_steps = round(args.test_ratio * num_step)
    val_steps = num_step - train_steps - test_steps
    train = Traffic[: train_steps]
    val = Traffic[train_steps : train_steps + val_steps]
    test = Traffic[-test_steps :]
    # X, Y 
    trainX, trainY = seq2instance(train, args.P, args.Q)
    valX, valY = seq2instance(val, args.P, args.Q)
    testX, testY = seq2instance(test, args.P, args.Q)
    # normalization
    mean, std = np.mean(trainX), np.std(trainX)
    trainX = (trainX - mean) / std
    valX = (valX - mean) / std
    testX = (testX - mean) / std

    # spatial embedding 
    f = open(args.SE_file, mode = 'r')
    lines = f.readlines()
    temp = lines[0].split(' ')
    N, dims = int(temp[0]), int(temp[1])
    SE = np.zeros(shape = (N, dims), dtype = np.float32)
    for line in lines[1 :]:
        temp = line.split(' ')
        index = int(temp[0])
        SE[index] = temp[1 :]
        
    # temporal embedding 
    Time = df.index
    dayofweek =  np.reshape(Time.weekday, newshape = (-1, 1))
    timeofday = (Time.hour * 3600 + Time.minute * 60 + Time.second) \
                // Time.freq.delta.total_seconds()
    timeofday = np.reshape(timeofday, newshape = (-1, 1))    
    Time = np.concatenate((dayofweek, timeofday), axis = -1)
    # train/val/test
    train = Time[: train_steps]
    val = Time[train_steps : train_steps + val_steps]
    test = Time[-test_steps :]
    # shape = (num_sample, P + Q, 2)
    trainTE = seq2instance(train, args.P, args.Q)
    trainTE = np.concatenate(trainTE, axis = 1).astype(np.int32)
    valTE = seq2instance(val, args.P, args.Q)
    valTE = np.concatenate(valTE, axis = 1).astype(np.int32)
    testTE = seq2instance(test, args.P, args.Q)
    testTE = np.concatenate(testTE, axis = 1).astype(np.int32)
    
    return (trainX, trainTE, trainY, valX, valTE, valY, testX, testTE, testY,
            SE, mean, std)

def loadPEMSData(args):
    # Traffic
    Traffic = np.squeeze(np.load(args.traffic_file)['data'], -1)
    # Traffic = load_partition(args, Traffic)
    print(Traffic.shape)
    # train/val/test 
    num_step = Traffic.shape[0]
    # padding = [[0 for i in range(num_step)] for i in range(1)]
    # padding = np.stack(padding, -1).astype(np.float32)
    # Traffic = np.concatenate([Traffic, padding], -1)
    train_steps = round(args.train_ratio * num_step)
    test_steps = round(args.test_ratio * num_step)
    val_steps = num_step - train_steps - test_steps
    train = Traffic[: train_steps]
    val = Traffic[train_steps : train_steps + val_steps]
    test = Traffic[-test_steps :]
    # X, Y 
    trainX, trainY = seq2instance(train, args.P, args.Q)
    valX, valY = seq2instance(val, args.P, args.Q)
    testX, testY = seq2instance(test, args.P, args.Q)
    # normalization
    mean, std = np.mean(trainX), np.std(trainX)
    trainX = (trainX - mean) / std
    valX = (valX - mean) / std
    testX = (testX - mean) / std

    # spatial embedding 
    SE = np.load(args.SE_file).astype(np.float32)
    # paddingSE = [[0 for i in range(1)] for i in range(SE.shape[1])]
    # paddingSE = np.stack(paddingSE, -1)
    # SE = np.concatenate([SE,paddingSE], 0).astype(np.float32)
    # f = open(args.SE_file, mode = 'r')
    # lines = f.readlines()
    # temp = lines[0].split(' ')
    # N, dims = int(temp[0]), int(temp[1])
    # SE = np.zeros(shape = (N, dims), dtype = np.float32)
    # for line in lines[1 :]:
    #     temp = line.split(' ')
    #     index = int(temp[0])
    #     SE[index] = temp[1 :]
        
    # temporal embedding
    trainTE = None
    valTE = None
    testTE = None
    
    return trainX, trainTE, trainY, valX, valTE, valY, testX, testTE, testY, SE, mean, std

def loadCheckinData(args):
    # Load check-in flow data
    Traffic = np.load(args.traffic_file)['data']
    print(Traffic.shape)
    # train/val/test 
    num_step = Traffic.shape[0]
    train_steps = round(args.train_ratio * num_step)
    test_steps = round(args.test_ratio * num_step)
    val_steps = num_step - train_steps - test_steps
    train = Traffic[: train_steps]
    val = Traffic[train_steps : train_steps + val_steps]
    test = Traffic[-test_steps :]
    # X, Y 
    trainX, trainY = seq2instance(train, args.P, args.Q)
    valX, valY = seq2instance(val, args.P, args.Q)
    testX, testY = seq2instance(test, args.P, args.Q)
    # normalization
    mean, std = np.mean(trainX), np.std(trainX)
    trainX = (trainX - mean) / std
    valX = (valX - mean) / std
    testX = (testX - mean) / std

    # spatial embedding 
    SE = np.load(args.SE_file).astype(np.float32)
        
    # temporal embedding
    trainTE = None
    valTE = None
    testTE = None
    
    return trainX, trainTE, trainY, valX, valTE, valY, testX, testTE, testY, SE, mean, std