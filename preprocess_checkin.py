import numpy as np
import pandas as pd
import os

# 数据路径
TOKYO_CHECKIN_FILE = 'data/东京签到/东京签到数据.csv'
NEWYORK_CHECKIN_FILE = 'data/纽约签到/纽约签到数据.csv'

# 输出路径
OUTPUT_DIR = 'data/processed'

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

def preprocess_checkin_data(city='东京', directions=4):
    """
    预处理签到数据，生成流量矩阵和空间嵌入
    
    参数:
    city: str, 城市名称 ('东京' 或 '纽约')
    directions: int, 方向数量 (4或8)
    """
    # 1. 加载数据
    print(f"加载{city}签到数据...")
    if city == '东京':
        df = pd.read_csv(TOKYO_CHECKIN_FILE)
        city_suffix = '_tokyo'
    elif city == '纽约':
        df = pd.read_csv(NEWYORK_CHECKIN_FILE)
        city_suffix = '_newyork'
    else:
        raise ValueError("city must be '东京' or '纽约'")
    
    # 3. 处理网格信息
    print("处理网格信息...")
    # 获取所有唯一的网格
    grids = df[['grid_row', 'grid_col']].drop_duplicates().sort_values(['grid_row', 'grid_col'])
    grid_to_index = {tuple(row): idx for idx, (_, row) in enumerate(grids.iterrows())}
    num_grids = len(grid_to_index)
    print(f"总网格数: {num_grids}")
    
    # 4. 处理时间信息
    print("处理时间信息...")
    df['date'] = pd.to_datetime(df['date'])
    start_date = df['date'].min()
    end_date = df['date'].max()
    date_range = pd.date_range(start=start_date, end=end_date)
    num_days = len(date_range)
    print(f"时间范围: {start_date} 到 {end_date}, 共 {num_days} 天")
    
    # 5. 生成流量矩阵
    print("生成流量矩阵...")
    flow_matrix = np.zeros((num_days, num_grids), dtype=np.float32)
    
    for date_idx, date in enumerate(date_range):
        # 获取当天的数据
        day_data = df[df['date'] == date]
        for _, row in day_data.iterrows():
            grid_key = (row['grid_row'], row['grid_col'])
            if grid_key in grid_to_index:
                grid_idx = grid_to_index[grid_key]
                flow_matrix[date_idx, grid_idx] = row['checkin_user_count']
    
    # 6. 生成空间嵌入
    print("生成空间嵌入...")
    # 使用网格的相邻关系生成空间嵌入
    # 首先创建网格的坐标映射
    grid_coords = {tuple(row): (row['grid_row'], row['grid_col']) for i, row in grids.iterrows()}
    
    # 定义方向偏移
    if directions == 4:
        direction_list = [(1, 0), (-1, 0), (0, 1), (0, -1)]  # 上下左右
        dir_suffix = '4dir'
    elif directions == 8:
        direction_list = [(1, 0), (-1, 0), (0, 1), (0, -1),  # 上下左右
                          (1, 1), (-1, -1), (1, -1), (-1, 1)]  # 四个对角线方向
        dir_suffix = '8dir'
    else:
        raise ValueError("directions must be 4 or 8")
    
    # 创建空间嵌入矩阵
    embedding_dim = directions
    SE = np.zeros((num_grids, embedding_dim), dtype=np.float32)
    
    for grid_key, grid_idx in grid_to_index.items():
        row, col = grid_key
        # 检查各个方向的相邻网格
        for dir_idx, (dr, dc) in enumerate(direction_list):
            neighbor_key = (row + dr, col + dc)
            if neighbor_key in grid_to_index:
                SE[grid_idx, dir_idx] = 1.0
    
    # 7. 保存数据
    print("保存处理后的数据...")
    # 生成带参数信息的文件名
    traffic_filename = f'checkin_flow{city_suffix}_{dir_suffix}.npz'
    se_filename = f'checkin_SE{city_suffix}_{dir_suffix}.npy'
    
    TRAFFIC_FILE = os.path.join(OUTPUT_DIR, traffic_filename)
    SE_FILE = os.path.join(OUTPUT_DIR, se_filename)
    
    np.savez(TRAFFIC_FILE, data=flow_matrix)
    np.save(SE_FILE, SE)
    
    print(f"流量矩阵形状: {flow_matrix.shape}")
    print(f"空间嵌入形状: {SE.shape}")
    print(f"保存路径: {TRAFFIC_FILE}")
    print(f"保存路径: {SE_FILE}")
    print("数据预处理完成！")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, default='东京', choices=['东京', '纽约'],
                        help='城市名称')
    parser.add_argument('--directions', type=int, default=4, choices=[4, 8],
                        help='方向数量')
    args = parser.parse_args()
    
    # 处理指定城市的数据
    preprocess_checkin_data(city=args.city, directions=args.directions)
