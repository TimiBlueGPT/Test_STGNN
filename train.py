from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import argparse
import math
from diffusion import PhysicsDiffusionLoss
from utils import log_string, loadCheckinData, load_gdelt_data, compute_lagged_features, compute_laplacian, compute_adjacency_matrix
from model import STGNN

# 创建parser实例
parser = argparse.ArgumentParser()

# parser.add_argument('--time_slot', type = int, default = 5,
#                     help = 'a time step is 5 mins')
parser.add_argument('--P', type = int, default = 7,
                    help = 'history steps (days)')
parser.add_argument('--Q', type = int, default = 3,
                    help = 'prediction steps (days)')
parser.add_argument('--L', type = int, default = 1,
                    help = 'number of STAtt Blocks')
parser.add_argument('--K', type = int, default = 4,
                    help = 'number of attention heads')
parser.add_argument('--d', type = int, default = 16,
                    help = 'dims of each head attention outputs')

parser.add_argument('--train_ratio', type = float, default = 0.6,
                    help = 'training set [default : 0.7]')
parser.add_argument('--val_ratio', type = float, default = 0.2,
                    help = 'validation set [default : 0.1]')
parser.add_argument('--test_ratio', type = float, default = 0.2,
                    help = 'testing set [default : 0.2]')
parser.add_argument('--batch_size', type = int, default = 8,
                    help = 'batch size')
parser.add_argument('--max_epoch', type = int, default = 50,
                    help = 'epoch to run')
parser.add_argument('--num_runs', type = int, default = 5,
                    help = 'number of independent runs')
# parser.add_argument('--patience', type = int, default = 10,
#                     help = 'patience for early stop')
parser.add_argument('--learning_rate', type=float, default = 0.001,
                    help = 'initial learning rate')
parser.add_argument('--traffic_file', default = None,
                    help = 'check-in flow file (自动生成)')
parser.add_argument('--SE_file', default = None,
                    help = 'spatial embedding file (自动生成)')
parser.add_argument('--directions', type = int, default = 4,
                    help = 'direction count for spatial embedding (4 or 8)')
parser.add_argument('--model_file', default = 'CheckinFlow',
                    help = 'save the model to disk')
parser.add_argument('--log_file', default = 'log(CheckinFlow)',
                    help = 'log file')
parser.add_argument('--use_physics', type=bool, default=True,
                    help = 'use physics loss')

# 实验设置参数
parser.add_argument('--experiment', type=str, default='A',
                    help = 'experiment type: A (no GDELT), B (GDELT without lag), C (GDELT with lag)')
parser.add_argument('--use_gdelt', type=bool, default=False,
                    help = 'use GDELT data')
parser.add_argument('--use_lag', type=bool, default=False,
                    help = 'use lagged features')
parser.add_argument('--gdelt_dir', default='data',
                    help = 'GDELT data directory')
parser.add_argument('--city', default='东京',
                    help = 'city to use: 东京 or 纽约')

args = parser.parse_args()

log = open(args.log_file, 'w')

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

log_string(log, "loading data....")

# 根据城市和方向参数自动生成数据文件名
if args.traffic_file is None:
    dir_suffix = f'{args.directions}dir'
    if args.city == '东京':
        traffic_file = f'data/processed/checkin_flow_tokyo_{dir_suffix}.npz'
        se_file = f'data/processed/checkin_SE_tokyo_{dir_suffix}.npy'
    elif args.city == '纽约':
        traffic_file = f'data/processed/checkin_flow_newyork_{dir_suffix}.npz'
        se_file = f'data/processed/checkin_SE_newyork_{dir_suffix}.npy'
    else:
        raise ValueError("city must be '东京' or '纽约'")
    
    # 更新args中的文件路径
    args.traffic_file = traffic_file
    args.SE_file = se_file

# 加载数据
trainX, trainTE, trainY, valX, valTE, valY, testX, testTE, testY, SE, mean, std = loadCheckinData(args)
SE = torch.from_numpy(SE).to(device)

# 根据实验设置调整参数
if args.experiment == 'A':
    # 实验A：不使用GDELT
    args.use_gdelt = False
    args.use_lag = False
elif args.experiment == 'B':
    # 实验B：使用GDELT（无滞后）
    args.use_gdelt = True
    args.use_lag = False
elif args.experiment == 'C':
    # 实验C：使用GDELT（滞后特征）
    args.use_gdelt = True
    args.use_lag = True

# 加载GDELT数据
S_hist = None
if args.use_gdelt:
    log_string(log, "loading GDELT data....")
    gdelt_data = load_gdelt_data(args.gdelt_dir, cities=[args.city])
    if args.city in gdelt_data:
        region_ids, dates, news_counts = gdelt_data[args.city]
        N = SE.shape[0]
        T_h = args.P
        
        # 调整新闻数量矩阵的形状以匹配签到数据
        # 假设签到数据和GDELT数据的时间步长度相同
        # 这里简化处理，实际应用中需要根据日期对齐
        if news_counts.shape[0] >= trainX.shape[1]:
            # 计算滞后特征
            if args.use_lag:
                # 使用滞后特征：t, t-1, t-3, t-7
                lagged_features = compute_lagged_features(news_counts, lags=[0, 1, 3, 7])
                K = 4
            else:
                # 不使用滞后特征：仅t
                lagged_features = compute_lagged_features(news_counts, lags=[0])
                K = 1
            
            # 构建S_hist: [N, T_h, K]
            # 这里简化处理，实际应用中需要根据区域ID对齐
            S_hist = torch.zeros([N, T_h, K]).to(device)
            # 填充GDELT特征（实际应用中需要根据区域ID映射）
            for t in range(min(T_h, lagged_features.shape[0])):
                for i in range(min(N, lagged_features.shape[1])):
                    S_hist[i, t, :] = torch.from_numpy(lagged_features[t, i, :]).to(device)
    log_string(log, "GDELT data loading end....")

# 计算拉普拉斯矩阵（如果需要）
laplacian = None
if args.use_physics:
    # 从SE计算拉普拉斯矩阵
    # SE是邻接矩阵或空间嵌入
    N = SE.shape[0]
    if SE.ndim == 2 and SE.shape[1] == N:
        # SE是邻接矩阵 (N, N)
        A = SE.cpu().numpy()
    else:
        # SE是空间嵌入，根据网格坐标计算邻接矩阵
        # 使用4邻接
        A = compute_adjacency_matrix(N, connectivity='4')
    
    # 转换为张量
    A_tensor = torch.from_numpy(A).float().to(device)
    # 使用compute_laplacian函数计算归一化拉普拉斯矩阵
    laplacian = compute_laplacian(A_tensor)

log_string(log, "loading end....")

def res(model, valX, valTE, valY, mean, std):
    model.eval() # 评估模式, 这会关闭dropout
    # it = test_iter.get_iterator()
    num_val = valX.shape[0]
    pred = []
    label = []
    num_batch = math.ceil(num_val / args.batch_size)
    with torch.no_grad():
        for batch_idx in range(num_batch):
            if isinstance(model, torch.nn.Module):
                start_idx = batch_idx * args.batch_size
                end_idx = min(num_val, (batch_idx + 1) * args.batch_size)

                X = torch.from_numpy(valX[start_idx : end_idx]).float().to(device)
                y = valY[start_idx : end_idx]
                # te = torch.from_numpy(valTE[start_idx : end_idx]).to(device)

                y_hat, _ = model(X)  # 只取预测结果，忽略隐变量
                # 只取最后Q个时间步的预测，与label形状匹配
                y_hat = y_hat[:, -args.Q:, :]

                pred.append(y_hat.cpu().numpy()*std+mean)
                label.append(y)
    
    pred = np.concatenate(pred, axis = 0)
    label = np.concatenate(label, axis = 0)

    # print(pred.shape, label.shape)
    maes = []
    rmses = []
    mapes = []
    wapes = []

    for i in range(args.Q):
        mae, rmse , mape, wape = metric(pred[:,i,:], label[:,i,:])
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
        wapes.append(wape)
        log_string(log,'step %d, mae: %.4f, rmse: %.4f, mape: %.4f, wape: %.4f' % (i+1, mae, rmse, mape, wape))
    
    mae, rmse, mape, wape = metric(pred, label)
    maes.append(mae)
    rmses.append(rmse)
    mapes.append(mape)
    wapes.append(wape)
    log_string(log, 'average, mae: %.4f, rmse: %.4f, mape: %.4f, wape: %.4f' % (mae, rmse, mape, wape))
    # print('average, mae: %.4f, rmse: %.4f, mape: %.4f' % (mae, rmse, mape))
    
    return np.stack(maes, 0), np.stack(rmses, 0), np.stack(mapes, 0)

def train(model, trainX, trainTE, trainY, valX, valTE, valY, mean, std,
    use_physics=False, laplacian=None, S_hist=None):
    num_train = trainX.shape[0]
    min_loss = 10000000.0
    model.train()
    optimizer = torch.optim.Adam(model.parameters(),
                                     lr=args.learning_rate)
    # lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 15],
    #                                                         gamma=0.2)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5,    
                                    verbose=False, threshold=0.001, threshold_mode='rel', cooldown=0, min_lr=2e-6, eps=1e-08)
    
    for epoch in tqdm(range(1,args.max_epoch+1)):
        model.train()
        train_l_sum, train_acc_sum, n, batch_count, start = 0.0, 0.0, 0, 0, time.time()
        permutation = np.random.permutation(num_train)
        trainX = trainX[permutation]
        # trainTE = trainTE[permutation]
        trainY = trainY[permutation]
        num_batch = math.ceil(num_train / args.batch_size)
        with tqdm(total=num_batch) as pbar:
            for batch_idx in range(num_batch):
                start_idx = batch_idx * args.batch_size
                end_idx = min(num_train, (batch_idx + 1) * args.batch_size)

                X = torch.from_numpy(trainX[start_idx : end_idx]).float().to(device)
                y = torch.from_numpy(trainY[start_idx : end_idx]).float().to(device)
                # te = torch.from_numpy(trainTE[start_idx : end_idx]).to(device)

                optimizer.zero_grad()

                # 获取模型输出的预测结果和隐变量 u_t
                y_hat, u_t = model(X)
                # 只取最后 Q 个时间步的预测
                y_hat = y_hat[:, -args.Q:, :]

                y_d = y
                y_hat_d = y_hat


                pred_loss = _compute_loss(y, y_hat*std+mean)

                # 计算物理损失（如果使用）
                if use_physics and laplacian is not None and S_hist is not None:
                    # 获取上一时间步的隐变量
                    # 这里使用当前批次的前一个时间步的隐变量
                    # 简化处理，实际应用中需要根据模型结构获取
                    u_prev = torch.zeros_like(u_t)
                    if X.shape[1] > 1:
                        # 使用模型对前一个时间步的输入进行预测，获取隐变量
                        _, u_prev = model(X[:, :-1, :])
                    
                    # 获取当前时间步的 GDELT 特征
                    # 确保S_t包含批次维度
                    batch_size = u_t.shape[0]
                    S_t = S_hist[:, -1, :].unsqueeze(0).repeat(batch_size, 1, 1)  # 形状: [B, N, K]
                    
                    # 计算物理损失
                    weighted_physics_loss, physics_loss = physics_loss_fn(u_prev, u_t, laplacian, S_t)
                    # 总损失
                    loss = pred_loss + weighted_physics_loss
                else:
                    loss = pred_loss

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                
                train_l_sum += loss.cpu().item()
                # print(f"\nbatch loss: {l.cpu().item()}")
                n += y.shape[0]
                batch_count += 1
                pbar.update(1)
        
        # 记录隐变量统计信息
        if use_physics and epoch % 5 == 0:
            u_mean = u_t.mean().item()
            u_std = u_t.std().item()
            u_spatial_var = u_t.var(dim=1).mean().item()  # 空间方差，衡量平滑度
            log_string(log, f"epoch {epoch}, u_mean: {u_mean:.4f}, u_std: {u_std:.4f}, u_spatial_var: {u_spatial_var:.4f}")
            
            # 记录物理损失和预测损失
            if use_physics and 'weighted_physics_loss' in locals():
                log_string(log, f"epoch {epoch}, prediction_loss: {pred_loss.cpu().item():.4f}, physics_loss: {weighted_physics_loss.cpu().item():.4f}")
        # lr = lr_scheduler.get_lr()
        log_string(log, 'epoch %d, lr %.6f, loss %.4f, time %.1f sec'
              % (epoch, optimizer.param_groups[0]['lr'], train_l_sum / batch_count, time.time() - start))
        # print('epoch %d, lr %.6f, loss %.4f, time %.1f sec'
        #       % (epoch, optimizer.param_groups[0]['lr'], train_l_sum / batch_count, time.time() - start))
        mae, rmse, mape = res(model, valX, valTE, valY, mean, std)
        # lr_scheduler.step()
        lr_scheduler.step(mae[-1])
        if mae[-1] < min_loss:
            min_loss = mae[-1]
            torch.save(model, args.model_file)

def test(model, valX, valTE, valY, mean, std):
    model = torch.load(args.model_file)
    mae, rmse, mape = res(model, valX, valTE, valY, mean, std)
    return mae, rmse, mape

def _compute_loss(y_true, y_predicted):
        return masked_mae(y_predicted, y_true, 0.0)

def masked_mae(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = (labels!=null_val)
    mask = mask.float()
    mask /=  torch.mean((mask))
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds-labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)

def metric(pred, label):
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        mask = np.not_equal(label, 0)
        mask = mask.astype(np.float32)
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(pred, label)).astype(np.float32)
        rmse = np.square(mae)
        mape = np.divide(mae, label)
        mae = np.nan_to_num(mae * mask)
        wape = np.divide(np.sum(mae), np.sum(label))
        mae = np.mean(mae)
        rmse = np.nan_to_num(rmse * mask)
        rmse = np.sqrt(np.mean(rmse))
        mape = np.nan_to_num(mape * mask)
        mape = np.mean(mape)
    return mae, rmse, mape, wape

if __name__ == '__main__':
    # 记录实验设置
    log_string(log, "\n=== 实验设置 ===")
    log_string(log, f"实验类型: {args.experiment}")
    log_string(log, f"使用GDELT: {args.use_gdelt}")
    log_string(log, f"使用滞后特征: {args.use_lag}")
    log_string(log, f"使用物理正则: {args.use_physics}")
    log_string(log, f"城市: {args.city}")
    log_string(log, f"历史窗口长度: {args.P}")
    log_string(log, f"预测窗口长度: {args.Q}")
    log_string(log, f"最大epoch数: {args.max_epoch}")
    log_string(log, f"独立运行次数: {args.num_runs}")
    log_string(log, "================\n")
    
    maes, rmses, mapes = [], [], []
    for i in range(args.num_runs):
        log_string(log, f"\n=== 运行 {i+1}/{args.num_runs} ===")
        log_string(log, "model constructed begin....")
        model = STGNN(1, args.K*args.d, args.L, args.d).to(device)
        log_string(log, "model constructed end....")
        log_string(log, "train begin....")
        train(model, trainX, trainTE, trainY, testX, testTE, testY, mean, std,
            use_physics=args.use_physics, laplacian=laplacian, S_hist=S_hist)
        log_string(log, "train end....")
        mae, rmse, mape = test(model, testX, testTE, testY, mean, std)
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
    log_string(log, "\n\nresults:")
    maes = np.stack(maes, 1)
    rmses = np.stack(rmses, 1)
    mapes = np.stack(mapes, 1)
    for i in range(args.Q + 1):
        log_string(log, 'step %d, mae %.4f, rmse %.4f, mape %.4f' % (i+1, maes[i].mean(), rmses[i].mean(), mapes[i].mean()))
        log_string(log, 'step %d, mae %.4f, rmse %.4f, mape %.4f' % (i+1, maes[i].std(), rmses[i].std(), mapes[i].std()))
    log_string(log, 'average, mae %.4f, rmse %.4f, mape %.4f' % (maes[-1].mean(), rmses[-1].mean(), mapes[-1].mean()))
    log_string(log, 'average, mae %.4f, rmse %.4f, mape %.4f' % (maes[-1].std(), rmses[-1].std(), mapes[-1].std()))
