from tensorflow.keras.models import load_model
import tensorflow as tf

from data_load import load_data, load_data_peri, load_data_peri_add, load_data_peri_add_all_features
import os
import glob
import numpy as np
from tensorflow.keras.layers import Lambda



from tensorflow.keras.models import load_model
from keras.utils.layer_utils import count_params


from scipy.special import softmax


gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            # 设置内存按需增长
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)






# specify dataset and model dirs
dataset_dir = './data/'  # path of the folder with PSD_s and DE_s files
model_dir = './result/model'  # path where the model and metrics will be stored
metrics_dir = './result/metric'  # path to the folder were all metrics will be stored

data_peri_dir = './data_test/'
data_peri_dir_add = './all_features/'

img_size = img_rows, img_cols, num_chan = 8, 9, 8 # matrix shape of input data
number_of_inputs = 1  # how many frames is taken into account during one pass

features_type = 'multi'  # 'PSD', 'DE' or 'multi' be carefull with num_chan
num_classes = 2  # number of classes of input data
# frames_per_subject = 4800  # how many frames per one subject

frames_per_subject = 4800  # how many frames per one subject


seed = 7  # random seed

dropout_rate = .2
model_name = 'MT_CNN'  # will be a filename part
lr_decay_factor = 0.5  # multiplixity factor of lr, where it's stucked in th plateu
lr_decay_patience = 5  # how many epochs without prgress before lr_decay
epochs_n = 200  # maximum number of epochs
verbose = 0  # 0, 1 or 2

subject_n = 32

n_features = 40

fine_tuning = False  # fine tune to all subjects specifically


x_all_subject_peri = load_data_peri_add_all_features(data_peri_dir_add, n_features, subject_n, features_type) #[32*40*20, 8, 5] ([sub*trial*segment, channel, feature)



print("peri shape : ", x_all_subject_peri.shape)   ##[[32*40*20, 8*5] ([sub*trial*segment, channel*feature)

y_a_all_subject, y_v_all_subject, x_all_subject, all_subject_id = \
    load_data(dataset_dir, subject_n, img_size, number_of_inputs, features_type, num_classes, frames_per_subject, seed)    #(32*40*20, 1, 8, 9, 8)

from model import ( 
    PeriToEEGAttention, EEGToPeriAttention, CrossModalAlignmentLoss,
    build_eeg_mask_map, map_eeg_to_grid, expand_gate_to_map,
    create_base_network, create_peri_network, extract_eeg_channels,
    cross_modal_attention, create_MT_CNN
)


# 注册所有自定义对象
custom_objects = {
    'PeriToEEGAttention': PeriToEEGAttention,
    'EEGToPeriAttention': EEGToPeriAttention,
    'CrossModalAlignmentLoss':CrossModalAlignmentLoss,
    'build_eeg_mask_map': build_eeg_mask_map,
    'map_eeg_to_grid': map_eeg_to_grid,
    'expand_gate_to_map': expand_gate_to_map,
    'create_base_network': create_base_network,
    'create_peri_network': create_peri_network,
    'extract_eeg_channels': extract_eeg_channels,
    'cross_modal_attention': cross_modal_attention,
    'create_MT_CNN': create_MT_CNN
}

# ========== 旧版本：单一模型加载（已注释，新版本在循环中加载多个模型）==========
# # 加载保存的模型
# model_path = 'MT_CNN-weight_AV-fold01.keras'
# 
# model = load_model(model_path, compile=False, custom_objects=custom_objects)
# 
# viz_model = tf.keras.Model(
#     inputs=model.inputs,
#     outputs={
#         'logits_v': model.get_layer('logits_v').output,
#         'logits_a': model.get_layer('logits_a').output,
#         'A_pe2eeg': model.get_layer('AttnScore_Peri2EEG').output,
#         'A_eeg2peri': model.get_layer('AttnScore_EEG2Peri').output,
#         'V_peri': model.get_layer('V_peri').output,
#         'V_eeg':  model.get_layer('V_eeg').output,
#     }
# )

# 初始化全局viz_model（将在每个模型加载时设置）
viz_model = None




# def compute_maps_grad(inputs_list, head='v', class_id=None, w_v=0.5, w_a=0.5):
#     """
#     head: 'v' | 'a' | 'both'
#     class_id: 若 head in {'v','a'}，给 int；若 'both'，给 (cid_v, cid_a) 或 None 表示用各自预测类
#     """
#     with tf.GradientTape(persistent=True) as tape:
#         outs = viz_model(inputs_list, training=False)
#         logits_v = outs['logits_v']  # [B,2]
#         logits_a = outs['logits_a']  # [B,2]

#         if head == 'v':
#             cid_v = class_id
#             if cid_v is None:
#                 idx_v = tf.argmax(logits_v, axis=-1)
#                 target = tf.gather(logits_v, idx_v, batch_dims=1)     # [B]
#             else:
#                 target = logits_v[:, cid_v]
#         elif head == 'a':
#             cid_a = class_id
#             if cid_a is None:
#                 idx_a = tf.argmax(logits_a, axis=-1)
#                 target = tf.gather(logits_a, idx_a, batch_dims=1)
#             else:
#                 target = logits_a[:, cid_a]
#         elif head == 'both':
#             # 选择类：给 tuple 就用固定类；否则各自用预测类
#             if class_id is None:
#                 idx_v = tf.argmax(logits_v, axis=-1)
#                 idx_a = tf.argmax(logits_a, axis=-1)
#             else:
#                 idx_v, idx_a = class_id
#                 if isinstance(idx_v, int):
#                     idx_v = tf.fill([tf.shape(logits_v)[0]], idx_v)
#                     idx_a = tf.fill([tf.shape(logits_a)[0]], idx_a)
#             t_v = tf.gather(logits_v, idx_v, batch_dims=1)  # [B]
#             t_a = tf.gather(logits_a, idx_a, batch_dims=1)  # [B]
#             # 联合目标：加权和（= 概率空间的几何平均），w_v+w_a=1
#             target = w_v * t_v + w_a * t_a
#         else:
#             raise ValueError("head must be 'v', 'a', or 'both'")

#         target = tf.reduce_mean(target)  # 标量

#         A_pe, A_ee = outs['A_pe2eeg'], outs['A_eeg2peri']
#         V_pe, V_ee = outs['V_peri'], outs['V_eeg']
#         tape.watch([A_pe, A_ee, V_pe, V_ee])

#     dA_pe = tape.gradient(target, A_pe)
#     dA_ee = tape.gradient(target, A_ee)
#     # 可选：dV_pe = tape.gradient(target, V_pe) / dV_ee = ...
#     del tape

#     S_AV_pe = A_pe * tf.norm(V_pe, axis=-1, keepdims=True)   # [B,40,32]
#     S_AV_ee = A_ee * tf.norm(V_ee, axis=-1, keepdims=True)   # [B,32,40]
#     S_AG_pe = A_pe * tf.abs(dA_pe)                           # [B,40,32]
#     S_AG_ee = A_ee * tf.abs(dA_ee)                           # [B,32,40]

#     reduce_b = lambda x: tf.reduce_mean(x, axis=0)
#     return {
#         'AV_40x32'  : reduce_b(S_AV_pe).numpy(),
#         'AV_T_40x32': tf.transpose(reduce_b(S_AV_ee), [1,0]).numpy(),
#         'AG_40x32'  : reduce_b(S_AG_pe).numpy(),
#         'AG_T_40x32': tf.transpose(reduce_b(S_AG_ee), [1,0]).numpy(),
#     }

def compute_maps_grad(inputs_list, head='v', class_id=None, w_v=0.5, w_a=0.5):
    """
    使用模型内部的注意力矩阵计算梯度加权重要性（适配320维度）
    
    Args:
        inputs_list: 输入数据列表 [EEG, Peripheral]
        head: 'v' | 'a' | 'both' - 使用哪个任务头
        class_id: 指定类别或None表示使用预测类
        w_v, w_a: valence和arousal的权重
    
    Returns:
        dict: {'matrix_1': (320, 32), 'matrix_2': (32, 320)} - 注意力×梯度矩阵
    """
    with tf.GradientTape(persistent=True) as tape:
        outs = viz_model(inputs_list, training=False)
        logits_v = outs['logits_v']  # [B,2]
        logits_a = outs['logits_a']  # [B,2]

        if head == 'v':
            cid_v = class_id
            if cid_v is None:
                idx_v = tf.argmax(logits_v, axis=-1)
                target = tf.gather(logits_v, idx_v, batch_dims=1)
            else:
                target = logits_v[:, cid_v]
        elif head == 'a':
            cid_a = class_id
            if cid_a is None:
                idx_a = tf.argmax(logits_a, axis=-1)
                target = tf.gather(logits_a, idx_a, batch_dims=1)
            else:
                target = logits_a[:, cid_a]
        elif head == 'both':
            if class_id is None:
                idx_v = tf.argmax(logits_v, axis=-1)
                idx_a = tf.argmax(logits_a, axis=-1)
            else:
                idx_v, idx_a = class_id
                if isinstance(idx_v, int):
                    idx_v = tf.fill([tf.shape(logits_v)[0]], idx_v)
                    idx_a = tf.fill([tf.shape(logits_a)[0]], idx_a)
            t_v = tf.gather(logits_v, idx_v, batch_dims=1)
            t_a = tf.gather(logits_a, idx_a, batch_dims=1)
            target = w_v * t_v + w_a * t_a
        else:
            raise ValueError("head must be 'v', 'a', or 'both'")

        target = tf.reduce_mean(target)

        # 获取模型内部的注意力矩阵（已有梯度连接）
        A_pe = outs['A_pe2eeg']      # [B, 320, 32]
        A_ee = outs['A_eeg2peri']    # [B, 32, 320]
        tape.watch([A_pe, A_ee])

    # 计算梯度
    dA_pe = tape.gradient(target, A_pe)
    dA_ee = tape.gradient(target, A_ee)
    del tape

    # 计算 Attention × Gradient
    S_AttInGrad_pe = A_pe * dA_pe  # [B, 320, 32]
    S_AttInGrad_ee = A_ee * dA_ee  # [B, 32, 320]

    # 平均batch维度
    reduce_b = lambda x: tf.reduce_mean(x, axis=0)
    return {
        'matrix_1': reduce_b(S_AttInGrad_pe).numpy(),  # (320, 32)
        'matrix_2': reduce_b(S_AttInGrad_ee).numpy(),  # (32, 320)
    }




def robust_norm(x, q=0.99, eps=1e-8):
    """归一化函数"""
    s = np.quantile(x, q)
    return np.clip(x / (s + eps), 0.0, 1.0)

import matplotlib.pyplot as plt
import seaborn as sns

def plot_attention_matrix(matrix, title, xlabel, ylabel, figsize=(12, 8)):
    plt.figure(figsize=figsize)
    sns.heatmap(matrix, cmap="jet", annot=False, fmt=".2f")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.show()

def plot_gate_weights(values, labels, title):
    plt.figure(figsize=(8, 5))
    plt.bar(labels, values, color=['skyblue', 'salmon'])
    plt.title(title)
    plt.ylabel('Weight Value')
    plt.xticks([])
    plt.yticks([])
    plt.ylim(0, 1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()
def get_top_m_indices(score_peri, n, m):
    """
    对每n个值分组，取每组前m大值的组内索引
    
    Parameters:
    score_peri: 输入的一维数组
    n: 每组元素个数
    m: 每组要取的前m大值个数
    """
    # 确保数组长度是n的整数倍
    length = len(score_peri) // n * n
    truncated_scores = score_peri[:length]
    
    # 重塑为二维数组: (组数, n)
    groups = truncated_scores.reshape(-1, n)
    
    # 对每组进行降序排列并获取前m个索引
    # argsort默认是升序，所以用负号转为降序
    top_indices = np.argsort(-groups, axis=1)[:, :m]
    
    return top_indices


def see(maps, return_importance=False):
    """
    计算并可视化注意力图（适配320维度 = 8通道×40特征）
    
    Args:
        maps: 包含 matrix_1 (320, 32) 和 matrix_2 (32, 320) 的字典
        return_importance: 如果为True，返回(8, 40)的重要性矩阵
    
    Returns:
        如果return_importance=True，返回形状为(8, 40)的numpy数组
    """
    # 归一化
    AVG_320x32 = robust_norm(maps['matrix_1'])  # (320, 32)
    AVG_32x320 = robust_norm(maps['matrix_2'])  # (32, 320)
    
    eps = 1e-6
    
    # 将320维reshape为(8通道, 40特征, 其他维度)并聚合
    # Peri → EEG: (320, 32) → (8, 40, 32) → 对EEG维度求平均 → (8, 40)
    S_peri_matrix = AVG_320x32.reshape(8, 40, 32).mean(axis=2)  # [8, 40]
    
    # EEG → Peri: (32, 320) → (32, 8, 40) → 对EEG维度求平均 → (8, 40)
    S_eeg_matrix = AVG_32x320.reshape(32, 8, 40).mean(axis=0)   # [8, 40]
    
    # 综合两个方向的注意力
    averaged_matrix = (S_peri_matrix + S_eeg_matrix) / 2
    
    # 归一化为概率分布
    averaged_matrix = averaged_matrix / (averaged_matrix.sum(axis=-1, keepdims=True) + eps)
    
    if return_importance:
        return averaged_matrix  # (8, 40)
    
    # 可视化
    np.set_printoptions(precision=6, suppress=True)
    
    for i in range(8):
        print(f"通道 {i} 的40个数据:")
        print(averaged_matrix[i, :])
        print("-" * 50)
    
    plot_attention_matrix(
        averaged_matrix,
        "Peri Feature Importance (40 features)",
        "Features (40)",
        "Channels (8)"
    )


# ---------- 配置 ----------
PER_SUBJECT = 40 * 20          # 每个受试者 trial*segment 数
W_AV = 0.6                     # 几何平均的 AV 权重
EPS = 1e-6

# ---------- 多模型稳定性分析配置 ----------
NUM_TRAINING_RUNS = 9          # 使用的训练结果文件夹数量（12月5-6日的完整训练）
NUM_FOLDS = 10                 # 每个训练的fold数量
TOTAL_MODELS = NUM_TRAINING_RUNS * NUM_FOLDS  # 总模型数 (90个模型)

def slice_inputs(inputs_list, idx):
    return [x[idx] for x in inputs_list]

def get_training_folders(metrics_dir, num_runs):
    """
    获取指定数量的MT_CNN_all_features训练结果文件夹（只使用12月5日之后的完整训练）
    
    Args:
        metrics_dir: metrics目录路径
        num_runs: 要使用的训练结果数量
    
    Returns:
        训练文件夹路径列表
    """
    # 查找所有MT_CNN_all_features训练文件夹
    pattern = os.path.join(metrics_dir, 'MT_CNN_all_features_training_history_*')
    all_folders = sorted(glob.glob(pattern))
    
    # 筛选12月5日之后的训练（20251205及之后）
    valid_folders = [f for f in all_folders if '20251205' in f or '20251206' in f or '20251207' in f]
    
    # 进一步筛选：只保留包含完整10个fold的文件夹
    complete_folders = []
    for folder in valid_folders:
        # 检查是否有10个fold的history文件
        fold_files = glob.glob(os.path.join(folder, 'fold*_history.json'))
        if len(fold_files) == 10:
            complete_folders.append(folder)
        else:
            print(f"跳过不完整训练: {os.path.basename(folder)} (只有{len(fold_files)}个folds)")
    
    if len(complete_folders) < num_runs:
        print(f"警告：只找到{len(complete_folders)}个完整训练文件夹，少于请求的{num_runs}个")
        return complete_folders
    
    return complete_folders[:num_runs]

def compute_importance_for_model(model_path, test_data, y_a, y_v):
    """
    为单个模型计算特征重要性（适配MT_CNN_all_features）
    
    Args:
        model_path: 模型文件路径
        test_data: 测试数据
        y_a: 唤醒度标签
        y_v: 效价标签
    
    Returns:
        形状为(8, 40)的重要性矩阵
    """
    # 加载模型
    model = load_model(model_path, compile=False, custom_objects=custom_objects)
    
    # 创建可视化模型 - 直接提取模型内部的注意力矩阵
    try:
        viz_model_local = tf.keras.Model(
            inputs=model.inputs,
            outputs={
                'logits_v': model.get_layer('logits_v').output,
                'logits_a': model.get_layer('logits_a').output,
                # 使用模型内部计算的注意力矩阵（与 logits 有梯度连接）
                'A_pe2eeg': model.get_layer('drop_attn_pe2eeg_all').output,    # [B, 320, 32]
                'A_eeg2peri': model.get_layer('drop_attn_eeg2peri_all').output,  # [B, 32, 320]
            }
        )
    except Exception as e:
        print(f"\n    创建viz_model失败: {e}")
        return None
    
    # 临时替换全局viz_model
    global viz_model
    viz_model_backup = viz_model
    viz_model = viz_model_local
    
    # 加权累计
    sum_maps = {}
    sum_weights = {}
    
    N = len(y_a)
    num_subjects = N // PER_SUBJECT
    
    for s in range(num_subjects):
        start = s * PER_SUBJECT
        end   = (s + 1) * PER_SUBJECT
        
        # 筛选高唤醒+高效价样本
        idx_local = np.where(
            (y_a[start:end, 0] == 1) & (y_v[start:end, 0] == 1)
        )[0]
        if idx_local.size == 0:
            continue
        
        idx_global = start + idx_local
        batch_inputs = slice_inputs(test_data, idx_global)
        
        # 使用模型内部注意力矩阵计算梯度加权重要性
        maps_s = compute_maps_grad(batch_inputs, head='both', class_id=None)
        
        # 初始化累积容器
        if not sum_maps:
            for k, v in maps_s.items():
                sum_maps[k] = np.zeros_like(v, dtype=np.float64)
                sum_weights[k] = 0.0
        
        # 加权累加
        w = float(idx_local.size)
        for k, v in maps_s.items():
            sum_maps[k] += v * w
            sum_weights[k] += w
    
    # 计算加权平均
    avg_maps = {k: (sum_maps[k] / max(sum_weights[k], 1e-8)) for k in sum_maps.keys()}
    
    # 恢复viz_model
    viz_model = viz_model_backup
    
    # 返回重要性矩阵
    return see(avg_maps, return_importance=True)

def compute_stability_weighted_importance(importance_all):
    """
    计算稳定性加权的特征重要性
    
    Args:
        importance_all: 形状为(M, 8, 40)的数组，M为模型数量
    
    Returns:
        final_scores: 形状为(8, 40)的最终得分
        rankings: 形状为(8, 40)的排序索引
    """
    M = importance_all.shape[0]
    num_channels = importance_all.shape[1]
    num_features = importance_all.shape[2]
    
    final_scores = np.zeros((num_channels, num_features))
    rankings = np.zeros((num_channels, num_features), dtype=int)
    
    print(f"\n计算稳定性加权重要性（{M}个模型，{num_channels}个通道，{num_features}个特征）...")
    
    for c in range(num_channels):
        print(f"  处理通道 {c}...")
        
        for f in range(num_features):
            pairwise_mins = []
            
            # 两两组合
            for i in range(M):
                for j in range(i+1, M):
                    min_val = min(importance_all[i, c, f], importance_all[j, c, f])
                    pairwise_mins.append(min_val)
            
            # 求平均
            final_scores[c, f] = np.mean(pairwise_mins)
        
        # 得到该通道的特征排序（降序）
        rankings[c, :] = np.argsort(-final_scores[c, :])
    
    return final_scores, rankings

# 全集输入
test_data = [*[x_all_subject[:, i] for i in range(x_all_subject.shape[1])], x_all_subject_peri]












# ========== 主程序：多模型稳定性分析 ==========
print("=" * 80)
print("开始多模型稳定性分析")
print("=" * 80)

# 获取训练文件夹
training_folders = get_training_folders(metrics_dir, NUM_TRAINING_RUNS)
print(f"\n找到 {len(training_folders)} 个训练文件夹:")
for i, folder in enumerate(training_folders):
    print(f"  {i+1}. {os.path.basename(folder)}")

# 收集所有模型的重要性
importance_all_models = []  # 将存储形状为(TOTAL_MODELS, 8, 40)的数组

model_count = 0
for folder_idx, folder in enumerate(training_folders):
    folder_name = os.path.basename(folder)
    print(f"\n处理训练 {folder_idx+1}/{len(training_folders)}: {folder_name}")
    
    for fold in range(1, NUM_FOLDS + 1):
        model_count += 1
        print(f"  Fold {fold}/{NUM_FOLDS} (模型 {model_count}/{TOTAL_MODELS})...", end=" ")
        
        # 构造模型路径
        model_filename = f'MT_CNN_all_features-weight_AV-fold{fold:02d}.keras'
        model_path = os.path.join(model_dir, model_filename)
        
        if not os.path.exists(model_path):
            print(f"警告：模型文件不存在: {model_path}")
            continue
        
        try:
            # 计算该模型的重要性
            importance = compute_importance_for_model(
                model_path, test_data, y_a_all_subject, y_v_all_subject
            )
            if importance is not None:
                importance_all_models.append(importance)
                print("完成")
            else:
                print("跳过（模型层不兼容）")
        except Exception as e:
            print(f"错误: {str(e)}")

# 转换为numpy数组
importance_all_models = np.array(importance_all_models)  # (M, 8, 40)
print(f"\n成功加载 {importance_all_models.shape[0]} 个模型的重要性数据")
print(f"重要性数据形状: {importance_all_models.shape}")

# 计算稳定性加权重要性
final_scores, rankings = compute_stability_weighted_importance(importance_all_models)

# ========== 输出结果 ==========
print("\n" + "=" * 80)
print("稳定性加权特征重要性结果")
print("=" * 80)

np.set_printoptions(precision=6, suppress=True)

for c in range(8):
    print(f"\n通道 {c}:")
    print(f"  最终得分: {final_scores[c, :]}")
    print(f"  排序索引: {rankings[c, :]}")
    print(f"  Top-5特征: {rankings[c, :5]} (得分: {final_scores[c, rankings[c, :5]]})")
    print("-" * 80)

# 保存结果
save_path = os.path.join(metrics_dir, 'stability_weighted_importance.npz')
np.savez(save_path,
         final_scores=final_scores,
         rankings=rankings,
         importance_all=importance_all_models,
         num_models=importance_all_models.shape[0])
print(f"\n结果已保存到: {save_path}")

print("\n" + "=" * 80)
print("分析完成！")
print("=" * 80)