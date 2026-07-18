from data_load import load_data, load_data_peri, load_data_peri_add
from train import train
from utils import print_results
import os
import numpy as np
import pandas as pd
# ===================== 添加到 main.py 头部作为工具函数 =====================
import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

def get_clean_baseline_data(x_eeg, x_peri, mode, eeg_names, peri_order):
    """
    工具函数：根据模式提取有效通道，剔除零值，并展平拼接。
    返回: 
        x_final: 清洗并拼接后的数据 [Samples, Total_Features]
        x_dummy: 全0的占位数据 (用于适配双输入接口)
        new_input_dim: 新的特征维度 (Int)
    """
    modes_config = {
        'MI': {
            'peri': ['Resp', 'EOG_v', 'EOG_h', 'Pleth'],
            'eeg': ['C4', 'PO3', 'FC1', 'CP1', 'P4', 'O2', 'P3', 'Oz']
        },
        'P': {
            'peri': ['EOG_v', 'EOG_h', 'EMG_z', 'GSR'],
            'eeg': ['PO4', 'CP2', 'P4', 'Fz', 'CP1', 'P3', 'O2', 'C3']
        },
        'H': {
            'peri': ['GSR', 'EOG_h', 'EMG_z', 'EOG_v'],
            'eeg': ['F8', 'O2', 'Fp1', 'P8', 'P7', 'T8', 'Oz', 'AF3']
        }
    }

    
    if mode not in modes_config:
        print(f"[WARN] 模式 {mode} 不存在，返回原始数据")
        return x_eeg, x_peri, x_eeg.shape[1:]

    config = modes_config[mode]
    
    # 构建 EEG 映射图
    ch_map = -np.ones((8, 9), dtype=int)
    ch_map[0] = [-1, -1, 1, 0, -1, 16, 17, -1, -1]
    ch_map[1] = [3, -1, 2, -1, 18, -1, 19, -1, 20]
    ch_map[2] = [-1, 4, -1, 5, -1, 22, -1, 21, -1]
    ch_map[3] = [7, -1, 6, -1, 23, -1, 24, -1, 25]
    ch_map[4] = [-1, 8, -1, 9, -1, 27, -1, 26, -1]
    ch_map[5] = [11, -1, 10, -1, 15, -1, 28, -1, 29]
    ch_map[6] = [-1, -1, -1, 12, -1, 30, -1, -1, -1]
    ch_map[7] = [-1, -1, -1, 13, 14, 31, -1, -1, -1]

    # --- 1. 提取 EEG ---
    # 确保移除维度为1的轴: [Samples, 1, 8, 9, 4] -> [Samples, 8, 9, 4]
    if x_eeg.ndim == 5 and x_eeg.shape[1] == 1:
        x_eeg_temp = x_eeg[:, 0, :, :, :]
    else:
        x_eeg_temp = x_eeg

    eeg_list = []
    print(f"[Baseline] 提取 EEG 通道: {config['eeg']}")
    for name in config['eeg']:
        if name in eeg_names:
            idx = eeg_names.index(name)
            pos = np.argwhere(ch_map == idx)
            if len(pos) > 0:
                r, c = pos[0]
                # 获取该位置所有频段特征 [Samples, 4]
                eeg_list.append(x_eeg_temp[:, r, c, :])
    
    if not eeg_list: raise ValueError("无有效EEG通道")
    x_eeg_flat = np.concatenate(eeg_list, axis=1) # [Samples, N_eeg*4]

    # --- 2. 提取 Peri ---
    peri_list = []
    print(f"[Baseline] 提取 Peri 通道: {config['peri']}")
    for name in config['peri']:
        for i, ref in enumerate(peri_order):
            if name.lower() == ref.lower():
                # 每个外周通道8个特征
                peri_list.append(x_peri[:, i*8 : (i+1)*8])
                break
    
    if peri_list:
        x_peri_flat = np.concatenate(peri_list, axis=1)
    else:
        x_peri_flat = np.zeros((x_peri.shape[0], 0))

    # --- 3. 拼接 ---
    x_final = np.concatenate([x_eeg_flat, x_peri_flat], axis=1)
    total_dim = x_final.shape[1]
    
    # 创建 Dummy 用于兼容双输入
    x_dummy = np.zeros((x_final.shape[0], 1))
    
    return x_final, x_dummy, (total_dim,)




# specify dataset and model dirs
dataset_dir = './eegemotion_new/data/'  # path of the folder with PSD_s and DE_s files
model_dir = './eegemotion_new/result/model'  # path where the model and metrics will be stored
metrics_dir = './eegemotion_new/result/metric'  # path to the folder were all metrics will be stored

data_peri_dir = './eegemotion_new/data_test/'
data_peri_dir_add = './eegemotion_new/all_features/'

img_size = img_rows, img_cols, num_chan = 8, 9, 8 # matrix shape of input data
number_of_inputs = 1  # how many frames is taken into account during one pass

features_type = 'multi'  # 'PSD', 'DE' or 'multi' be carefull with num_chan
num_classes = 2  # number of classes of input data
# frames_per_subject = 4800  # how many frames per one subject

frames_per_subject = 4800  # how many frames per one subject


seed = 42  # random seed

dropout_rate = 0.3
model_name = 'MT_CNN'  # will be a filename part
lr_decay_factor = 0.5  # multiplixity factor of lr, where it's stucked in th plateu
lr_decay_patience = 5  # how many epochs without prgress before lr_decay
epochs_n = 200 # maximum number of epochs
verbose = 0  # 0, 1 or 2

n_features = 40

subject_n = 32

# task = 'arousal'  # 'valence', 'arousal' or 'multi'
fine_tuning = False  # fine tune to all subjects specifically



# x_all_subject_peri = load_data_peri(data_peri_dir, subject_n=32, features_type='multi') #[32*40*120, 16] ([sub*trial*segment, channel*feature)

x_all_subject_peri = load_data_peri_add(data_peri_dir_add, n_features, subject_n, features_type) #[32*40*120, 16] ([sub*trial*segment, channel*feature)

# x_all_subject_peri = np.concatenate((x_all_subject_peri, x_all_subject_peri_add), axis=-1)

# x_all_subject_peri = x_all_subject_peri.reshape(-1, 40*8)


print("peri shape : ", x_all_subject_peri.shape)   ##[32*40*120, 40)] ([sub*trial*segment, channel*feature)

y_a_all_subject, y_v_all_subject, x_all_subject, all_subject_id = \
    load_data(dataset_dir, subject_n, img_size, number_of_inputs, features_type, num_classes, frames_per_subject, seed)


    # print(y_a_all_subject.shape)  #[32*40*120,2]  ([sub*trial*segment,one_hot])
    # print(y_v_all_subject.shape)  #[32*40*120,2]  ([sub*trial*segment,one_hot])
    # print(x_all_subject.shape)   #[32*40*120, 1, 8, 9, 4] ([sub*trial*segment, 1, 电极分布, frequency_domain])
    # print(all_subject_id.shape)#[32*40*120]

    
# 验证第0维是否对齐
if x_all_subject_peri.shape[0] != x_all_subject.shape[0]:
    raise ValueError(f"第0维不对齐: peri的维度0为{x_all_subject_peri.shape[0]}, eeg的维度0为{x_all_subject.shape[0]}")
print("第0维对齐成功！")
print("peri shape : ", x_all_subject_peri.shape) 

print("eeg shape : ", x_all_subject.shape) 

# ==============================================================================
#  置零测试配置 (Ablation Study / Zeroing Test)
# ==============================================================================

# 1. 设置当前测试模式: 可选 'H', 'MI', 'P', 或 None (不进行置零)
# ===================== 控制开关 =====================
current_mode = None       # 'H', 'MI', 'P'
USE_BASELINE_FLATTEN = False # True: 删除零通道; False: 原始置零
# ====================================================

# 2. 定义EEG通道映射 (根据提供的 mask map)
def build_eeg_mask_map(Y=8, X=9):
    ch_map = -np.ones((Y, X), dtype=int)
    ch_map[0] = [-1, -1, 1, 0, -1, 16, 17, -1, -1]
    ch_map[1] = [3, -1, 2, -1, 18, -1, 19, -1, 20]
    ch_map[2] = [-1, 4, -1, 5, -1, 22, -1, 21, -1]
    ch_map[3] = [7, -1, 6, -1, 23, -1, 24, -1, 25]
    ch_map[4] = [-1, 8, -1, 9, -1, 27, -1, 26, -1]
    ch_map[5] = [11, -1, 10, -1, 15, -1, 28, -1, 29]
    ch_map[6] = [-1, -1, -1, 12, -1, 30, -1, -1, -1]
    ch_map[7] = [-1, -1, -1, 13, 14, 31, -1, -1, -1]
    return ch_map

# 3. 定义通道名称列表
# EEG 顺序 (DEAP 32通道)
eeg_names = [
    'Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1', 'P3', 'P7',
    'PO3', 'O1', 'Oz', 'Pz', 'Fp2', 'AF4', 'Fz', 'F4', 'F8', 'FC6', 'FC2', 'Cz', 
    'C4', 'T8', 'CP6', 'CP2', 'P4', 'P8', 'PO4', 'O2'
]

# 外周通道顺序 (基于 DEAP 标准顺序假设)
# 注意：请务必核对你的 load_data_peri_add 是否按此顺序加载数据
# DEAP 原生顺序通常为: 1.hEOG, 2.vEOG, 3.zEMG, 4.tEMG, 5.GSR, 6.Resp, 7.Pleth, 8.Temp
peri_order = ['EOG_h', 'EOG_v', 'EMG_z', 'EMG_t', 'GSR', 'Resp', 'Pleth', 'Temp']

# 4. 定义三种模式的保留通道
modes_config = {
    'MI': {
        'peri': ['Resp', 'EOG_v', 'EOG_h', 'Pleth'],
        'eeg': ['C4', 'PO3', 'FC1', 'CP1', 'P4', 'O2', 'P3', 'Oz']
    },
    'P': {
        'peri': ['EOG_v', 'EOG_h', 'EMG_z', 'GSR'],
        'eeg': ['PO4', 'CP2', 'P4', 'Fz', 'CP1', 'P3', 'O2', 'C3']
    },
    'H': {
        'peri': ['GSR', 'EOG_h', 'EMG_z', 'EOG_v'],
        'eeg': ['F8', 'O2', 'Fp1', 'P8', 'P7', 'T8', 'Oz', 'AF3']
    }
}



if current_mode in modes_config:
    print(f"\n[INFO] 执行置零测试: 模式 {current_mode}")
    config = modes_config[current_mode]
    
    # --- 处理 EEG ---
    ch_map = build_eeg_mask_map()
    eeg_mask = np.zeros((8, 9)) # 空间掩码
    
    print(f"保留 EEG 通道: {config['eeg']}")
    for name in config['eeg']:
        if name in eeg_names:
            idx = eeg_names.index(name)
            coords = np.where(ch_map == idx)
            eeg_mask[coords] = 1
        else:
            print(f"[WARN] EEG通道 {name} 未在名称列表中找到")
            
    # 扩展掩码维度以匹配 x_all_subject (Samples, 1, 8, 9, 4)
    # 变成 (1, 1, 8, 9, 1) 以便进行广播乘法
    eeg_mask_broad = eeg_mask.reshape(1, 1, 8, 9, 1)
    x_all_subject = x_all_subject * eeg_mask_broad
    print("EEG 数据已应用掩码。")

    # --- 处理 外周信号 (Peri) ---

    n_peri_channels = 8
    n_feat_per_chan = 8
    peri_mask = np.zeros(n_peri_channels * n_feat_per_chan)
    
    print(f"保留外周通道: {config['peri']}")
    for name in config['peri']:
        # 查找匹配的通道索引 (不区分大小写)
        matched = False
        for i, ref_name in enumerate(peri_order):
            if name.lower() == ref_name.lower():
                start_idx = i * n_feat_per_chan
                end_idx = start_idx + n_feat_per_chan
                peri_mask[start_idx:end_idx] = 1
                matched = True
                break
        if not matched:
            print(f"[WARN] 外周通道 {name} 未在 peri_order 中找到，请检查拼写或顺序定义。")
            
    # 应用掩码到外周数据
  
    if x_all_subject_peri.shape[-1] == len(peri_mask):
        x_all_subject_peri = x_all_subject_peri * peri_mask
        print("外周数据已应用掩码。")
    else:
        print(f"[ERROR] 外周数据特征维度 ({x_all_subject_peri.shape[-1]}) 与掩码长度 ({len(peri_mask)}) 不匹配，跳过外周置零。")

else:
    print("\n[INFO] 未启用置零测试 (Mode None)，使用全量数据。")

# ==============================================================================


if USE_BASELINE_FLATTEN and current_mode:
    print(f"\n[INFO] 启用基准测试模式: {current_mode} (剔除零通道 -> MLP)")
    
    # 1. 调用刚才添加的辅助函数清洗数据
    x_all_subject, x_all_subject_peri, img_size = get_clean_baseline_data(
        x_all_subject, x_all_subject_peri, current_mode, eeg_names, peri_order
    )
    
    print(f"数据清洗完毕: Input Shape {x_all_subject.shape}, Img Size Param {img_size}")




# =================================================================
# 以上是你 main.py 原本加载数据和预处理的代码，保持不变
# =================================================================

print("\n==================================================")
print("🚀 启动大型消融实验管线 (自动连跑)")
print("==================================================\n")

# 1. 跑多任务 (Multi-task) 的消融基线与变体
ablation_models = [
    # # ==========================================
    # # 阶段零：经典/外部多模态对比基线 (Baselines)
    # # ==========================================
    # 'bimodal_lstm',    # 经典的双模态 LSTM 时序特征提取基线
    # 'TF_CRNN',         # 时频域卷积循环神经网络 (经典 EEG 情感计算基线)
    # 'DCCA',            # 深度典型相关分析 (探索脑体信号的深层线性相关映射)
    # 'DCCA_AM',         # 改进版 DCCA (结合注意力机制或特征自适应调整)

    # # ==========================================
    # # 第一阶段：核心基线与宏观结构证明 (Ablation)
    # # ==========================================
    #'Vanilla_PAM',     # 彻底的基线：无前期脑体耦合 (纯映射) + 后端朴素拼接 (Concat)

    # # ==========================================
    # # 第二阶段：前端机制消融 (脑体耦合模块内部结构)
    # # ==========================================
    'NoCross',         # 阻断跨模态注意力 (Cross-Attention 传递的信息强制清零)
    #'NoGate',          # 阻断局部门控机制 (Gate 强制全开为 1.0)
    #'SymmetricGate',   # 对称耦合：外周信号也保留残差写回 (用于证明“非对称的主从架构”压制噪声更优)
    
    # # ==========================================
    # # 第三阶段：后端机制消融 (多模态特征融合策略)
    # # ==========================================
    #'Concat',          # 保持前端完整耦合，但后端退化为普通拼接 (证明启发式融合的必要性)
    #'FusionAdd',       # 保持前端完整耦合，但后端退化为元素级相加


    # # ==========================================
    # # 最终完整版模型 (Ours)
    # # ==========================================
    #'Ours'             # 纯净完整版：纯跨模态更新 + 非对称写回 + 后端启发式交互融合
]



# 2. 定义你要跑的单任务
target_tasks = ['arousal','valence']
# 💡 新增：用于收集所有模型最终成绩的列表
final_summary_records = []
# 3. 双重循环：遍历任务 -> 遍历模型
for current_task in target_tasks:
    for current_model in ablation_models:
        
        # 动态生成保存文件名，例如: Vanilla_PAM_Arousal
        save_name = f"{current_model}_{current_task.capitalize()}"
        
        print(f"\n>>> 正在训练模型: {current_model} | 任务: {current_task.upper()} <<<")
        train(
            x_all_subject, x_all_subject_peri, y_a_all_subject, y_v_all_subject, all_subject_id, subject_n,
            dropout_rate, number_of_inputs, model_dir, metrics_dir, 
            save_name,       # <--- 传给 train() 用于保存文件和决定模式
            img_size, lr_decay_factor, lr_decay_patience, epochs_n, seed, verbose, 
            current_task,    # <--- 'arousal' 或 'valence'
            fine_tuning
        )

# --- 开始提取数据 ---
        csv_path = os.path.join(metrics_dir, f'{save_name}_AllFolds_Details.csv')
        if os.path.exists(csv_path):
            df_results = pd.read_csv(csv_path)
            
            # 提取所有核心指标的均值
            res = {
                'Model': current_model,
                'Task': current_task.capitalize(),
                'V_Acc': df_results['Valence_Acc(%)'].mean(),
                'V_F1':  df_results['Valence_F1'].mean(),
                'V_AUC': df_results['Valence_AUC'].mean(),
                'A_Acc': df_results['Arousal_Acc(%)'].mean(),
                'A_F1':  df_results['Arousal_F1'].mean(),
                'A_AUC': df_results['Arousal_AUC'].mean(),
            }
            final_summary_records.append(res)










# # =================================================================
# # 🌟 新增：跑完原有消融后，用多个不同种子跑特定模型（鲁棒性测试）
# # =================================================================
# additional_seeds = [42, 7]  # 👈 在这里填入你想遍历的所有种子
# special_model = 'NoSelf_Baseline'

# print("\n" + "★" * 65)
# print(f"🌱 启动附加鲁棒性测试: 遍历多个新种子 {additional_seeds} 训练 {special_model}")
# print("★" * 65)

# for current_task in target_tasks:
#     for current_seed in additional_seeds:
        
#         # 为了防止互相覆盖，保存文件名动态加上具体的 Seed 标识
#         save_name_new_seed = f"{special_model}_{current_task.capitalize()}_Seed{current_seed}"
        
#         print(f"\n>>> 正在训练模型: {special_model} | 任务: {current_task.upper()} | 当前种子: {current_seed} <<<")
#         train(
#             x_all_subject, x_all_subject_peri, y_a_all_subject, y_v_all_subject, all_subject_id, subject_n,
#             dropout_rate, number_of_inputs, model_dir, metrics_dir, 
#             save_name_new_seed,  
#             img_size, lr_decay_factor, lr_decay_patience, epochs_n, 
#             current_seed,       # <--- 关键修改：动态传入当前遍历的种子
#             verbose, current_task, fine_tuning
#         )

#         # 读取当前种子的成绩并追加到最终的 summary 里
#         csv_path = os.path.join(metrics_dir, f'{save_name_new_seed}_AllFolds_Details.csv')
#         if os.path.exists(csv_path):
#             df_results = pd.read_csv(csv_path)
#             mean_val = df_results['Valence_Acc(%)'].mean()
#             mean_aro = df_results['Arousal_Acc(%)'].mean()
            
#             final_summary_records.append({
#                 'Model': f"{special_model} (S{current_seed})", # 👈 名字里打上对应的种子标记
#                 'Task': current_task.capitalize(),
#                 'Valence_Acc': mean_val,
#                 'Arousal_Acc': mean_aro
#             })


# 💡 终极汇总表打印 (升级版：更宽、更全面)
print("\n\n" + "★" * 115)
print(f"🏆 实验全部运行完毕！多指标终极汇总表如下：")
print("★" * 115)
# 表头设计
header = f"| {'Model':<15} | {'Task':<10} | {'V-Acc (%)':<10} | {'V-F1':<8} | {'V-AUC':<8} | {'A-Acc (%)':<10} | {'A-F1':<8} | {'A-AUC':<8} |"
print(header)
print("-" * 115)

for r in final_summary_records:
    line = (f"| {r['Model']:<15} | {r['Task']:<10} | "
            f"{r['V_Acc']:<10.2f} | {r['V_F1']:<8.4f} | {r['V_AUC']:<8.4f} | "
            f"{r['A_Acc']:<10.2f} | {r['A_F1']:<8.4f} | {r['A_AUC']:<8.4f} |")
    print(line)
    
print("★" * 115)


