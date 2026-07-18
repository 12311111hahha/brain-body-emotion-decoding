# compute_h.py
import os
import gc
import itertools
import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm
from tensorflow.keras import mixed_precision
from tensorflow.keras.models import load_model, Model

# ==================== 0. 环境与配置 ====================

os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'

# 尝试导入自定义模块
try:
    from cross_dim_coupling import (
        compute_H_j_cross_peri_interaction, # [UPDATED] 引入总交互耦合计算
        compute_H_j_cross_roi_interaction,  # [UPDATED] 引入总交互耦合计算
        compute_H_jk_cross_peri,
        compute_H_jk_cross_roi,
        compute_H_jk_cross_peri_roi
    )
    CROSS_DIM_AVAILABLE = True
except ImportError:
    print("Warning: 'cross_dim_coupling.py' incomplete or missing. Cross-dimension analysis will be skipped.")
    CROSS_DIM_AVAILABLE = False

try:
    from data_load import load_data, load_data_peri_add
    from model import (
        LearnablePositionalEncoding, build_eeg_mask_map, map_eeg_to_grid,
        extract_eeg_channels, create_base_network, create_peri_network,
        cross_modal_attention, create_MT_CNN
    )
except ImportError:
    print("Error: Custom modules (data_load, model) not found.")
    exit()

# GPU 设置
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        policy = mixed_precision.Policy('mixed_float16')
        mixed_precision.set_global_policy(policy)
        print(">>> Mixed Precision Enabled (float16).")
    except Exception as e:
        print(f">>> GPU Setup Error: {e}")

# ==================== 1. 全局常量定义 ====================

CHANNEL_ORDER = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", 
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz", 
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz", 
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2"
]
CHANNEL_NAME_TO_IDX = {name: i for i, name in enumerate(CHANNEL_ORDER)}

roi8_emotion_midline_split = {
    "L_Frontal":        ["Fp1","AF3","F3","F7"],
    "R_Frontal":        ["Fp2","AF4","F4","F8"],
    "L_CentroTemporal": ["FC5","FC1","C3","T7"],
    "R_CentroTemporal": ["FC6","FC2","C4","T8"],
    "L_Posterior":      ["CP5","CP1","P3","P7","PO3","O1"],
    "R_Posterior":      ["CP6","CP2","P4","P8","PO4","O2"],
    "Midline_Anterior": ["Fz","Cz"],
    "Midline_Posterior": ["Pz","Oz"],
}
PERI_NAMES = ['EOG_h', 'EOG_v', 'EMG_z', 'EMG_t', 'GSR', 'Resp', 'Pleth', 'Temp']
ROI_NAMES = list(roi8_emotion_midline_split.keys())

EEG_CH_MAP = build_eeg_mask_map()
EEG_CH_POS = {}
for ch in range(32):
    ys, xs = np.where(EEG_CH_MAP == ch)
    if len(ys) == 1:
        EEG_CH_POS[ch] = (int(ys[0]), int(xs[0]))

def get_roi_indices(roi_name):
    names = roi8_emotion_midline_split[roi_name]
    return [CHANNEL_NAME_TO_IDX[n] for n in names if n in CHANNEL_NAME_TO_IDX]

# ==================== 2. 模型工具 ====================

def load_custom_model(path):
    print(f">>> Loading Model: {os.path.basename(path)}")
    custom_objects = {
        'LearnablePositionalEncoding': LearnablePositionalEncoding, 
        'build_eeg_mask_map': build_eeg_mask_map,
        'map_eeg_to_grid': map_eeg_to_grid, 
        'extract_eeg_channels': extract_eeg_channels,
        'create_base_network': create_base_network, 
        'create_peri_network': create_peri_network,
        'cross_modal_attention': cross_modal_attention, 
        'create_MT_CNN': create_MT_CNN
    }
    return load_model(path, compile=False, custom_objects=custom_objects)

def get_predict_model(full_model, target_head=None):
    layer_names = [l.name for l in full_model.layers]
    output_layer_name = None
    if target_head and target_head in layer_names:
        output_layer_name = target_head
    elif 'logits_v' in layer_names:
        output_layer_name = 'logits_v'
    elif 'logits' in layer_names:
        output_layer_name = 'logits'
    else:
        return full_model
    return Model(inputs=full_model.inputs, outputs=full_model.get_layer(output_layer_name).output)

@tf.function(experimental_relax_shapes=True)
def fast_predict_step(model, eeg, peri):
    out = model([eeg, peri], training=False)
    return out[:, 1] - out[:, 0]

def safe_predict(model, eeg_in, peri_in, batch_size=1024):
    ds = tf.data.Dataset.from_tensor_slices((eeg_in, peri_in))
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    results = []
    for batch_e, batch_p in ds:
        res = fast_predict_step(model, batch_e, batch_p)
        results.append(res.numpy())
    return np.concatenate(results)

# ==================== 3. H-Stats 计算核心 ====================

def get_F_j_peri(ch_idx, out_i, in_i, eeg_all, peri_all, predict_fn, F0):
    O, M = len(out_i), len(in_i)
    idx_out = np.repeat(out_i, M); idx_in = np.tile(in_i, O)
    eeg_in = eeg_all[idx_in]; peri_in = peri_all[idx_in].copy()
    s, e = ch_idx * 8, (ch_idx + 1) * 8
    peri_in[:, s:e] = peri_all[idx_out, s:e]
    preds = predict_fn(eeg_in, peri_in)
    return (preds - F0).reshape(O, M).mean(axis=1)

def get_F_not_j_peri(ch_idx, out_i, in_i, eeg_all, peri_all, predict_fn, F0):
    O, M = len(out_i), len(in_i)
    idx_out = np.repeat(out_i, M); idx_in = np.tile(in_i, O)
    eeg_input = eeg_all[idx_out]; peri_input = peri_all[idx_out].copy()
    s, e = ch_idx * 8, (ch_idx + 1) * 8
    peri_input[:, s:e] = peri_all[idx_in, s:e]
    preds = predict_fn(eeg_input, peri_input)
    return (preds - F0).reshape(O, M).mean(axis=1)

def get_F_j_roi(roi_idxs, out_i, in_i, eeg_all, peri_all, predict_fn, F0):
    O, M = len(out_i), len(in_i)
    idx_out = np.repeat(out_i, M); idx_in = np.tile(in_i, O)
    peri_in = peri_all[idx_in]; eeg_in = eeg_all[idx_in].copy()
    for ch in roi_idxs:
        y, x = EEG_CH_POS[ch]
        eeg_in[:, y, x, :] = eeg_all[idx_out, y, x, :]
    preds = predict_fn(eeg_in, peri_in)
    return (preds - F0).reshape(O, M).mean(axis=1)

def get_F_not_j_roi(roi_idxs, out_i, in_i, eeg_all, peri_all, predict_fn, F0):
    O, M = len(out_i), len(in_i)
    idx_out = np.repeat(out_i, M); idx_in = np.tile(in_i, O)
    peri_input = peri_all[idx_out]; eeg_input = eeg_all[idx_out].copy()
    for ch in roi_idxs:
        y, x = EEG_CH_POS[ch]
        eeg_input[:, y, x, :] = eeg_all[idx_in, y, x, :]
    preds = predict_fn(eeg_input, peri_input)
    return (preds - F0).reshape(O, M).mean(axis=1)

def get_F_jk_peri(ch_idxs, out_i, in_i, eeg_all, peri_all, predict_fn, F0):
    O, M = len(out_i), len(in_i)
    idx_out = np.repeat(out_i, M); idx_in = np.tile(in_i, O)
    eeg_in = eeg_all[idx_in]; peri_in = peri_all[idx_in].copy()
    for ch in ch_idxs:
        peri_in[:, ch*8:(ch+1)*8] = peri_all[idx_out, ch*8:(ch+1)*8]
    preds = predict_fn(eeg_in, peri_in)
    return (preds - F0).reshape(O, M).mean(axis=1)

def get_F_jk_roi(roi_idxs_all, out_i, in_i, eeg_all, peri_all, predict_fn, F0):
    O, M = len(out_i), len(in_i)
    idx_out = np.repeat(out_i, M); idx_in = np.tile(in_i, O)
    peri_in = peri_all[idx_in]; eeg_in = eeg_all[idx_in].copy()
    for ch in roi_idxs_all:
        y, x = EEG_CH_POS[ch]
        eeg_in[:, y, x, :] = eeg_all[idx_out, y, x, :]
    preds = predict_fn(eeg_in, peri_in)
    return (preds - F0).reshape(O, M).mean(axis=1)

def get_F_jk_peri_roi(p_idx, r_idxs, out_i, in_i, eeg_all, peri_all, predict_fn, F0):
    O, M = len(out_i), len(in_i)
    idx_out = np.repeat(out_i, M); idx_in = np.tile(in_i, O)
    eeg_in = eeg_all[idx_in].copy(); peri_in = peri_all[idx_in].copy()
    peri_in[:, p_idx*8:(p_idx+1)*8] = peri_all[idx_out, p_idx*8:(p_idx+1)*8]
    for ch in r_idxs:
        y, x = EEG_CH_POS[ch]
        eeg_in[:, y, x, :] = eeg_all[idx_out, y, x, :]
    preds = predict_fn(eeg_in, peri_in)
    return (preds - F0).reshape(O, M).mean(axis=1)

# ==================== 4. 统计结果生成函数 (不直接保存) ====================
def compute_h_stats(model_path, model_label, eeg_all, peri_all, 
                   n_outer, n_inner, n_repeats, target_head=None):
    """
    计算 H1/H2 统计量
    [Reviewer 2 Correction]: 加入了与 cross_dim_coupling 一致的动态阈值过滤 (Sigmoid Damping)。
    """
    print(f"\n{'='*20} Computing H-Stats (w/ Adaptive Damping): {model_label} {'='*20}")
    
    # 1. 加载模型
    full_model = load_custom_model(model_path)
    viz_model = get_predict_model(full_model, target_head)
    
    def predict_fn(e, p):
        return safe_predict(viz_model, e, p)

    # 2. 全局基准计算 (Global Baseline)
    # 这是计算 Damping Factor 的关键参考系
    preds_all = predict_fn(eeg_all, peri_all)
    F0 = preds_all.mean()
    F_centered_all = preds_all - F0
    
    # [新增] 全局标准差：模型在整个数据集上的波动幅度
    # +1e-9 防止完全平坦的模型导致除零
    GLOBAL_STD = np.std(preds_all) + 1e-9
    
    # [新增] 动态阈值参数 (Methodological Consistency)
    DYNAMIC_THRESHOLD = 0.05  # 5% 的信噪比拐点
    K_STEEPNESS = 20.0        # Sigmoid 陡峭度

    # 辅助函数：计算自适应阻尼系数
    def get_damping(interaction_vec):
        """
        根据交互项的波动强度 vs 全局波动强度，计算抑制系数。
        """
        # 计算当前交互项的绝对波动强度
        feat_std = np.std(interaction_vec)
        
        # 计算相对比率 (Signal-to-Global-Noise Ratio)
        ratio = feat_std / GLOBAL_STD
        
        # Sigmoid 抑制函数
        # ratio > 0.05 -> damping 接近 1 (保留)
        # ratio < 0.05 -> damping 迅速下降 (抑制)
        damping = 1.0 / (1.0 + np.exp(-K_STEEPNESS * (ratio - DYNAMIC_THRESHOLD)))
        return damping

    raw_results = {
        'peri_h1': {p: [] for p in range(8)},
        'roi_h1': {r: [] for r in ROI_NAMES},
        'peri_peri_h2': {},
        'roi_roi_h2': {},
        'peri_roi_h2': {}
    }

    rng = np.random.default_rng(42)
    indices = np.arange(len(eeg_all))
    
    # 开始采样循环
    for rep in tqdm(range(n_repeats), desc="Sampling Loop"):
        out_i = rng.choice(indices, n_outer, replace=False)
        in_i = rng.choice(indices, n_inner, replace=False)
        
        # F_x: 局部样本的总变异 (Centered)
        F_x = F_centered_all[out_i]
        
        # Friedman's H 的分母 (局部总方差)
        denom_total = np.sum(F_x**2) + 1e-12
        
        cache_peri = {}; cache_roi = {}
        
        # ==================== H1 Peri (Total Interaction) ====================
        for p in range(8):
            # 1. 计算各项
            F_j = get_F_j_peri(p, out_i, in_i, eeg_all, peri_all, predict_fn, F0)
            cache_peri[p] = F_j # 缓存主效应供 H2 使用
            F_not_j = get_F_not_j_peri(p, out_i, in_i, eeg_all, peri_all, predict_fn, F0)
            
            # 2. 构造交互向量 (Total Interaction: Full - Main - Complement)
            # 这代表特征 j 包含的所有交互信息
            interaction_vec = F_x - F_j - F_not_j
            
            # 3. 计算原始 H 值
            h_raw = np.sqrt(np.sum(interaction_vec**2) / denom_total)
            
            # 4. 应用动态阻尼
            damping = get_damping(interaction_vec)
            raw_results['peri_h1'][p].append(h_raw * damping)

        # ==================== H1 ROI (Total Interaction) ====================
        for r in ROI_NAMES:
            ridx = get_roi_indices(r)
            F_r = get_F_j_roi(ridx, out_i, in_i, eeg_all, peri_all, predict_fn, F0)
            cache_roi[r] = F_r
            F_not_r = get_F_not_j_roi(ridx, out_i, in_i, eeg_all, peri_all, predict_fn, F0)
            
            interaction_vec = F_x - F_r - F_not_r
            h_raw = np.sqrt(np.sum(interaction_vec**2) / denom_total)
            
            damping = get_damping(interaction_vec)
            raw_results['roi_h1'][r].append(h_raw * damping)
            
        # ==================== H2 Peri-Peri (Pure Interaction) ====================
        for p1, p2 in itertools.combinations(range(8), 2):
            F_12 = get_F_jk_peri([p1, p2], out_i, in_i, eeg_all, peri_all, predict_fn, F0)
            
            # 二阶纯交互: Joint - Main(1) - Main(2)
            interaction_vec = F_12 - cache_peri[p1] - cache_peri[p2]
            
            # 分母: 这里使用的是联合效应的能量 (Local Denominator)
            denom_local = np.sum(F_12**2) + 1e-12
            h_raw = np.sqrt(np.sum(interaction_vec**2) / denom_local)
            
            damping = get_damping(interaction_vec)
            raw_results['peri_peri_h2'].setdefault((p1, p2), []).append(h_raw * damping)
            
        # ==================== H2 ROI-ROI (Pure Interaction) ====================
        for r1, r2 in itertools.combinations(ROI_NAMES, 2):
            idx_all = list(set(get_roi_indices(r1)) | set(get_roi_indices(r2)))
            F_12 = get_F_jk_roi(idx_all, out_i, in_i, eeg_all, peri_all, predict_fn, F0)
            
            interaction_vec = F_12 - cache_roi[r1] - cache_roi[r2]
            
            denom_local = np.sum(F_12**2) + 1e-12
            h_raw = np.sqrt(np.sum(interaction_vec**2) / denom_local)
            
            damping = get_damping(interaction_vec)
            raw_results['roi_roi_h2'].setdefault((r1, r2), []).append(h_raw * damping)
            
        # ==================== H2 Peri-ROI (Pure Interaction) ====================
        for p, r in itertools.product(range(8), ROI_NAMES):
            ridx = get_roi_indices(r)
            F_pr = get_F_jk_peri_roi(p, ridx, out_i, in_i, eeg_all, peri_all, predict_fn, F0)
            
            interaction_vec = F_pr - cache_peri[p] - cache_roi[r]
            
            denom_local = np.sum(F_pr**2) + 1e-12
            h_raw = np.sqrt(np.sum(interaction_vec**2) / denom_local)
            
            damping = get_damping(interaction_vec)
            raw_results['peri_roi_h2'].setdefault((PERI_NAMES[p], r), []).append(h_raw * damping)

        # 垃圾回收防止显存溢出
        if rep % 2 == 0: gc.collect()
    
    # ==================== 结果整理 (DataFrame Construction) ====================
    output_dfs = {}

    def build_df_vector(data_dict, names):
        means, stds = [], []
        for n in names:
            idx = n if n in data_dict else names.index(n)
            vals = data_dict[idx]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        return pd.DataFrame({'Name': names, 'H1_Mean': means, 'H1_Std': stds})

    output_dfs['H1_Peri'] = build_df_vector(raw_results['peri_h1'], PERI_NAMES)
    output_dfs['H1_ROI'] = build_df_vector(raw_results['roi_h1'], ROI_NAMES)

    def build_matrix(data_dict, row_names, col_names, symmetric=False):
        df_mean = pd.DataFrame(0.0, index=row_names, columns=col_names)
        df_std = pd.DataFrame(0.0, index=row_names, columns=col_names)
        for r_idx, r_name in enumerate(row_names):
            c_start = r_idx + 1 if symmetric else 0
            for c_idx in range(c_start, len(col_names)):
                c_name = col_names[c_idx]
                key_candidates = [(r_idx, c_idx), (r_name, c_name)]
                if symmetric: key_candidates += [(c_idx, r_idx), (c_name, r_name)]
                
                vals = []
                for k in key_candidates:
                    if k in data_dict: vals = data_dict[k]; break
                if vals:
                    m, s = np.mean(vals), np.std(vals)
                    df_mean.iloc[r_idx, c_idx] = m
                    df_std.iloc[r_idx, c_idx] = s
                    if symmetric:
                        df_mean.iloc[c_idx, r_idx] = m
                        df_std.iloc[c_idx, r_idx] = s
        return df_mean, df_std

    output_dfs['H2_PeriPeri_Mean'], output_dfs['H2_PeriPeri_Std'] = build_matrix(raw_results['peri_peri_h2'], PERI_NAMES, PERI_NAMES, True)
    output_dfs['H2_ROIROI_Mean'], output_dfs['H2_ROIROI_Std'] = build_matrix(raw_results['roi_roi_h2'], ROI_NAMES, ROI_NAMES, True)
    output_dfs['H2_PeriROI_Mean'], output_dfs['H2_PeriROI_Std'] = build_matrix(raw_results['peri_roi_h2'], PERI_NAMES, ROI_NAMES, False)
    
    del full_model, viz_model
    gc.collect()
    tf.keras.backend.clear_session()
    
    return output_dfs

def compute_cross_dimension_stats(mtl_path, a_path, v_path, eeg_all, peri_all,
                                n_outer, n_inner, n_repeats):
    """
    计算全套 Cross-Dimension Coupling (H1 Total Interaction, H2 Pure Interaction)
    返回一个字典 {SheetName: DataFrame}
    """
    if not CROSS_DIM_AVAILABLE: return None
    print(f"\n{'='*20} Cross-Dimension Coupling (Total Interaction) {'='*20}")
    
    # 1. 加载模型
    model_mtl = load_custom_model(mtl_path)
    model_a = load_custom_model(a_path)
    model_v = load_custom_model(v_path)
    
    # 构造预测函数
    def get_viz(m, names):
        for n in names:
            if n in [l.name for l in m.layers]:
                return Model(inputs=m.inputs, outputs=m.get_layer(n).output)
        return m
        
    viz_mtl_a = get_viz(model_mtl, ['logits_a'])
    viz_mtl_v = get_viz(model_mtl, ['logits_v'])
    viz_s_a = get_viz(model_a, ['logits_a', 'logits'])
    viz_s_v = get_viz(model_v, ['logits_v', 'logits'])
    
    # 强制 float64 精度
    def make_fn(model):
        def fn(e, p): return safe_predict(model, e, p).astype(np.float64)
        return fn
        
    p_ma, p_mv = make_fn(viz_mtl_a), make_fn(viz_mtl_v)
    p_sa, p_sv = make_fn(viz_s_a), make_fn(viz_s_v)
    
    # 通用参数包
    params = {
        'eeg_all': eeg_all, 'peri_all': peri_all,
        'predict_A_mtl': p_ma, 'predict_V_mtl': p_mv,
        'predict_A_single': p_sa, 'predict_V_single': p_sv,
        'n_outer': n_outer, 'n_inner': n_inner, 'n_repeats': n_repeats
    }

    results_dict = {}

    # --- [UPDATED] A. H1 Peri Cross (Total Interaction) ---
    print(">>> [1/5] H1 Cross-Dim: Peripheral (Total Interaction)...")
    res_peri = []
    for j in tqdm(range(8)):
        # 调用 _interaction 后缀的函数，计算包含高阶信息的耦合
        h_mean, h_std, _ = compute_H_j_cross_peri_interaction(j=j, **params)
        res_peri.append({'Feature': PERI_NAMES[j], 'Cross_H_Mean': h_mean, 'Cross_H_Std': h_std})
    results_dict['Cross_H1_Peri'] = pd.DataFrame(res_peri)

    # --- [UPDATED] B. H1 ROI Cross (Total Interaction) ---
    print(">>> [2/5] H1 Cross-Dim: ROI (Total Interaction)...")
    res_roi = []
    for r in tqdm(ROI_NAMES):
        ridxs = get_roi_indices(r)
        # 调用 _interaction 后缀的函数
        h_mean, h_std, _ = compute_H_j_cross_roi_interaction(roi_idxs=ridxs, eeg_map=EEG_CH_POS, **params)
        res_roi.append({'ROI': r, 'Cross_H_Mean': h_mean, 'Cross_H_Std': h_std})
    results_dict['Cross_H1_ROI'] = pd.DataFrame(res_roi)

    # 辅助函数：构建矩阵 DataFrame
    def build_matrix(data_dict, row_names, col_names, symmetric=False):
        df_mean = pd.DataFrame(0.0, index=row_names, columns=col_names)
        df_std = pd.DataFrame(0.0, index=row_names, columns=col_names)
        for r_idx, r_name in enumerate(row_names):
            c_start = r_idx + 1 if symmetric else 0
            for c_idx in range(c_start, len(col_names)):
                c_name = col_names[c_idx]
                key_candidates = [(r_idx, c_idx), (r_name, c_name)]
                if symmetric: key_candidates += [(c_idx, r_idx), (c_name, r_name)]
                
                vals = None
                for k in key_candidates:
                    if k in data_dict: vals = data_dict[k]; break
                
                if vals:
                    df_mean.iloc[r_idx, c_idx] = vals[0]
                    df_std.iloc[r_idx, c_idx] = vals[1]
                    if symmetric:
                        df_mean.iloc[c_idx, r_idx] = vals[0]
                        df_std.iloc[c_idx, r_idx] = vals[1]
        return df_mean, df_std

    # --- C. H2 Peri-Peri Cross (保持原样，已经是纯交互) ---
    print(">>> [3/5] H2 Cross-Dim: Peri-Peri...")
    data_pp = {}
    for p1, p2 in tqdm(itertools.combinations(range(8), 2)):
        h_mean, h_std, _ = compute_H_jk_cross_peri(j1=p1, j2=p2, **params)
        data_pp[(p1, p2)] = (h_mean, h_std)
    
    m_mean, m_std = build_matrix(data_pp, PERI_NAMES, PERI_NAMES, symmetric=True)
    results_dict['Cross_H2_PeriPeri_Mean'] = m_mean
    results_dict['Cross_H2_PeriPeri_Std'] = m_std

    # --- D. H2 ROI-ROI Cross (保持原样，已经是纯交互) ---
    print(">>> [4/5] H2 Cross-Dim: ROI-ROI...")
    data_rr = {}
    for r1, r2 in tqdm(itertools.combinations(ROI_NAMES, 2)):
        idx1, idx2 = get_roi_indices(r1), get_roi_indices(r2)
        h_mean, h_std, _ = compute_H_jk_cross_roi(roi1_idxs=idx1, roi2_idxs=idx2, eeg_map=EEG_CH_POS, **params)
        data_rr[(r1, r2)] = (h_mean, h_std)
        
    m_mean, m_std = build_matrix(data_rr, ROI_NAMES, ROI_NAMES, symmetric=True)
    results_dict['Cross_H2_ROIROI_Mean'] = m_mean
    results_dict['Cross_H2_ROIROI_Std'] = m_std

    # --- E. H2 Peri-ROI Cross (保持原样，已经是纯交互) ---
    print(">>> [5/5] H2 Cross-Dim: Peri-ROI...")
    data_pr = {}
    for p, r in tqdm(itertools.product(range(8), ROI_NAMES)):
        ridxs = get_roi_indices(r)
        h_mean, h_std, _ = compute_H_jk_cross_peri_roi(p_idx=p, roi_idxs=ridxs, eeg_map=EEG_CH_POS, **params)
        data_pr[(PERI_NAMES[p], r)] = (h_mean, h_std) 
        
    m_mean, m_std = build_matrix(data_pr, PERI_NAMES, ROI_NAMES, symmetric=False)
    results_dict['Cross_H2_PeriROI_Mean'] = m_mean
    results_dict['Cross_H2_PeriROI_Std'] = m_std

    # 清理显存
    del model_mtl, model_a, model_v
    gc.collect()
    tf.keras.backend.clear_session()
    
    return results_dict

# ==================== 5. 辅助保存 ====================

def save_dict_to_excel(df_dict, filepath):
    with pd.ExcelWriter(filepath) as writer:
        for sheet_name, df in df_dict.items():
            df.to_excel(writer, sheet_name=sheet_name, index=(df.index.name is not None or not df.index.is_numeric()))
    print(f"Saved: {filepath}")

# ==================== 6. 主执行逻辑 ====================

if __name__ == '__main__':
    # ==================== 核心配置区域 ====================
    N_OUTER = 300  # 外部采样数量
    N_INNER = 200   # 内部采样数量
    N_REPEATS = 3   # 重复次数
    # ====================================================

    DATA_DIR = './data/'
    PERI_DIR = './all_features/'
    RESULT_DIR = './result/'
    OUTPUT_DIR = './H_Stats_Batch_Results'
    
    MODEL_MTL_NAME = "MT_CNN-weight_AV-fold01-双头8特征.keras"
    MODEL_A_NAME   = "MT_CNN-weight_AV-fold01-唤醒8特征.keras"
    MODEL_V_NAME   = "MT_CNN-weight_AV-fold01-效价8特征.keras"
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(">>> Loading Data...")
    try:
        x_peri = load_data_peri_add(PERI_DIR, 40, 32, 'multi')
        _, _, x_eeg, _ = load_data(DATA_DIR, 32, (8, 9, 8), 1, 'multi', 2, 4800, 7)
        eeg_all = x_eeg.reshape(-1, 8, 9, 8).astype(np.float32)
        peri_all = x_peri.astype(np.float32)
    except Exception as e:
        print(f"Data Load Error: {e}")
        exit()
        
    path_mtl = os.path.join(RESULT_DIR, MODEL_MTL_NAME)
    path_a   = os.path.join(RESULT_DIR, MODEL_A_NAME)
    path_v   = os.path.join(RESULT_DIR, MODEL_V_NAME)
    
    # --- 1. 单任务 Arousal (独立文件) ---
    if os.path.exists(path_a):
        stats_a = compute_h_stats(path_a, "Single_Arousal", eeg_all, peri_all, 
                                N_OUTER, N_INNER, N_REPEATS, target_head='logits_a')
        save_dict_to_excel(stats_a, os.path.join(OUTPUT_DIR, "Single_Arousal_Strict_H_Stats.xlsx"))

    # --- 2. 单任务 Valence (独立文件) ---
    if os.path.exists(path_v):
        stats_v = compute_h_stats(path_v, "Single_Valence", eeg_all, peri_all, 
                                N_OUTER, N_INNER, N_REPEATS, target_head='logits_v')
        save_dict_to_excel(stats_v, os.path.join(OUTPUT_DIR, "Single_Valence_Strict_H_Stats.xlsx"))

    # --- 3. 维度间耦合 (Total Interaction) ---
    if os.path.exists(path_mtl) and os.path.exists(path_a) and os.path.exists(path_v):
        print(f"\n{'='*20} Processing Step 3: Cross-Dimension Coupling (Total Interaction) {'='*20}")
        
        cross_results_dict = compute_cross_dimension_stats(
            path_mtl, path_a, path_v, eeg_all, peri_all,
            N_OUTER, N_INNER, N_REPEATS
        )
        
        final_out_path = os.path.join(OUTPUT_DIR, "Cross_Dimension_Coupling.xlsx")
        print(f">>> Saving Cross-Dim results to {final_out_path}")
        
        with pd.ExcelWriter(final_out_path) as writer:
            if cross_results_dict:
                for sheet_name, df in cross_results_dict.items():
                    write_index = True
                    if 'H1' in sheet_name and 'Mean' not in sheet_name: 
                        write_index = False
                    df.to_excel(writer, sheet_name=sheet_name, index=write_index)
                
        print(f"Saved: {final_out_path}")

    print("\n>>> All calculations completed.")