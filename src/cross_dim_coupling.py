# cross_dim_coupling.py
import numpy as np

# =========================================================================
# 1. 基础 PD (Partial Dependence) 计算函数
# =========================================================================

def pd_1d_peri_generic(j, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    """ 计算 1D Peripheral 特征的主效应 (Main Effect) """
    outer_idx = np.asarray(outer_idx)
    inner_idx = np.asarray(inner_idx)
    O, M = len(outer_idx), len(inner_idx)

    # Base is Background (inner)
    eeg_inner_base  = eeg_all[inner_idx]         
    peri_inner_base = peri_all[inner_idx].copy() 

    Fj = np.zeros(O, dtype=float)

    start = 0
    while start < O:
        end = min(start + outer_chunk, O)
        idx_chunk = outer_idx[start:end]
        C = len(idx_chunk)

        eeg_chunk  = np.repeat(eeg_inner_base,  C, axis=0)  
        peri_chunk = np.repeat(peri_inner_base, C, axis=0)  

        vj_outer = peri_all[idx_chunk, j]                   
        peri_chunk[:, j] = np.tile(vj_outer, M)

        F_all = predict_fn(eeg_chunk, peri_chunk)           
        Fj[start:end] = F_all.reshape(M, C).mean(axis=0)    

        start = end

    return Fj 


def pd_1d_roi_generic(roi_indices, eeg_pos_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    """ 计算 1D ROI 特征的主效应 (Main Effect) """
    outer_idx = np.asarray(outer_idx)
    inner_idx = np.asarray(inner_idx)
    O, M = len(outer_idx), len(inner_idx)

    peri_inner_base = peri_all[inner_idx]
    eeg_inner_base  = eeg_all[inner_idx].copy()
    
    # Pre-fetch Foreground (outer) EEG for the specific ROI
    eeg_outer_roi_vals = {} 
    for ch in roi_indices:
        y, x = eeg_pos_map[ch]
        eeg_outer_roi_vals[ch] = eeg_all[outer_idx, y, x, :]

    Fj = np.zeros(O, dtype=float)

    start = 0
    while start < O:
        end = min(start + outer_chunk, O)
        C = end - start 
        
        eeg_chunk = np.tile(eeg_inner_base, (C, 1, 1, 1))      
        peri_chunk = np.tile(peri_inner_base, (C, 1))          
        
        for ch in roi_indices:
            y, x = eeg_pos_map[ch]
            vals = eeg_outer_roi_vals[ch][start:end] 
            vals_expanded = np.repeat(vals, M, axis=0) 
            eeg_chunk[:, y, x, :] = vals_expanded

        F_all = predict_fn(eeg_chunk, peri_chunk) 
        Fj[start:end] = F_all.reshape(C, M).mean(axis=1)

        start = end

    return Fj

# =========================================================================
# [新增] 1.5 互补效应与总交互项计算 (用于 H1 Total Interaction)
# =========================================================================

def pd_not_j_peri_generic(j, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    """ 计算 F_{not_j}: 固定除 j 以外的所有特征(Outer)，对 j 进行边缘化(Inner) """
    outer_idx = np.asarray(outer_idx)
    inner_idx = np.asarray(inner_idx)
    O, M = len(outer_idx), len(inner_idx)

    # Inner 提供变化的 j 值
    peri_inner_vals = peri_all[inner_idx, j] 
    
    # Outer 提供固定的 Context
    eeg_outer = eeg_all[outer_idx]       
    peri_outer = peri_all[outer_idx]     

    F_not_j = np.zeros(O, dtype=float)

    start = 0
    while start < O:
        end = min(start + outer_chunk, O)
        global_idx_chunk = np.arange(start, end)
        C = end - start

        # 1. 复制 Outer Context (C * M)
        eeg_chunk = np.repeat(eeg_outer[global_idx_chunk], M, axis=0)  
        peri_chunk = np.repeat(peri_outer[global_idx_chunk], M, axis=0) 
        
        # 2. 注入 Inner 的 j 特征值 (覆盖掉 Outer 的 j)
        peri_chunk[:, j] = np.tile(peri_inner_vals, C)

        F_all = predict_fn(eeg_chunk, peri_chunk)
        F_not_j[start:end] = F_all.reshape(C, M).mean(axis=1)

        start = end

    return F_not_j

def pd_not_j_roi_generic(roi_indices, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    """ 计算 F_{not_ROI}: 固定除 ROI 以外的所有特征，对 ROI 进行边缘化 """
    outer_idx = np.asarray(outer_idx); inner_idx = np.asarray(inner_idx)
    O, M = len(outer_idx), len(inner_idx)
    
    # Inner 提供变化的 ROI 值
    eeg_inner_roi_vals = {}
    for ch in roi_indices:
        y, x = eeg_map[ch]
        eeg_inner_roi_vals[ch] = eeg_all[inner_idx, y, x, :] 

    # Outer 提供固定的 Context
    eeg_outer = eeg_all[outer_idx]
    peri_outer = peri_all[outer_idx]

    F_not_j = np.zeros(O, dtype=float)
    start = 0
    while start < O:
        end = min(start + outer_chunk, O)
        idx_chunk = np.arange(start, end)
        C = end - start
        
        eeg_chunk = np.repeat(eeg_outer[idx_chunk], M, axis=0)
        peri_chunk = np.repeat(peri_outer[idx_chunk], M, axis=0)
        
        # Inject Inner ROI values
        for ch in roi_indices:
            y, x = eeg_map[ch]
            vals = np.tile(eeg_inner_roi_vals[ch], (C, 1)) 
            eeg_chunk[:, y, x, :] = vals
            
        F_all = predict_fn(eeg_chunk, peri_chunk)
        F_not_j[start:end] = F_all.reshape(C, M).mean(axis=1)
        start = end
        
    return F_not_j

def pd_total_interaction_peri(j, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    """ 
    计算 Friedman's Total Interaction Term: I_j(x) = F(x) - F_j(x_j) - F_not_j(x_not_j) 
    这包含了特征 j 的所有二阶及更高阶交互信息。
    """
    # 1. F(x) - 完整预测
    f_full = predict_fn(eeg_all[outer_idx], peri_all[outer_idx])

    # 2. F_j(x_j) - 主效应
    f_main = pd_1d_peri_generic(j, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)

    # 3. F_not_j(x_not_j) - 互补效应
    f_not_main = pd_not_j_peri_generic(j, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)

    return f_full - f_main - f_not_main

def pd_total_interaction_roi(roi_indices, eeg_pos_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    """ 计算 ROI 的总交互项 """
    # 1. F(x)
    f_full = predict_fn(eeg_all[outer_idx], peri_all[outer_idx])
    
    # 2. F_j(x_j)
    f_main = pd_1d_roi_generic(roi_indices, eeg_pos_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    
    # 3. F_not_j(x_not_j)
    f_not_main = pd_not_j_roi_generic(roi_indices, eeg_pos_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    
    return f_full - f_main - f_not_main

# =========================================================================
# 2. 二阶 PD 计算函数 (纯交互项 Pure Interaction)
# =========================================================================

def pd_2d_peri_generic(j1, j2, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    outer_idx, inner_idx = np.asarray(outer_idx), np.asarray(inner_idx)
    O, M = len(outer_idx), len(inner_idx)
    eeg_inner = eeg_all[inner_idx]; peri_inner = peri_all[inner_idx].copy()
    Fjk = np.zeros(O, dtype=float)
    start = 0
    while start < O:
        end = min(start + outer_chunk, O); idx_chunk = outer_idx[start:end]; C = len(idx_chunk)
        eeg_chunk = np.tile(eeg_inner, (C, 1, 1, 1)); peri_chunk = np.tile(peri_inner, (C, 1))
        peri_chunk[:, j1] = np.repeat(peri_all[idx_chunk, j1], M)
        peri_chunk[:, j2] = np.repeat(peri_all[idx_chunk, j2], M)
        F_all = predict_fn(eeg_chunk, peri_chunk)
        Fjk[start:end] = F_all.reshape(C, M).mean(axis=1)
        start = end
    return Fjk

def pd_2d_roi_generic(roi1_idxs, roi2_idxs, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    outer_idx, inner_idx = np.asarray(outer_idx), np.asarray(inner_idx)
    O, M = len(outer_idx), len(inner_idx)
    roi1_vals = {ch: eeg_all[outer_idx, eeg_map[ch][0], eeg_map[ch][1]] for ch in roi1_idxs}
    roi2_vals = {ch: eeg_all[outer_idx, eeg_map[ch][0], eeg_map[ch][1]] for ch in roi2_idxs}
    eeg_inner = eeg_all[inner_idx].copy(); peri_inner = peri_all[inner_idx]
    Fjk = np.zeros(O, dtype=float)
    start = 0
    while start < O:
        end = min(start + outer_chunk, O); C = end - start
        eeg_chunk = np.tile(eeg_inner, (C, 1, 1, 1)); peri_chunk = np.tile(peri_inner, (C, 1))
        for ch in roi1_idxs:
            eeg_chunk[:, eeg_map[ch][0], eeg_map[ch][1], :] = np.repeat(roi1_vals[ch][start:end], M, axis=0)
        for ch in roi2_idxs:
            eeg_chunk[:, eeg_map[ch][0], eeg_map[ch][1], :] = np.repeat(roi2_vals[ch][start:end], M, axis=0)
        F_all = predict_fn(eeg_chunk, peri_chunk)
        Fjk[start:end] = F_all.reshape(C, M).mean(axis=1)
        start = end
    return Fjk

def pd_2d_peri_roi_generic(p_idx, roi_idxs, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    outer_idx, inner_idx = np.asarray(outer_idx), np.asarray(inner_idx)
    O, M = len(outer_idx), len(inner_idx)
    roi_vals = {ch: eeg_all[outer_idx, eeg_map[ch][0], eeg_map[ch][1]] for ch in roi_idxs}
    eeg_inner = eeg_all[inner_idx].copy(); peri_inner = peri_all[inner_idx].copy()
    Fjk = np.zeros(O, dtype=float)
    start = 0
    while start < O:
        end = min(start + outer_chunk, O); C = end - start
        eeg_chunk = np.tile(eeg_inner, (C, 1, 1, 1)); peri_chunk = np.tile(peri_inner, (C, 1))
        peri_chunk[:, p_idx] = np.repeat(peri_all[outer_idx[start:end], p_idx], M)
        for ch in roi_idxs:
            eeg_chunk[:, eeg_map[ch][0], eeg_map[ch][1], :] = np.repeat(roi_vals[ch][start:end], M, axis=0)
        F_all = predict_fn(eeg_chunk, peri_chunk)
        Fjk[start:end] = F_all.reshape(C, M).mean(axis=1)
        start = end
    return Fjk

def pd_pure_interaction_peri_roi(p_idx, roi_idxs, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    f_joint = pd_2d_peri_roi_generic(p_idx, roi_idxs, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    f_peri = pd_1d_peri_generic(p_idx, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    f_roi = pd_1d_roi_generic(roi_idxs, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    return f_joint - f_peri - f_roi

def pd_pure_interaction_peri_peri(j1, j2, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    f_joint = pd_2d_peri_generic(j1, j2, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    f_p1 = pd_1d_peri_generic(j1, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    f_p2 = pd_1d_peri_generic(j2, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    return f_joint - f_p1 - f_p2

def pd_pure_interaction_roi_roi(roi1_idxs, roi2_idxs, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk=32):
    f_joint = pd_2d_roi_generic(roi1_idxs, roi2_idxs, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    f_r1 = pd_1d_roi_generic(roi1_idxs, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    f_r2 = pd_1d_roi_generic(roi2_idxs, eeg_map, eeg_all, peri_all, outer_idx, inner_idx, predict_fn, outer_chunk)
    return f_joint - f_r1 - f_r2

# =========================================================================
# 3. 核心耦合计算逻辑 (Least Squares Projection)
# =========================================================================

# 将此函数替换 cross_dim_coupling.py 中的 _compute_H_core

def _compute_H_core(pd_func, pd_kwargs, predict_A_mtl, predict_V_mtl, predict_A_single, predict_V_single):
    # ================= [步骤 0: 获取全局动态参照系] =================
    eeg_all = pd_kwargs['eeg_all']
    peri_all = pd_kwargs['peri_all']
    outer_idx = pd_kwargs['outer_idx']
    
    # 采样估算模型的全局基准波动 (Global Baseline Variation)
    ref_size = min(len(outer_idx), 100)
    ref_idx = outer_idx[:ref_size]
    
    # 预测并计算全局标准差
    raw_preds_A = predict_A_mtl(eeg_all[ref_idx], peri_all[ref_idx])
    raw_preds_V = predict_V_mtl(eeg_all[ref_idx], peri_all[ref_idx])
    
    # +1e-9 防止除零
    global_std_A = np.std(raw_preds_A) + 1e-9
    global_std_V = np.std(raw_preds_V) + 1e-9
    # =============================================================

    # 1. 计算 4 条 PD 曲线
    F_A_mtl = pd_func(predict_fn=predict_A_mtl, **pd_kwargs)
    F_V_mtl = pd_func(predict_fn=predict_V_mtl, **pd_kwargs)
    F_A_sing = pd_func(predict_fn=predict_A_single, **pd_kwargs)
    F_V_sing = pd_func(predict_fn=predict_V_single, **pd_kwargs)

    # ================= [完美修正：完全连续自适应权重] =================
    # 计算特征贡献比率 (Feature Contribution Ratio)
    feat_std_A = np.std(F_A_mtl)
    feat_std_V = np.std(F_V_mtl)
    
    ratio_A = feat_std_A / global_std_A
    ratio_V = feat_std_V / global_std_V
    avg_ratio = (ratio_A + ratio_V) / 2.0

    # 设定软阈值中心：5% (0.05)
    # 这不是死线，而是 Sigmoid 函数的"拐点"
    DYNAMIC_THRESHOLD = 0.05 
    
    # 使用 Sigmoid 函数生成 0.0 ~ 1.0 之间的连续权重
    # k=20 控制曲线陡峭度：
    # - avg_ratio = 0.01 (噪声) -> damping ≈ 0.3 (被打折，但不是 0)
    # - avg_ratio = 0.05 (拐点) -> damping = 0.5
    # - avg_ratio = 0.10 (信号) -> damping ≈ 0.73
    # - avg_ratio = 0.20 (强信号) -> damping ≈ 0.95
    k = 20.0
    
    # Logistic Function (Sigmoid)
    damping_factor = 1.0 / (1.0 + np.exp(-k * (avg_ratio - DYNAMIC_THRESHOLD)))

    # [移除] 不再做任何 if < 0.01 return 0 的操作
    # 即使 ratio 是 0.0001，damping_factor 也会给出一个极小值，保留微弱的物理意义
    # =================================================================

    # 2. 去均值 (Centered)
    F_A_mtl  = F_A_mtl  - F_A_mtl.mean()
    F_V_mtl  = F_V_mtl  - F_V_mtl.mean()
    F_A_sing = F_A_sing - F_A_sing.mean()
    F_V_sing = F_V_sing - F_V_sing.mean()

    # 3. 构造矩阵
    Y = np.stack([F_A_mtl,  F_V_mtl ], axis=1)
    X = np.stack([F_A_sing, F_V_sing], axis=1)

    denom = float(np.sum(Y ** 2))
    
    # 极小值保护（仅防止除零报错，不涉及业务逻辑过滤）
    if denom < 1e-12:
        return 0.0, 0.0

    # 4. 最小二乘投影
    try:
        B, *_ = np.linalg.lstsq(X, Y, rcond=None)
        Y_hat = X @ B
        R = Y - Y_hat
        numer = float(np.sum(R ** 2))
        
        H2_raw = min(numer / denom, 1.0)
        H_raw  = float(np.sqrt(max(H2_raw, 0.0)))

        # 5. 应用连续动态权重
        # 结果将是平滑的：噪声特征 H 值极小（如 0.05），强特征 H 值较大（如 0.8）
        H_final = H_raw * damping_factor
        H2_final = H2_raw * (damping_factor ** 2)

        return H_final, H2_final

    except np.linalg.LinAlgError:
        return 0.0, 0.0

# =========================================================================
# 4. 面向外部的调用接口 (Monte Carlo Wrappers)
# =========================================================================

def _mc_wrapper(func_once, n_outer, n_inner, n_repeats, N, base_seed, **kwargs):
    H_vals = []
    rng = np.random.default_rng(base_seed)
    
    for r in range(n_repeats):
        O = min(n_outer, N)
        M = min(n_inner, N)
        outer_idx = rng.choice(N, size=O, replace=False)
        inner_idx = rng.choice(N, size=M, replace=False)
        
        H, _ = func_once(outer_idx=outer_idx, inner_idx=inner_idx, **kwargs)
        H_vals.append(H)
        
    H_vals = np.array(H_vals, dtype=float)
    return float(H_vals.mean()), float(H_vals.std(ddof=1)), H_vals


# --- [UPDATED] H1 Peri Total Interaction (One-vs-All) ---
def compute_H_j_cross_peri_interaction(j, eeg_all, peri_all, 
                          predict_A_mtl, predict_V_mtl, predict_A_single, predict_V_single,
                          n_outer=400, n_inner=300, n_repeats=20, outer_chunk=32, base_seed=0):
    """ 计算特征 j 的总交互强度(包含二阶及以上)在跨维度间的耦合 """
    def run_once(outer_idx, inner_idx):
        return _compute_H_core(
            pd_func=pd_total_interaction_peri, # 使用 Total Interaction
            pd_kwargs={'j': j, 'eeg_all': eeg_all, 'peri_all': peri_all, 
                       'outer_idx': outer_idx, 'inner_idx': inner_idx, 'outer_chunk': outer_chunk},
            predict_A_mtl=predict_A_mtl, predict_V_mtl=predict_V_mtl,
            predict_A_single=predict_A_single, predict_V_single=predict_V_single
        )
    return _mc_wrapper(run_once, n_outer, n_inner, n_repeats, len(peri_all), base_seed)


# --- [UPDATED] H1 ROI Total Interaction (One-vs-All) ---
def compute_H_j_cross_roi_interaction(roi_idxs, eeg_map, eeg_all, peri_all, 
                         predict_A_mtl, predict_V_mtl, predict_A_single, predict_V_single,
                         n_outer=400, n_inner=300, n_repeats=20, outer_chunk=32, base_seed=0):
    """ 计算 ROI 的总交互强度在跨维度间的耦合 """
    def run_once(outer_idx, inner_idx):
        return _compute_H_core(
            pd_func=pd_total_interaction_roi, # 使用 Total Interaction
            pd_kwargs={'roi_indices': roi_idxs, 'eeg_pos_map': eeg_map, 
                       'eeg_all': eeg_all, 'peri_all': peri_all,
                       'outer_idx': outer_idx, 'inner_idx': inner_idx, 'outer_chunk': outer_chunk},
            predict_A_mtl=predict_A_mtl, predict_V_mtl=predict_V_mtl,
            predict_A_single=predict_A_single, predict_V_single=predict_V_single
        )
    return _mc_wrapper(run_once, n_outer, n_inner, n_repeats, len(peri_all), base_seed)


# --- H2 Peri-Peri (Pure Interaction) ---
def compute_H_jk_cross_peri(j1, j2, eeg_all, peri_all, 
                           predict_A_mtl, predict_V_mtl, predict_A_single, predict_V_single,
                           n_outer=400, n_inner=300, n_repeats=20, outer_chunk=32, base_seed=0):
    def run_once(outer_idx, inner_idx):
        return _compute_H_core(
            pd_func=pd_pure_interaction_peri_peri,
            pd_kwargs={'j1': j1, 'j2': j2, 'eeg_all': eeg_all, 'peri_all': peri_all,
                       'outer_idx': outer_idx, 'inner_idx': inner_idx, 'outer_chunk': outer_chunk},
            predict_A_mtl=predict_A_mtl, predict_V_mtl=predict_V_mtl,
            predict_A_single=predict_A_single, predict_V_single=predict_V_single
        )
    return _mc_wrapper(run_once, n_outer, n_inner, n_repeats, len(peri_all), base_seed)


# --- H2 ROI-ROI (Pure Interaction) ---
def compute_H_jk_cross_roi(roi1_idxs, roi2_idxs, eeg_map, eeg_all, peri_all, 
                          predict_A_mtl, predict_V_mtl, predict_A_single, predict_V_single,
                          n_outer=400, n_inner=300, n_repeats=20, outer_chunk=32, base_seed=0):
    def run_once(outer_idx, inner_idx):
        return _compute_H_core(
            pd_func=pd_pure_interaction_roi_roi,
            pd_kwargs={'roi1_idxs': roi1_idxs, 'roi2_idxs': roi2_idxs, 'eeg_map': eeg_map,
                       'eeg_all': eeg_all, 'peri_all': peri_all,
                       'outer_idx': outer_idx, 'inner_idx': inner_idx, 'outer_chunk': outer_chunk},
            predict_A_mtl=predict_A_mtl, predict_V_mtl=predict_V_mtl,
            predict_A_single=predict_A_single, predict_V_single=predict_V_single
        )
    return _mc_wrapper(run_once, n_outer, n_inner, n_repeats, len(peri_all), base_seed)


# --- H2 Peri-ROI (Pure Interaction) ---
def compute_H_jk_cross_peri_roi(p_idx, roi_idxs, eeg_map, eeg_all, peri_all, 
                               predict_A_mtl, predict_V_mtl, predict_A_single, predict_V_single,
                               n_outer=400, n_inner=300, n_repeats=20, outer_chunk=32, base_seed=0):
    def run_once(outer_idx, inner_idx):
        return _compute_H_core(
            pd_func=pd_pure_interaction_peri_roi,
            pd_kwargs={'p_idx': p_idx, 'roi_idxs': roi_idxs, 'eeg_map': eeg_map,
                       'eeg_all': eeg_all, 'peri_all': peri_all,
                       'outer_idx': outer_idx, 'inner_idx': inner_idx, 'outer_chunk': outer_chunk},
            predict_A_mtl=predict_A_mtl, predict_V_mtl=predict_V_mtl,
            predict_A_single=predict_A_single, predict_V_single=predict_V_single
        )
    return _mc_wrapper(run_once, n_outer, n_inner, n_repeats, len(peri_all), base_seed)