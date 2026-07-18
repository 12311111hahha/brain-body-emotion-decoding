import numpy as np
import tensorflow as tf
import os
import pickle
from tensorflow.keras.models import load_model, Model
from tqdm import tqdm

os.environ['PERI_DIM'] = '320'  # 使用全部特征

# ================= 导入数据加载模块 =================
from data_load import load_data, load_data_peri_add_all_features

# ================= 导入模型组件 =================
from model_new import (
    LearnablePositionalEncoding,
    build_eeg_mask_map,
    map_eeg_to_grid,
    extract_eeg_channels,
    create_base_network,
    create_peri_network,
    cross_modal_attention,
    create_MT_CNN
)

# ================= GPU 配置 =================
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# ================= 路径配置 =================
dataset_dir = './eegemotion/data/'
data_peri_dir_add = './eegemotion/all_features_new/'
model_path = './eegemotion/result/model/MT_CNN_New-weight_AV-fold01.keras'
output_dir = './eegemotion/feature_importance/'
os.makedirs(output_dir, exist_ok=True)

subject_n = 32
n_features = 40
frames_per_subject = 4800
img_size = (8, 9, 8)
features_type = 'multi'
num_classes = 2
number_of_inputs = 1
seed = 7

# ================= 加载数据 =================
print(">>> 加载数据...")
x_all_subject_peri = load_data_peri_add_all_features(data_peri_dir_add, n_features, subject_n, features_type)
y_a_all_subject, y_v_all_subject, x_all_subject, all_subject_id = \
    load_data(dataset_dir, subject_n, img_size, number_of_inputs, features_type, num_classes, frames_per_subject, seed)
x_all_subject = np.squeeze(x_all_subject, axis=1)

print(f"Peri Shape: {x_all_subject_peri.shape}")  # (25600, 320)
print(f"EEG Shape: {x_all_subject.shape}")  # (25600, 8, 9, 8)

# ================= 加载模型 =================
print(">>> 加载模型...")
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

try:
    base_model = load_model(model_path, custom_objects=custom_objects, compile=False)
    print("模型加载成功！")
except Exception as e:
    print(f"模型加载失败: {e}")
    base_model = create_MT_CNN(img_size=(8, 9, 8))
    base_model.load_weights(model_path)

ig_model = Model(
    inputs=base_model.inputs,
    outputs={
        'logits_v': base_model.get_layer('logits_v').output,
        'logits_a': base_model.get_layer('logits_a').output
    }
)

# ================= Integrated Gradients 算法 =================

@tf.function
def compute_gradients_batch(eeg_batch, peri_batch, target_head, target_class_idx):
    with tf.GradientTape(persistent=True) as tape:
        tape.watch([eeg_batch, peri_batch])
        outs = ig_model([eeg_batch, peri_batch], training=False)
        
        if target_head == 'v':
            logits = outs['logits_v']
        else:
            logits = outs['logits_a']
            
        score = logits[:, target_class_idx]
        
    grads_peri = tape.gradient(score, peri_batch)
    return grads_peri

def compute_integrated_gradients_peri(eeg_sample, peri_sample, target_head, target_class_idx, m_steps=50):
    eeg_sample = tf.cast(eeg_sample, dtype=tf.float32)
    peri_sample = tf.cast(peri_sample, dtype=tf.float32)
    
    baseline_eeg = tf.zeros_like(eeg_sample)
    baseline_peri = tf.zeros_like(peri_sample)

    alphas = tf.linspace(start=0.0, stop=1.0, num=m_steps+1)
    
    delta_eeg = eeg_sample - baseline_eeg
    alphas_expanded_eeg = tf.cast(alphas[:, None, None, None], tf.float32)
    path_eeg = baseline_eeg + alphas_expanded_eeg * delta_eeg
    
    delta_peri = peri_sample - baseline_peri
    alphas_expanded_peri = tf.cast(alphas[:, None], tf.float32)
    path_peri = baseline_peri + alphas_expanded_peri * delta_peri

    grads_peri = compute_gradients_batch(path_eeg, path_peri, target_head, target_class_idx)

    avg_grads_peri = tf.reduce_mean(grads_peri, axis=0)
    
    ig_peri = delta_peri * avg_grads_peri
    
    return ig_peri.numpy()

# ================= 主循环：计算每个特征的重要性 =================

N_SAMPLES = 5000  # 采样数量
target_class = 1   # 目标类别

print(f">>> 开始计算特征重要性 (采样 {N_SAMPLES} 个样本)...")

# 随机采样
if len(x_all_subject) >= N_SAMPLES:
    sample_indices = np.random.choice(len(x_all_subject), N_SAMPLES, replace=False)
else:
    sample_indices = np.arange(len(x_all_subject))

# 存储每个特征的累积重要性得分
# Shape: (320,) = 8 channels * 40 features
accumulated_importance_v = np.zeros(320)
accumulated_importance_a = np.zeros(320)

for idx in tqdm(sample_indices, desc="计算 IG"):
    eeg_s = x_all_subject[idx]
    peri_s = x_all_subject_peri[idx]
    
    # Valence
    ig_peri_v = compute_integrated_gradients_peri(eeg_s, peri_s, 'v', target_class)
    accumulated_importance_v += np.abs(ig_peri_v)
    
    # Arousal
    ig_peri_a = compute_integrated_gradients_peri(eeg_s, peri_s, 'a', target_class)
    accumulated_importance_a += np.abs(ig_peri_a)

# 计算平均重要性
mean_importance_v = accumulated_importance_v / len(sample_indices)
mean_importance_a = accumulated_importance_a / len(sample_indices)

# 综合两个任务的重要性 (取平均)
mean_importance_both = (mean_importance_v + mean_importance_a) / 2.0

# ================= 重塑为 (8 channels, 40 features) =================
importance_per_channel = mean_importance_both.reshape(8, 40)

# ================= 保存结果 =================
results = {
    'importance_valence': mean_importance_v,
    'importance_arousal': mean_importance_a,
    'importance_combined': mean_importance_both,
    'importance_per_channel': importance_per_channel,  # Shape: (8, 40)
    'channel_names': ['EOG_h', 'EOG_v', 'EMG_z', 'EMG_t', 'GSR', 'Resp', 'Pleth', 'Temp'],
    'n_samples': len(sample_indices)
}

output_file = os.path.join(output_dir, 'peri_feature_importance.pkl')
with open(output_file, 'wb') as f:
    pickle.dump(results, f)

print(f"\n>>> ✅ 特征重要性已保存至: {output_file}")

# 打印每个通道的 top-5 特征索引
print("\n>>> 每个通道的 Top-5 重要特征索引:")
for ch_idx in range(8):
    top_indices = np.argsort(importance_per_channel[ch_idx])[::-1][:5]
    print(f"Channel {ch_idx} ({results['channel_names'][ch_idx]}): {top_indices.tolist()}")

print("\n>>> 完成！")