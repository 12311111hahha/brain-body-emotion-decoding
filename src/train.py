import os
import pickle
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import backend as K
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import StratifiedKFold

# [新增] 引入用于计算高级评估指标的 sklearn 函数
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from utils import ReduceLRBacktrack, get_sample_weights
from model import create_MT_CNN, create_bimodal_lstm, create_TF_CRNN, create_DCCA_model, create_DCCA_AM_adapted

# 开启显存按需增长
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)
print("TensorFlow version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))


def train(x_all_subject, x_all_subject_peri, y_a_all_subject, y_v_all_subject, all_subject_id,
          subject_n=32, dropout_rate=.2, number_of_inputs=1, model_dir='.', metrics_dir='.',
          model_name='MT_CNN', img_size=(8, 9, 8), lr_decay_factor=0.5,
          lr_decay_patience=5, epochs_n=200, seed=7, verbose=0, task='multi',
          fine_tuning=True):

    # ====================================================================
    # 严格固定随机种子，保证完全可复现
    # ====================================================================
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    if hasattr(keras.utils, 'set_random_seed'):
        keras.utils.set_random_seed(seed)

    # 基础检查
    print("EEG 全是有限值:", np.isfinite(x_all_subject).all())

    trial_records = []
    csv_records = []

    # 预先创建目录，供逐折保存门控 tensor 使用
    os.makedirs(metrics_dir, exist_ok=True)
    gating_tensor_dir = os.path.join(metrics_dir, f'{model_name}_Gating_Tensors')
    os.makedirs(gating_tensor_dir, exist_ok=True)

    # 1. 动态配置监控指标
    if task == 'multi':
        loss_weights = [1, 1]
        monitor_metric = 'val_loss'
        monitor_mode = 'min'
    elif task == 'valence':
        loss_weights = [1, 0]
        monitor_metric = 'val_out_v_accuracy'
        monitor_mode = 'max'
    elif task == 'arousal':
        loss_weights = [0, 1]
        monitor_metric = 'val_out_a_accuracy'
        monitor_mode = 'max'
    else:
        raise NotImplementedError

    print(f"\n[INFO] 当前任务: {task} | 监控指标: {monitor_metric} | 优化方向: {monitor_mode}\n")

    # 2. 试次参数设置
    subject_n = 32
    num_trials = 40
    num_segments = 20
    num_trials_total = subject_n * num_trials

    # 全局 trial_ids: 长度 25600
    trial_ids = np.repeat(np.arange(num_trials_total), num_segments)

    # 动态取每个 Trial 第一个 segment 的标签用于分层
    trial_labels = []
    for t in range(num_trials_total):
        seg_idx = np.where(trial_ids == t)[0]

        val_label = y_v_all_subject[seg_idx[0]].argmax()
        aro_label = y_a_all_subject[seg_idx[0]].argmax()

        if task == 'valence':
            trial_labels.append(val_label)
        elif task == 'arousal':
            trial_labels.append(aro_label)
        elif task == 'multi':
            # 将两个二分类标签组合成一个四分类标签 (0, 1, 2, 3) 保证分层均匀
            combined_label = val_label * 2 + aro_label
            trial_labels.append(combined_label)
        else:
            raise NotImplementedError(f"未知的任务类型: {task}")

    trial_labels = np.array(trial_labels)

    subject_avg_scores_list = []  # 存储每个受试者五折的平均成绩
    all_folds_scores_list = []    # 存储所有具体每一折的成绩

    # ====================================================================
    # 核心修改：受试者独立，每人内部进行五折交叉验证 (5-Fold CV)
    # ====================================================================
    n_splits = 5

    for sub in range(subject_n):
        print(f'\n{"="*20} 正在处理受试者 (Subject) {sub + 1}/{subject_n} {"="*20}')

        trial_start = sub * num_trials
        trial_end = (sub + 1) * num_trials
        sub_trials = np.arange(trial_start, trial_end)
        sub_labels = trial_labels[sub_trials]

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + sub)
        sub_fold_scores = []

        for fold, (train_index, test_index) in enumerate(skf.split(sub_trials, sub_labels)):
            print(f'\n--- 受试者 {sub + 1} | 第 {fold + 1}/{n_splits} 折 ---')

            sub_train_trials = sub_trials[train_index]
            sub_test_trials = sub_trials[test_index]

            print(f"  [INFO] 训练试次数量: {len(sub_train_trials)} | 测试试次数量: {len(sub_test_trials)}")

            # 映射回 Segment 级别
            train_mask = np.isin(trial_ids, sub_train_trials)
            test_mask = np.isin(trial_ids, sub_test_trials)

            x_train, x_train_peri = x_all_subject[train_mask], x_all_subject_peri[train_mask]
            y_train_a, y_train_v = y_a_all_subject[train_mask], y_v_all_subject[train_mask]

            x_test, x_test_peri = x_all_subject[test_mask], x_all_subject_peri[test_mask]
            y_test_a, y_test_v = y_a_all_subject[test_mask], y_v_all_subject[test_mask]

            # 记录本折测试样本在全局数组中的索引，供后续解释分析对齐
            test_global_indices = np.where(test_mask)[0]

            K.clear_session()

            # 3. 动态模型命名
            model_checkpoint_path_unique = f'{model_dir}/{model_name}-Sub{sub + 1:02d}-Fold{fold + 1}-epoch{{epoch:02d}}-{monitor_metric}{{{monitor_metric}:.4f}}.keras'
            model_checkpoint_path_for_load = f'{model_dir}/{model_name}-Sub{sub + 1:02d}-Fold{fold + 1}-best.keras'

            # 解析网络模式
            if model_name.startswith('Ours') or model_name.startswith('MT_CNN'):
                arch_mode = 'Ours'
            elif model_name.startswith('NoCross'):
                arch_mode = 'NoCross'
            else:
                arch_mode = model_name.replace('_Arousal', '').replace('_Valence', '')

            # --- 动态模型实例化核心逻辑 ---
            if arch_mode in ['Ours', 'NoCross']:
                model = create_MT_CNN(img_size, dropout_rate=0.3, ablation_mode=arch_mode)
            elif arch_mode == 'bimodal_lstm':
                model = create_bimodal_lstm(
                    img_size=img_size, peri_size=(8 * 8,), eeg_hidden_size=64,
                    bio_hidden_size=32, eeg_dropout_rate=0.3, bio_dropout_rate=0.3)
            elif arch_mode == 'TF_CRNN':
                model = create_TF_CRNN(img_size=img_size, peri_size=(64,))
            elif arch_mode == 'DCCA':
                model = create_DCCA_model(eeg_input_shape=img_size, peri_input_shape=(64,))
            elif arch_mode == 'DCCA_AM':
                model = create_DCCA_AM_adapted(
                    img_size=img_size, peri_size=(64,), layer_sizes1=[128, 64],
                    layer_sizes2=[128, 64], outdim_size=32, r1=1e-3, r2=1e-3)
            else:
                raise ValueError(f"未知的网络结构模式 (Unknown arch_mode): {arch_mode}，请检查 model_name 是否正确！")

            optimizer = tf.keras.optimizers.Adam(learning_rate=5e-4, global_clipnorm=1.0)
            loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)

            model.compile(loss=[loss_fn, loss_fn],
                          loss_weights=loss_weights,
                          optimizer=optimizer,
                          metrics=[['accuracy'], ['accuracy']])

            # 4. Callbacks
            checkpoint_best = ModelCheckpoint(
                filepath=model_checkpoint_path_for_load, monitor=monitor_metric,
                save_best_only=True, save_weights_only=True, mode=monitor_mode, verbose=0)

            checkpoint_unique = ModelCheckpoint(
                filepath=model_checkpoint_path_unique, monitor=monitor_metric,
                save_best_only=True, save_weights_only=False, mode=monitor_mode, verbose=0)

            lr_backtrack = ReduceLRBacktrack(
                best_path=model_checkpoint_path_for_load, monitor=monitor_metric,
                mode=monitor_mode, patience=15, factor=lr_decay_factor, verbose=1)

            early_stopping = EarlyStopping(
                monitor=monitor_metric, mode=monitor_mode, verbose=2, patience=30,
                restore_best_weights=True)

            sample_weights = get_sample_weights([y_train_v, y_train_a])

            # 5. 训练当前折模型
            hist = model.fit([*[x_train[:, i] for i in range(x_train.shape[1])], x_train_peri],
                             [y_train_v, y_train_a],
                             epochs=epochs_n, batch_size=16, verbose=0,
                             sample_weight=sample_weights,
                             callbacks=[checkpoint_best, checkpoint_unique, lr_backtrack, early_stopping],
                             validation_data=(
                                 [*[x_test[:, i] for i in range(x_test.shape[1])], x_test_peri],
                                 [y_test_v, y_test_a]
                             ))

            print(f"  [INFO] 加载受试者 {sub + 1} | 第 {fold + 1} 折 最优权重...")
            model.load_weights(model_checkpoint_path_for_load)

            # ====================================================================
            # 6. 评估当前折模型 & 计算详细指标 (F1, Precision, Recall, AUC)
            # ====================================================================
            test_inputs = [*[x_test[:, i] for i in range(x_test.shape[1])], x_test_peri]

            # 获取基础 evaluate 成绩
            scores = model.evaluate(test_inputs, [y_test_v, y_test_a], verbose=0)

            # 获取预测概率
            y_pred_v_prob, y_pred_a_prob = model.predict(test_inputs, verbose=0)

            # 转换为类别索引
            y_pred_v_labels = np.argmax(y_pred_v_prob, axis=1)
            y_pred_a_labels = np.argmax(y_pred_a_prob, axis=1)
            y_true_v_labels = np.argmax(y_test_v, axis=1)
            y_true_a_labels = np.argmax(y_test_a, axis=1)

            # 计算 AUC (带异常保护，防止某折数据极度不平衡)
            try:
                auc_v = roc_auc_score(y_true_v_labels, y_pred_v_prob[:, 1])
                auc_a = roc_auc_score(y_true_a_labels, y_pred_a_prob[:, 1])
            except ValueError:
                auc_v, auc_a = 0.5, 0.5

            # 计算 Macro F1, Precision, Recall
            f1_v = f1_score(y_true_v_labels, y_pred_v_labels, average='macro')
            f1_a = f1_score(y_true_a_labels, y_pred_a_labels, average='macro')
            prec_v = precision_score(y_true_v_labels, y_pred_v_labels, average='macro', zero_division=0)
            prec_a = precision_score(y_true_a_labels, y_pred_a_labels, average='macro', zero_division=0)
            rec_v = recall_score(y_true_v_labels, y_pred_v_labels, average='macro', zero_division=0)
            rec_a = recall_score(y_true_a_labels, y_pred_a_labels, average='macro', zero_division=0)

            print(f"  第 {fold + 1} 折: 效价(V) Acc={scores[3]*100:.2f}%, F1={f1_v:.4f}, AUC={auc_v:.4f} | 唤醒(A) Acc={scores[4]*100:.2f}%, F1={f1_a:.4f}, AUC={auc_a:.4f}")

            # ====================================================================
            # 7. 提取 "Ours" 模型的可解释性门控参数
            #    - CSV: 保存全局均值 + ROI/token 级摘要 + 索引信息
            #    - NPZ: 保存原始 tensor，供后续细粒度解释性分析
            # ====================================================================
            if arch_mode == 'Ours':
                try:
                    # 截取门控层与相关中间表征
                    inference_model = tf.keras.models.Model(
                        inputs=model.inputs,
                        outputs=[
                            model.get_layer('EEG_Temp_Gate').output,
                            model.get_layer('Peri_Temp_Gate').output,
                            model.get_layer('EEG_Gated_Msg').output,
                            model.get_layer('Peri_Gated_Msg').output,
                            model.get_layer('EEG_ROI_Pooling').output,
                        ]
                    )

                    gate_eeg_vals, gate_peri_vals, eeg_gated_msg_vals, peri_gated_msg_vals, eeg_roi_vals = inference_model.predict(test_inputs, verbose=0)

                    # 全局均值（保留原先最粗粒度指标）
                    gate_eeg_mean = np.mean(gate_eeg_vals, axis=(1, 2))
                    gate_peri_mean = np.mean(gate_peri_vals, axis=(1, 2))

                    # ROI / token 级均值摘要
                    # EEG_Temp_Gate: [N, 8 ROI, d_model]
                    # Peri_Temp_Gate: [N, 8 token, d_model]
                    gate_eeg_roi = np.mean(gate_eeg_vals, axis=2)
                    gate_peri_token = np.mean(gate_peri_vals, axis=2)

                    # 按折保存原始 tensor，便于后续更细粒度分析
                    npz_path = os.path.join(
                        gating_tensor_dir,
                        f'{model_name}_Sub{sub + 1:02d}_Fold{fold + 1}_gates.npz'
                    )
                    np.savez_compressed(
                        npz_path,
                        gate_eeg=gate_eeg_vals,
                        gate_peri=gate_peri_vals,
                        eeg_gated_msg=eeg_gated_msg_vals,
                        peri_gated_msg=peri_gated_msg_vals,
                        eeg_roi_tokens=eeg_roi_vals,
                        y_true_v=y_true_v_labels,
                        y_pred_v=y_pred_v_labels,
                        y_true_a=y_true_a_labels,
                        y_pred_a=y_pred_a_labels,
                        global_segment_index=test_global_indices,
                        trial_id=trial_ids[test_global_indices],
                    )

                    # 遍历这一折里的所有片段，保存 segment 级摘要 + 可回溯索引
                    for idx in range(len(y_true_a_labels)):
                        global_idx = int(test_global_indices[idx])
                        trial_id = int(trial_ids[global_idx])
                        segment_in_trial = int(global_idx % num_segments)

                        record = {
                            'Subject_ID': sub + 1,
                            'Fold': fold + 1,
                            'Segment_Idx_in_Fold': idx,
                            'Global_Segment_Index': global_idx,
                            'Trial_ID': trial_id,
                            'Segment_In_Trial': segment_in_trial,
                            'y_true_v': y_true_v_labels[idx],
                            'y_pred_v': y_pred_v_labels[idx],
                            'y_true_a': y_true_a_labels[idx],
                            'y_pred_a': y_pred_a_labels[idx],
                            'Gate_EEG_GlobalMean': float(gate_eeg_mean[idx]),
                            'Gate_Peri_GlobalMean': float(gate_peri_mean[idx]),
                        }

                        # 追加 ROI / token 级摘要列
                        for roi_idx in range(gate_eeg_roi.shape[1]):
                            record[f'EEG_ROI_{roi_idx + 1}'] = float(gate_eeg_roi[idx, roi_idx])
                        for token_idx in range(gate_peri_token.shape[1]):
                            record[f'Peri_Token_{token_idx + 1}'] = float(gate_peri_token[idx, token_idx])

                        trial_records.append(record)

                except Exception as e:
                    print(f"  [警告] 提取门控参数失败: {e} (可能是消融实验未包含对应门控层)")

            # ---------------------------------------------------------
            # 8. 更新整体成绩记录表
            # ---------------------------------------------------------
            sub_fold_scores.append(scores)
            all_folds_scores_list.append(scores)
            csv_records.append({
                'Subject_ID': sub + 1,
                'Fold': fold + 1,
                'Total_Loss': scores[0],
                'Valence_Acc(%)': scores[3] * 100,
                'Valence_F1': f1_v,
                'Valence_AUC': auc_v,
                'Valence_Precision': prec_v,
                'Valence_Recall': rec_v,
                'Arousal_Acc(%)': scores[4] * 100,
                'Arousal_F1': f1_a,
                'Arousal_AUC': auc_a,
                'Arousal_Precision': prec_a,
                'Arousal_Recall': rec_a
            })

        # 计算该受试者的五折平均成绩 (仅取 evaluate 基础指标作打印展示)
        sub_avg_scores = np.mean(sub_fold_scores, axis=0)
        subject_avg_scores_list.append(sub_avg_scores)

        print(f"\n✅ 受试者 {sub + 1} 五折交叉验证结束 | 平均成绩:")
        print(f"  平均总损失: {sub_avg_scores[0]:.6f}")
        print(f"  平均效价 Acc: {sub_avg_scores[3]*100:.2f}% | 平均唤醒 Acc: {sub_avg_scores[4]*100:.2f}%")
        print("="*50 + "\n")

    # ====================================================================
    # 9. 最终数据保存
    # ====================================================================
    os.makedirs(metrics_dir, exist_ok=True)

    # 保存原始的 PKL 格式 (兼容后续可能的旧代码读取)
    with open(os.path.join(metrics_dir, f'{model_name}_scores_SI.pkl'), 'wb') as fl:
        pickle.dump(subject_avg_scores_list, fl)

    df_results = pd.DataFrame(csv_records)

    # 保存包含所有高级指标的详细 CSV
    csv_detail_path = os.path.join(metrics_dir, f'{model_name}_AllFolds_Details.csv')
    df_results.to_csv(csv_detail_path, index=False, encoding='utf-8-sig')
    print(f"\n📁 [保存成功] 包含 F1, AUC, Recall 等的每一折详细成绩已保存至: {csv_detail_path}")

    # 保存受试者平均成绩 CSV (用于论文快速制表)
    df_avg = df_results.groupby('Subject_ID').mean().reset_index()
    df_avg = df_avg.drop(columns=['Fold'])
    csv_avg_path = os.path.join(metrics_dir, f'{model_name}_Subject_Averages.csv')
    df_avg.to_csv(csv_avg_path, index=False, encoding='utf-8-sig')
    print(f"📁 [保存成功] 受试者平均成绩(含所有高阶指标)已保存至: {csv_avg_path}")

    # 保存可解释性门控分析数据 (仅 Ours 模型有数据)
    if trial_records:
        df_trials = pd.DataFrame(trial_records)
        csv_trials_path = os.path.join(metrics_dir, f'{model_name}_Trial_Gating_Analysis.csv')
        df_trials.to_csv(csv_trials_path, index=False, encoding='utf-8-sig')
        print(f"📁 [保存成功] Segment 级门控摘要数据已保存至: {csv_trials_path}")
        print(f"📁 [保存成功] 原始门控 tensor 已按折保存至目录: {gating_tensor_dir}")

    mean_v_acc = np.mean([s[3] for s in subject_avg_scores_list])
    mean_a_acc = np.mean([s[4] for s in subject_avg_scores_list])
    print(f"\n🎉 实验结束！32名受试者平均效价(Valence)准确率: {mean_v_acc*100:.2f}% | 平均唤醒(Arousal)准确率: {mean_a_acc*100:.2f}%")
