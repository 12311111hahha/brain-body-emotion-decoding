import os
import random

import numpy as np
import scipy.io as sio

from tensorflow.keras.utils import to_categorical

from sklearn import preprocessing

import pickle
def load_data(dataset_dir, subject_n=32, img_size=(8, 9, 8), number_of_inputs=1,
              features_type='multi', num_classes=2, frames_per_subject=4800, seed=7):
    
    img_rows, img_cols, num_chan = img_size
    prefixs = ['DE_s', 'PSD_s']
    if features_type == 'DE':
        prefixs = prefixs[:1]
    elif features_type == 'PSD':
        prefixs = prefixs[1:]
    elif features_type != 'multi':
        raise NotImplementedError()
    
    # 在循环前先加载第一个 subject 的数据来确定 frames_per_subject
    first_subject = '01'
    file_path = os.path.join(dataset_dir, prefixs[0] + first_subject)
    file = sio.loadmat(file_path)
    frames_per_subject = file['data'].shape[0]
    print(f"Detected frames per subject: {frames_per_subject}")
    


    samples_number_per_subject = int(frames_per_subject / number_of_inputs)  # tested only for [1...6] range
    # samples_numbers_list = list(range(samples_number_per_subject))

    random.seed(seed)

    y_a_list = []
    y_v_list = []

    x_list = []

    subject_id_list = []

    for i in range(subject_n):
        short_name = f'{i + 1:02}'
        # random.shuffle(samples_numbers_list)
        print("\nprocessing: ", short_name, "......")
        file_path = os.path.join(dataset_dir, prefixs[0] + short_name)
        file = sio.loadmat(file_path)


        data = file['data']
        print("data(EEG)     shape:", data.shape)
        print(file['valence_labels'].shape)
        # print(file['valence_labels'])
        y_v = file['valence_labels'][0]
        y_a = file['arousal_labels'][0]
        print(y_v.shape)
        y_v = to_categorical(y_v, num_classes)
        y_a = to_categorical(y_a, num_classes)
        print("y_v    shape", y_v.shape)

        if len(prefixs) > 0:
            for prefix in prefixs[1:]:
                file_path = os.path.join(dataset_dir, prefix + short_name)
                file = sio.loadmat(file_path)
                data = np.concatenate([data, file['data']], axis=1)


        one_falx = data.transpose([0, 2, 3, 1])#[40*120, 4, 8, 9] to [40*120, 8, 9, 4]
        one_falx = one_falx.reshape((-1, number_of_inputs, img_rows, img_cols, num_chan))#[40*120, 8, 9, 4] to [40*120, 1, 8, 9, 4] 
        one_y_v = np.empty([0, 2])
        one_y_a = np.empty([0, 2])

        for j in range(int(len(y_a) // number_of_inputs)):
            one_y_v = np.vstack((one_y_v, y_v[j * number_of_inputs]))
            one_y_a = np.vstack((one_y_a, y_a[j * number_of_inputs]))

        # one_falx = one_falx[samples_numbers_list]
        # one_y_a = one_y_a[samples_numbers_list]
        # one_y_v = one_y_v[samples_numbers_list]

        subject_id = np.array([i] * samples_number_per_subject)

        y_a_list.append(one_y_a)
        y_v_list.append(one_y_v)

        x_list.append(one_falx)
        subject_id_list.append(subject_id)

    y_a_all_subject = np.concatenate(y_a_list)
    y_v_all_subject = np.concatenate(y_v_list)

    x_all_subject = np.concatenate(x_list)
    all_subject_id = np.concatenate(subject_id_list)

    # n = 40*20

    # y_a_all_subject = y_a_all_subject[:n]
    # y_v_all_subject = y_v_all_subject[:n]
    # x_all_subject = x_all_subject[:n]
    # all_subject_id = all_subject_id[:n]




    print("y_a_all_subject    shape", y_a_all_subject.shape)  #[32*40*120,2]  ([sub*trial*segment,one_hot])
    print("y_v_all_subject     shape", y_v_all_subject.shape)  #[32*40*120,2]  ([sub*trial*segment,one_hot])
    print("x_all_subject     shape", x_all_subject.shape)   #[32*40*120, 1, 8, 9, 4] ([sub*trial*segment, 1, 电极分布, frequency_domain)
    print("all_subject_id     shape", all_subject_id.shape)#[32*40*120]



    return y_a_all_subject, y_v_all_subject, x_all_subject, all_subject_id

def load_data_peri_add(dataset_dir, n_features, subject_n,features_type):
    prefixs = ['DE_peri_s', 'PSD_peri_s', 'std_peri_s', 'mean_peri_s']
    prefixs = ['all_features_peri_s']


    


    # if features_type == 'DE':
    #     prefixs = prefixs[:1]
    # elif features_type == 'PSD':
    #     prefixs = prefixs[1:]
    # elif features_type != 'multi':
    #     raise NotImplementedError()
    
    x_all_subject = []

    for i in range(subject_n):
        short_name = f'{i + 1:02}'

        print("\nprocessing: ", short_name, "......")
        file_path = os.path.join(dataset_dir, prefixs[0] + short_name)
        file = sio.loadmat(file_path)
        data = file['data']#(40, 20, 8, n_features)

        # data = preprocessing.scale(data, axis=1, with_mean=True, with_std=True, copy=True)

        data = data.reshape(40*20, 8, n_features)

        result_list = []

        result_list_all = []
        for dim in range(8):
            # 获取当前维度（槽位）的所有数据，形状为 (800, n_features)
            current_dim_data = data[:, dim, :]
            
            # 定义当前维度要保留的特征索引
            # 扩展到每个通道8个特征（原有5个 + 新增3个）
            
            if dim == 0:
                indices = [10, 24, 29, 30, 37, 15, 20, 35]  # 8个特征
            elif dim == 1:
                indices = [5, 23, 29, 31, 36, 10, 15, 20]   # 8个特征
            elif dim == 2:
                indices = [4, 5, 18, 22, 29, 10, 15, 30]    # 8个特征
            elif dim == 3:
                indices = [4, 14, 17, 18, 33, 10, 20, 25]   # 8个特征
            elif dim == 4:
                indices = [21, 22, 29, 35, 39, 10, 15, 25]  # 8个特征
            elif dim == 5:
                indices = [0, 13, 21, 35, 36, 10, 15, 25]   # 8个特征
            elif dim == 6:
                indices = [17, 25, 30, 34, 38, 10, 15, 20]  # 8个特征
            elif dim == 7:
                indices = [12, 17, 25, 34, 39, 10, 15, 20]  # 8个特征
            
            # 选取当前维度的特定特征，形状为 (800, len(indices))
            selected_data = current_dim_data[:, indices]
            result_list.append(selected_data)

        result_list = np.array(result_list)
        result_list = result_list.transpose([1, 0, 2])
        result_list = result_list.reshape(40*20, 8*8)  # 改为 8*8=64
        # data = data.reshape(40*20, 8*n_features)

        
        print(f"peri data shape ::: : {result_list.shape}")  
        # print(f"peri data shape ::: : {data.shape}")  

        x_all_subject.append(result_list)

    x_all_subject = np.concatenate(x_all_subject, axis=0)

    print("x_all_subject", x_all_subject.shape)  #[32*40*segment, channel*feature] 

    return  x_all_subject




def load_data_peri(dataset_dir, subject_n=32, features_type='multi'):

    prefixs = ['DE_peri_s', 'PSD_peri_s', 'std_peri_s', 'mean_peri_s']



    # if features_type == 'DE':
    #     prefixs = prefixs[:1]
    # elif features_type == 'PSD':
    #     prefixs = prefixs[1:]
    # elif features_type != 'multi':
    #     raise NotImplementedError()
    
    x_all_subject = []

    for i in range(subject_n):
        short_name = f'{i + 1:02}'

        print("\nprocessing: ", short_name, "......")
        file_path = os.path.join(dataset_dir, prefixs[0] + short_name)
        file = sio.loadmat(file_path)
        data = file['data']

        # data = preprocessing.scale(data, axis=1, with_mean=True, with_std=True, copy=True)
        


        if len(prefixs) > 0:
            for prefix in prefixs[1:]:
                file_path = os.path.join(dataset_dir, prefix + short_name)
                file = sio.loadmat(file_path)
                data = np.concatenate([data, file['data']], axis=1)#[40*120, 16]

        data = data.reshape(-1, len(prefixs), 8).transpose(0, 2, 1).reshape(-1, 8, len(prefixs))
        # data = data.reshape(40*120, len(prefixs), 8).transpose(0, 2, 1).reshape(40*120, 8*len(prefixs))


        print ("peri data shape ::: ", data.shape)


        x_all_subject.append(data)

    x_all_subject = np.concatenate(x_all_subject, axis=0)




    

  #[32*40*120, 16] ([sub*trial*segment, channel*feature)


    return  x_all_subject

# 在 load_data_peri_add 函数后添加新函数
def load_data_peri_add_all_features(dataset_dir, n_features, subject_n, features_type):
    """
    加载全部40个特征的peri数据（每个通道使用全部40个特征）
    返回形状: [N, 8*40] = [N, 320]
    """
    prefixs = ['all_features_peri_s']
    
    x_all_subject = []

    for i in range(subject_n):
        short_name = f'{i + 1:02}'
        print("\nprocessing: ", short_name, "......")
        file_path = os.path.join(dataset_dir, prefixs[0] + short_name)
        file = sio.loadmat(file_path)
        data = file['data']  # (40, 20, 8, n_features)

        # 直接reshape，不使用特征选择
        data = data.reshape(40*20, 8, n_features)  # (800, 8, 40)
        
        # 保持通道结构，每个通道使用全部40个特征
        # reshape为 (800, 8*40) = (800, 320)
        data = data.reshape(40*20, 8*n_features)
        
        print(f"peri data shape (all features) ::: {data.shape}")
        x_all_subject.append(data)

    x_all_subject = np.concatenate(x_all_subject, axis=0)
    print("x_all_subject (all features)", x_all_subject.shape)  # [32*40*segment, 8*40]
    
    return x_all_subject



























def load_data_peri_dynamic(dataset_dir, n_features, subject_n, features_type, 
                          n_features_per_channel, importance_file):
    """
    根据特征重要性动态选择每个通道的 top-k 特征
    
    Parameters:
    -----------
    dataset_dir : str
        数据目录
    n_features : int
        原始特征数量 (40)
    subject_n : int
        被试数量 (32)
    features_type : str
        特征类型 ('multi')
    n_features_per_channel : int
        每个通道选择的特征数量 (5-15)
    importance_file : str
        特征重要性文件路径
        
    Returns:
    --------
    x_all_subject : np.ndarray
        Shape: (25600, 8 * n_features_per_channel)
    """
    
    # 加载特征重要性
    with open(importance_file, 'rb') as f:
        importance_data = pickle.load(f)
    
    importance_per_channel = importance_data['importance_per_channel']  # (8, 40)
    
    # 为每个通道选择 top-k 特征
    selected_indices_per_channel = []
    for ch_idx in range(8):
        # 获取该通道特征的重要性排序
        top_indices = np.argsort(importance_per_channel[ch_idx])[::-1][:n_features_per_channel]
        # 按索引排序，保持原始顺序
        top_indices = np.sort(top_indices)
        selected_indices_per_channel.append(top_indices)
    
    print(f"\n>>> 每个通道选择 {n_features_per_channel} 个特征")
    for ch_idx in range(8):
        print(f"Channel {ch_idx}: {selected_indices_per_channel[ch_idx].tolist()}")
    
    # 加载数据
    prefixs = ['all_features_peri_s']
    x_all_subject = []

    for i in range(subject_n):
        short_name = f'{i + 1:02}'
        print(f"\nprocessing:  {short_name} ......")
        
        file_path = os.path.join(dataset_dir, prefixs[0] + short_name)
        file = sio.loadmat(file_path)
        data = file['data']  # (40, 20, 8, n_features)
        
        data = data.reshape(40*20, 8, n_features)  # (800, 8, 40)
        
        result_list = []
        for ch_idx in range(8):
            current_channel_data = data[:, ch_idx, :]  # (800, 40)
            selected_features = current_channel_data[:, selected_indices_per_channel[ch_idx]]  # (800, k)
            result_list.append(selected_features)
        
        # result_list: 8 个 (800, k) -> (800, 8, k) -> (800, 8*k)
        result_array = np.stack(result_list, axis=1)  # (800, 8, k)
        result_array = result_array.reshape(800, 8 * n_features_per_channel)
        
        print(f"peri data shape: {result_array.shape}")
        x_all_subject.append(result_array)

    x_all_subject = np.concatenate(x_all_subject, axis=0)
    print(f"\nx_all_subject {x_all_subject.shape}")
    
    return x_all_subject