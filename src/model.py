import numpy as np
import tensorflow as tf
from tensorflow.keras import regularizers
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Layer, Input, Conv2D, SeparableConv2D, BatchNormalization, Dropout,
    MaxPooling2D, Dense, Reshape, Concatenate, Multiply, Lambda, Add,
    LayerNormalization, MultiHeadAttention, GlobalAveragePooling2D,
    Activation, GaussianNoise, Conv1D, GlobalAveragePooling1D,
    GlobalMaxPooling1D, Flatten
)

# -----------------------
# Global regularization
# -----------------------
REG_RATE = 1e-4
GLOBAL_REG = regularizers.l2(REG_RATE)


# =====================
# Utility / Custom layers
# =====================
@tf.keras.utils.register_keras_serializable()
class LearnablePositionalEncoding(Layer):
    def __init__(self, seq_len, d_model, name="learnable_pos_enc", **kwargs):
        super().__init__(name=name, **kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def build(self, input_shape):
        self.pos_weights = self.add_weight(
            name="pos_weights",
            shape=(1, self.seq_len, self.d_model),
            initializer="random_normal",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        return x + self.pos_weights

    def get_config(self):
        config = super().get_config()
        config.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return config


@tf.keras.utils.register_keras_serializable()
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


@tf.keras.utils.register_keras_serializable()
def map_eeg_to_grid(eeg_tokens):
    eeg_map = tf.constant(build_eeg_mask_map(), dtype=tf.int32)
    feature_dim = tf.shape(eeg_tokens)[-1]
    batch_size = tf.shape(eeg_tokens)[0]
    grid = tf.zeros([batch_size, 8, 9, feature_dim], dtype=tf.float32)

    for ch_idx in range(32):
        mask = tf.cast(tf.equal(eeg_map, ch_idx), tf.float32)  
        mask = tf.expand_dims(mask, axis=-1)                   

        ch_feat = eeg_tokens[:, ch_idx, :]                    
        ch_feat = tf.expand_dims(ch_feat, axis=1)             
        ch_feat = tf.expand_dims(ch_feat, axis=1)             

        grid += ch_feat * mask

    return grid


@tf.keras.utils.register_keras_serializable()
def extract_eeg_channels(eeg_input):
    eeg_map = build_eeg_mask_map()
    ch_indices = np.unique(eeg_map[eeg_map >= 0])
    coords = {}
    for ch in ch_indices:
        pos = np.argwhere(eeg_map == ch)[0]
        coords[ch] = (pos[0], pos[1])

    channels = []
    for ch in ch_indices:
        y, x = coords[ch]
        channels.append(eeg_input[:, y, x, :])

    return tf.stack(channels, axis=1)


@tf.keras.utils.register_keras_serializable()
class ModalityDropout(Layer):
    def __init__(self, eeg_drop_rate=0.10, peri_drop_rate=0.10, **kwargs):
        super().__init__(**kwargs)
        self.eeg_drop_rate = eeg_drop_rate
        self.peri_drop_rate = peri_drop_rate

    def call(self, inputs, training=None):
        eeg_feat, peri_feat = inputs
        if not training:
            return eeg_feat, peri_feat

        batch_size = tf.shape(eeg_feat)[0]
        rand_eeg = tf.random.uniform([batch_size, 1, 1])
        rand_peri = tf.random.uniform([batch_size, 1, 1])

        eeg_mask = tf.cast(rand_eeg >= self.eeg_drop_rate, tf.float32)
        peri_mask = tf.cast(rand_peri >= self.peri_drop_rate, tf.float32)

        both_dropped = tf.logical_and(tf.equal(eeg_mask, 0.0), tf.equal(peri_mask, 0.0))
        eeg_mask = tf.where(both_dropped, tf.ones_like(eeg_mask), eeg_mask)
        peri_mask = tf.where(both_dropped, tf.ones_like(peri_mask), peri_mask)

        return eeg_feat * eeg_mask, peri_feat * peri_mask

    def get_config(self):
        config = super().get_config()
        config.update({
            "eeg_drop_rate": self.eeg_drop_rate,
            "peri_drop_rate": self.peri_drop_rate,
        })
        return config


# =====================
# Vanilla / Fusion-Friendly Backbones
# =====================
def create_eeg_backbone_balanced(input_dim, dropout_rate):
    eeg_input = Input(shape=input_dim, name='EEG_Backbone_Input')

    x = Conv2D(16, (3, 3), padding='same', activation='gelu', kernel_regularizer=GLOBAL_REG)(eeg_input)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(dropout_rate * 0.8)(x)

    x = SeparableConv2D(32, (3, 3), padding='same', activation='gelu',
                        depthwise_regularizer=GLOBAL_REG, pointwise_regularizer=GLOBAL_REG)(x)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)

    x = GlobalAveragePooling2D()(x)
    x = Dense(32, activation='gelu', kernel_regularizer=GLOBAL_REG)(x)
    x = LayerNormalization()(x)
    x = Dropout(dropout_rate * 1.1)(x)

    return Model(eeg_input, x, name='EEG_Backbone_Vanilla')


def create_peri_backbone_balanced(input_shape, dropout_rate):
    peri_input = Input(shape=input_shape, name='Peri_Backbone_Input')

    x = LayerNormalization()(peri_input)
    x = Dense(32, activation='gelu', kernel_regularizer=GLOBAL_REG)(x)

    x = Conv1D(48, kernel_size=3, padding='same', activation='gelu', kernel_regularizer=GLOBAL_REG)(x)
    x = LayerNormalization()(x)
    x = Dropout(dropout_rate * 0.5)(x)

    x = Conv1D(64, kernel_size=3, padding='same', activation='gelu', kernel_regularizer=GLOBAL_REG)(x)
    x = LayerNormalization()(x)
    x = Dropout(dropout_rate * 0.5)(x)

    avg_feat = GlobalAveragePooling1D()(x)
    max_feat = GlobalMaxPooling1D()(x)
    x = Concatenate()([avg_feat, max_feat])

    x = Dense(96, activation='gelu', kernel_regularizer=GLOBAL_REG)(x)
    x = LayerNormalization()(x)
    x = Dropout(dropout_rate)(x)

    return Model(peri_input, x, name='Peri_Backbone_Balanced')


# =====================
# Brain-Body Coupling Modules
# =====================
@tf.keras.utils.register_keras_serializable()
class ROIPoolingLayer(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.roi_indices = [
            [0, 1, 2, 3], [16, 17, 19, 20], [4, 5, 6, 7], [21, 22, 24, 25],
            [8, 9, 10, 11, 12, 13], [26, 27, 28, 29, 30, 31], [18, 23], [14, 15]
        ]

    def call(self, inputs):
        roi_tokens = []
        for indices in self.roi_indices:
            gathered = tf.gather(inputs, indices, axis=1) 
            pooled = tf.reduce_mean(gathered, axis=1)     
            roi_tokens.append(pooled)
        return tf.stack(roi_tokens, axis=1)             

    # === 新增以下部分 ===
    def get_config(self):
        config = super().get_config()
        # 因为没有需要保存的外部超参数，直接返回父类 config 即可
        return config  


@tf.keras.utils.register_keras_serializable()
class ROIWriteBackGateLayer(Layer):
    def __init__(self, gate_bias=-1.0, **kwargs):
        super().__init__(**kwargs)
        self.gate_bias = gate_bias
        roi_indices = [
            [0, 1, 2, 3], [16, 17, 19, 20], [4, 5, 6, 7], [21, 22, 24, 25],
            [8, 9, 10, 11, 12, 13], [26, 27, 28, 29, 30, 31], [18, 23], [14, 15]
        ]
        self.channel_to_roi = np.zeros(32, dtype=np.int32)
        for roi_idx, channels in enumerate(roi_indices):
            for ch in channels:
                self.channel_to_roi[ch] = roi_idx

    def build(self, input_shape):
        dim = input_shape[0][-1]
        self.gate_dense = Dense(
            dim,
            activation='sigmoid',
            kernel_regularizer=GLOBAL_REG,
            bias_initializer=tf.keras.initializers.Constant(self.gate_bias)
        )
        super().build(input_shape)

    def call(self, inputs):
        orig_tokens, roi_updates = inputs 
        gathered_updates = tf.gather(roi_updates, self.channel_to_roi, axis=1) 
        concat_feat = tf.concat([orig_tokens, gathered_updates], axis=-1)
        gate = self.gate_dense(concat_feat) 
        return orig_tokens + gate * gathered_updates
    
    def get_config(self):
        config = super().get_config()
        config.update({"gate_bias": self.gate_bias})
        return config
    
@tf.keras.utils.register_keras_serializable()
class TokenWriteBackGateLayer(Layer):
    def __init__(self, gate_bias=-1.0, **kwargs):
        super().__init__(**kwargs)
        self.gate_bias = gate_bias

    def build(self, input_shape):
        dim = input_shape[0][-1]
        self.gate_dense = Dense(
            dim,
            activation='sigmoid',
            kernel_regularizer=GLOBAL_REG,
            bias_initializer=tf.keras.initializers.Constant(self.gate_bias)
        )
        super().build(input_shape)

    def call(self, inputs):
        orig_tokens, updates = inputs
        concat_feat = tf.concat([orig_tokens, updates], axis=-1)
        gate = self.gate_dense(concat_feat)
        return orig_tokens + gate * updates

    def get_config(self):
        config = super().get_config()
        config.update({
            "gate_bias": self.gate_bias
        })
        return config


@tf.keras.utils.register_keras_serializable()
def brain_body_coupling(eeg_input, peri_input, d_model=32, num_heads=4, attn_dropout=0.10, ablation_mode='Ours'):
    
    # 1. Tokenization & Positional Encoding
    eeg_tokens = Lambda(extract_eeg_channels, name='EEG_Tokenize')(eeg_input)  
    eeg_tokens = Dense(d_model, activation='gelu', kernel_regularizer=GLOBAL_REG, name='EEG_Input_Proj')(eeg_tokens)
    eeg_tokens = LearnablePositionalEncoding(seq_len=32, d_model=d_model, name='EEG_LPI')(eeg_tokens)
    eeg_tokens = LayerNormalization(name='EEG_Input_LN')(eeg_tokens)

    peri_tokens = Reshape((8, 8), name='Peri_Reshape')(peri_input)             
    peri_tokens = Dense(d_model, activation='gelu', kernel_regularizer=GLOBAL_REG, name='Peri_Input_Proj')(peri_tokens)
    peri_tokens = LearnablePositionalEncoding(seq_len=8, d_model=d_model, name='Peri_LPI')(peri_tokens)
    peri_tokens = LayerNormalization(name='Peri_Input_LN')(peri_tokens)

    eeg_tokens, peri_tokens = ModalityDropout(eeg_drop_rate=0.10, peri_drop_rate=0.10)([eeg_tokens, peri_tokens])

    # 2. ROI Pooling
    eeg_roi_tokens = ROIPoolingLayer(name='EEG_ROI_Pooling')(eeg_tokens)

    # 3. 基础投影层
    eeg_common  = Dense(d_model, activation='gelu', kernel_regularizer=GLOBAL_REG, name='EEG_Common_Proj')(eeg_roi_tokens)
    peri_common  = Dense(d_model, activation='gelu', kernel_regularizer=GLOBAL_REG, name='Peri_Common_Proj')(peri_tokens)

    # 4. 跨模态注意力 
    eeg_msg = MultiHeadAttention(num_heads=num_heads, key_dim=d_model//num_heads, dropout=attn_dropout, name='EEG_Cross_Attn')(eeg_common, peri_common, peri_common)
    peri_msg = MultiHeadAttention(num_heads=num_heads, key_dim=d_model//num_heads, dropout=attn_dropout, name='Peri_Cross_Attn')(peri_common, eeg_common, eeg_common)
    
    if ablation_mode == 'NoCross':  
        eeg_msg = Lambda(lambda x: x * 0.0, name='Ablate_EEG_Msg')(eeg_msg)
        peri_msg = Lambda(lambda x: x * 0.0, name='Ablate_Peri_Msg')(peri_msg)

    # 5. 门控准备与密集层定义 (Ours: 默认应用 RegHalf 策略)
    eeg_gate_logits = Dense(d_model, activation=None, bias_initializer='zeros', 
                            kernel_regularizer=regularizers.l2(REG_RATE * 0.5), name='EEG_Gate_Dense')(eeg_msg)
    peri_gate_logits = Dense(d_model, activation=None, bias_initializer='zeros', 
                             kernel_regularizer=regularizers.l2(REG_RATE * 0.5), name='Peri_Gate_Dense')(peri_msg)

    # 6. 门控激活计算
    if ablation_mode == 'NoGate': 
        eeg_gate = Lambda(lambda x: tf.ones_like(x), name='Ablate_EEG_Gate')(eeg_gate_logits)
        peri_gate = Lambda(lambda x: tf.ones_like(x), name='Ablate_Peri_Gate')(peri_gate_logits)
    elif ablation_mode == 'Ours_TempSmooth':
        # 仅保留了平滑温度的测试分支
        eeg_gate = Lambda(lambda x: tf.nn.sigmoid(x / 1.0), name='EEG_Temp_Gate')(eeg_gate_logits)
        peri_gate = Lambda(lambda x: tf.nn.sigmoid(x / 1.0), name='Peri_Temp_Gate')(peri_gate_logits)
    else:
        # Ours 默认温度系数
        eeg_gate = Lambda(lambda x: tf.nn.sigmoid(x / 0.5), name='EEG_Temp_Gate')(eeg_gate_logits)
        peri_gate = Lambda(lambda x: tf.nn.sigmoid(x / 0.5), name='Peri_Temp_Gate')(peri_gate_logits)
    
    eeg_gated_msg = Multiply(name='EEG_Gated_Msg')([eeg_gate, eeg_msg])
    peri_gated_msg = Multiply(name='Peri_Gated_Msg')([peri_gate, peri_msg])

    # 7. ROI 更新量计算
    eeg_roi_update = LayerNormalization(name='EEG_Update_LN')(eeg_gated_msg)
    peri_update = LayerNormalization(name='Peri_Update_LN')(peri_gated_msg)

    # 8. Write-Back 写回 
    eeg_tokens = ROIWriteBackGateLayer(gate_bias=-1.0, name='EEG_Feature_Gate_WriteBack')([eeg_tokens, eeg_roi_update])
    
    if ablation_mode == 'SymmetricGate':
        peri_tokens = TokenWriteBackGateLayer(gate_bias=-1.0, name='Peri_Feature_Gate_WriteBack')([peri_tokens, peri_update])
    else:
        peri_tokens = peri_update

    # 9. FFN
    eeg_ffn = Dense(d_model * 2, activation='gelu', kernel_regularizer=GLOBAL_REG, name='EEG_FFN_1')(eeg_tokens)
    eeg_ffn = Dense(d_model, activation=None, kernel_regularizer=GLOBAL_REG, name='EEG_FFN_2')(eeg_ffn)
    eeg_tokens = LayerNormalization(name='EEG_FFN_LN')(Add()([eeg_tokens, eeg_ffn]))

    peri_ffn = Dense(d_model * 2, activation='gelu', kernel_regularizer=GLOBAL_REG, name='Peri_FFN_1')(peri_tokens)
    peri_ffn = Dense(d_model, activation=None, kernel_regularizer=GLOBAL_REG, name='Peri_FFN_2')(peri_ffn)
    peri_tokens = LayerNormalization(name='Peri_FFN_LN')(Add()([peri_tokens, peri_ffn]))

    # 10. Restore Structures
    eeg_tokens = Dense(24, activation='gelu', kernel_regularizer=GLOBAL_REG, name='EEG_Restore_Proj')(eeg_tokens)
    eeg_grid = Lambda(map_eeg_to_grid, name='EEG_Restore_Grid')(eeg_tokens)   
    peri_tokens = Dense(24, activation='gelu', kernel_regularizer=GLOBAL_REG, name='Peri_Restore_Proj')(peri_tokens)
    
    return eeg_grid, peri_tokens


@tf.keras.utils.register_keras_serializable()
def create_MT_CNN(img_size=(8, 9, 8), dropout_rate=0.3, ablation_mode='Ours'):
    
    eeg_input = Input(shape=img_size, name='EEG_input')
    peri_input = Input(shape=(8 * 8,), name='Peri_input')

    eeg_noise = GaussianNoise(0.015)(eeg_input)
    peri_noise = GaussianNoise(0.015)(peri_input)

    # 干净彻底的 Vanilla_PAM 拦截
    if ablation_mode == 'Vanilla_PAM':
        eeg_coupled = Dense(24, activation='gelu', name='Vanilla_EEG_Proj')(eeg_noise)
        peri_reshaped = Reshape((8, 8), name='Vanilla_Peri_Reshape')(peri_noise)
        peri_coupled = Dense(24, activation='gelu', name='Vanilla_Peri_Proj')(peri_reshaped)
    else:
        eeg_coupled, peri_coupled = brain_body_coupling(
            eeg_noise, peri_noise, 
            d_model=32, num_heads=2, attn_dropout=0.10, 
            ablation_mode=ablation_mode
        )

    eeg_backbone = create_eeg_backbone_balanced((8, 9, 24), dropout_rate)
    peri_backbone = create_peri_backbone_balanced((8, 24), dropout_rate)

    eeg_feat = eeg_backbone(eeg_coupled)    
    peri_feat = peri_backbone(peri_coupled) 

    eeg_proj = Dense(32, activation='gelu', kernel_regularizer=GLOBAL_REG)(eeg_feat)
    peri_proj = Dense(32, activation='gelu', kernel_regularizer=GLOBAL_REG)(peri_feat)

    # 后端融合判断
    # 修正：Vanilla_PAM 和 Concat 都使用最朴素的拼接操作，确保基线纯净度
    if ablation_mode in ['Concat', 'Vanilla_PAM']:   
        fusion = Concatenate(name='Fusion_Concat_Naive')([eeg_proj, peri_proj])
    elif ablation_mode == 'FusionAdd':
        fusion = Add(name='Fusion_Add_Naive')([eeg_proj, peri_proj])
    else: 
        # Ours, NoCross, NoGate 均使用启发式交互融合
        inter = Multiply(name='Modality_Interaction_Mult')([eeg_proj, peri_proj])
        fusion = Concatenate(name='Heuristic_Fusion_Concat')([eeg_proj, peri_proj, inter])

    fusion = LayerNormalization(name='Fusion_LN')(fusion)
    fusion = Dense(32, activation='gelu', kernel_regularizer=GLOBAL_REG)(fusion)
    fusion = Dropout(dropout_rate * 0.8)(fusion)

    v_x = Dense(16, activation='gelu', kernel_regularizer=GLOBAL_REG)(fusion)
    a_x = Dense(16, activation='gelu', kernel_regularizer=GLOBAL_REG)(fusion)

    logits_v = Dense(2, activation=None, name='logits_v')(v_x)
    logits_a = Dense(2, activation=None, name='logits_a')(a_x)
    out_v = Activation('softmax', name='out_v')(logits_v)
    out_a = Activation('softmax', name='out_a')(logits_a)

    return Model(inputs=[eeg_input, peri_input], outputs=[out_v, out_a], name=f'MT_CNN_{ablation_mode}')




    import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Reshape, Lambda, Dropout, Activation
from tensorflow.keras.layers import Layer

# ---------------------------------------------------------
# 自定义层：实现权重绑定 (Tied Weights) 的 BDDAE 核心逻辑
# ---------------------------------------------------------
@tf.keras.utils.register_keras_serializable()
class TiedBDDAECore(Layer):
    def __init__(self, h_eeg_dim=256, h_bio_dim=32, joint_dim=128, **kwargs):
        super(TiedBDDAECore, self).__init__(**kwargs)
        self.h_eeg_dim = h_eeg_dim
        self.h_bio_dim = h_bio_dim
        self.joint_dim = joint_dim

    def build(self, input_shape):
        # input_shape: [(Batch, 256), (Batch, 64)]
        eeg_dim = input_shape[0][-1]  # 256
        bio_dim = input_shape[1][-1]  # 64

        # --- 编码器权重 (可训练) ---
        self.W_eeg = self.add_weight(shape=(eeg_dim, self.h_eeg_dim), initializer='glorot_uniform', name='W_eeg')
        self.b_eeg = self.add_weight(shape=(self.h_eeg_dim,), initializer='zeros', name='b_eeg')

        self.W_bio = self.add_weight(shape=(bio_dim, self.h_bio_dim), initializer='glorot_uniform', name='W_bio')
        self.b_bio = self.add_weight(shape=(self.h_bio_dim,), initializer='zeros', name='b_bio')

        self.W_joint = self.add_weight(shape=(self.h_eeg_dim + self.h_bio_dim, self.joint_dim), initializer='glorot_uniform', name='W_joint')
        self.b_joint = self.add_weight(shape=(self.joint_dim,), initializer='zeros', name='b_joint')

        # --- 解码器偏置 (独立可训练，权重则复用编码器的转置) ---
        self.b_dec_joint = self.add_weight(shape=(self.h_eeg_dim + self.h_bio_dim,), initializer='zeros', name='b_dec_joint')
        self.b_dec_eeg = self.add_weight(shape=(eeg_dim,), initializer='zeros', name='b_dec_eeg')
        self.b_dec_bio = self.add_weight(shape=(bio_dim,), initializer='zeros', name='b_dec_bio')

        super(TiedBDDAECore, self).build(input_shape)

    def call(self, inputs):
        eeg_feat, bio_feat = inputs

        # 1. 编码 (Encoding)
        h_eeg = tf.nn.sigmoid(tf.matmul(eeg_feat, self.W_eeg) + self.b_eeg)
        h_bio = tf.nn.sigmoid(tf.matmul(bio_feat, self.W_bio) + self.b_bio)

        # 拼接并进行联合编码
        concat_h = tf.concat([h_eeg, h_bio], axis=-1)
        h_joint = tf.nn.sigmoid(tf.matmul(concat_h, self.W_joint) + self.b_joint)

        # 2. 解码 (Decoding) - 严格使用转置矩阵
        # 注意 transpose_b=True 相当于对 self.W_joint 进行了 .T 操作
        d_joint = tf.nn.sigmoid(tf.matmul(h_joint, self.W_joint, transpose_b=True) + self.b_dec_joint)

        # 拆分联合表示
        d_h_eeg, d_h_bio = tf.split(d_joint, [self.h_eeg_dim, self.h_bio_dim], axis=-1)

        # 重构原始输入
        recon_eeg = tf.nn.sigmoid(tf.matmul(d_h_eeg, self.W_eeg, transpose_b=True) + self.b_dec_eeg)
        recon_bio = tf.nn.sigmoid(tf.matmul(d_h_bio, self.W_bio, transpose_b=True) + self.b_dec_bio)

        # 返回重构特征和联合表示（用于后续分类）
        return recon_eeg, recon_bio, h_joint

    def get_config(self):
        config = super(TiedBDDAECore, self).get_config()
        config.update({
            "h_eeg_dim": self.h_eeg_dim,
            "h_bio_dim": self.h_bio_dim,
            "joint_dim": self.joint_dim
        })
        return config


# ---------------------------------------------------------
# 模型构建接口：严格对齐 MTCNN 的 Input 和 Output
# ---------------------------------------------------------
def create_TF_BDDAE(img_size=(8, 9, 8), peri_size=(64,), h_eeg_dim=256, h_bio_dim=32, joint_dim=128, dropout_rate=0.1):
    # 1. 定义与 MTCNN 一致的输入
    eeg_input = Input(shape=img_size, name='EEG_input')      # (Batch, 8, 9, 8)
    peri_input = Input(shape=peri_size, name='Peri_input')   # (Batch, 64)

    # 2. 提取有效 EEG 电极并降维
    # extract_eeg_channels 返回形状为 (Batch, 32, 8) 的有效特征
    eeg_valid = Lambda(extract_eeg_channels, name='EEG_Extract_Valid')(eeg_input)
    # 展平有效特征: 32 * 8 = 256
    eeg_flat = Reshape((32 * img_size[-1],), name='EEG_Flatten')(eeg_valid) 
    
    # 假设 Peri 输入已经是 (Batch, 64)，为了防止形状异常可加一个 Reshape 或直接使用
    peri_flat = peri_input

    # 3. 数据损坏 (Corruption) 降噪
    eeg_corr = Dropout(dropout_rate, name='EEG_Corruption')(eeg_flat)
    peri_corr = Dropout(dropout_rate, name='Peri_Corruption')(peri_flat)

    # 4. BDDAE 核心 (编码与解码)
    recon_eeg_flat, recon_bio, h_joint = TiedBDDAECore(
        h_eeg_dim=h_eeg_dim, 
        h_bio_dim=h_bio_dim, 
        joint_dim=joint_dim, 
        name='BDDAE_Core'
    )([eeg_corr, peri_corr])

    # 5. 还原 EEG 拓扑结构 (用于完美对齐计算 MSE 损失)
    # 将 (Batch, 256) 还原为 (Batch, 32, 8)
    recon_eeg_tokens = Reshape((32, img_size[-1]), name='EEG_Recon_Tokens')(recon_eeg_flat)
    # 使用你写好的映射函数，将 32 个电极放回 8x9 的网格中，输出 (Batch, 8, 9, 8)
    recon_eeg_grid = Lambda(map_eeg_to_grid, name='recon_eeg')(recon_eeg_tokens)
    
    # 为了命名统一，重定义一下 peri 重构输出的名称
    recon_bio = Activation('linear', name='recon_bio')(recon_bio)

    # 6. 分类器 (情感双分支)
    logits_v = Dense(2, activation=None, name='logits_v')(h_joint)
    logits_a = Dense(2, activation=None, name='logits_a')(h_joint)
    out_v = Activation('softmax', name='out_v')(logits_v)
    out_a = Activation('softmax', name='out_a')(logits_a)

    # 返回的模型包含：两个分类输出，两个重构输出
    return Model(
        inputs=[eeg_input, peri_input], 
        outputs=[out_v, out_a, recon_eeg_grid, recon_bio], 
        name='TF_BDDAE'
    )

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Concatenate, Reshape, Activation

def create_bimodal_lstm(
    img_size=(8, 9, 8), 
    peri_size=(8 * 8,), 
    eeg_hidden_size=64, 
    bio_hidden_size=32, 
    eeg_dropout_rate=0.3, 
    bio_dropout_rate=0.3
):
    """
    严格对齐原版 PyTorch 逻辑的双流 LSTM 基线模型
    """
    # 1. 声明与 MT_CNN 完全一致的 Input
    eeg_input = Input(shape=img_size, name='EEG_input')
    peri_input = Input(shape=peri_size, name='Peri_input')

    # 2. 严格还原原版数据的形变方式
    # 原 PyTorch: eeg.reshape(eeg.shape[0], eeg.shape[1], -1)
    # 这里将 (8, 9, 8) 变为 (8, 72)，把拓扑图的 8 行作为序列步长
    eeg_seq = Reshape((img_size[0], img_size[1] * img_size[2]), name='EEG_Reshape_8_72')(eeg_input)
    
    # 假设外设生理信号也可以分为 8 步，与 EEG 步长一致
    peri_seq = Reshape((8, 8), name='Peri_Reshape_8_8')(peri_input)

    # 3. 双流 LSTM 特征提取
    # return_sequences=False 等效于 PyTorch 的 [:, -1, :]
    eeg_lstm_out = LSTM(eeg_hidden_size, return_sequences=False, name='EEG_LSTM')(eeg_seq)
    bio_lstm_out = LSTM(bio_hidden_size, return_sequences=False, name='Bio_LSTM')(peri_seq)

    # 4. Dropout
    eeg_features = Dropout(eeg_dropout_rate, name='EEG_Dropout')(eeg_lstm_out)
    bio_features = Dropout(bio_dropout_rate, name='Bio_Dropout')(bio_lstm_out)

    # 5. 特征级融合
    fused_features = Concatenate(name='Feature_Fusion')([eeg_features, bio_features])

    # 6. 多任务独立分类头 (兼容你的 task='multi')
    v_x = Dense(32, activation='gelu', name='V_Hidden')(fused_features)
    logits_v = Dense(2, activation=None, name='logits_v')(v_x)
    out_v = Activation('softmax', name='out_v')(logits_v)

    a_x = Dense(32, activation='gelu', name='A_Hidden')(fused_features)
    logits_a = Dense(2, activation=None, name='logits_a')(a_x)
    out_a = Activation('softmax', name='out_a')(logits_a)

    # 7. 组装并返回模型
    model = Model(
        inputs=[eeg_input, peri_input], 
        outputs=[out_v, out_a], 
        name='Bimodal_LSTM_Original_Baseline'
    )
    
    return model

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, ReLU, TimeDistributed,
    Dense, LSTM, Reshape, Concatenate, Flatten, Activation, Lambda
)

# =====================
# 1. 空间掩码函数 (处理空通道)
# =====================
@tf.keras.utils.register_keras_serializable()
def apply_eeg_spatial_mask(inputs):
    """
    强制将 8x9 网格中没有对应电极的位置清零，防止卷积时产生空间噪声。
    """
    ch_map = -np.ones((8, 9), dtype=int)
    ch_map[0] = [-1, -1, 1, 0, -1, 16, 17, -1, -1]
    ch_map[1] = [3, -1, 2, -1, 18, -1, 19, -1, 20]
    ch_map[2] = [-1, 4, -1, 5, -1, 22, -1, 21, -1]
    ch_map[3] = [7, -1, 6, -1, 23, -1, 24, -1, 25]
    ch_map[4] = [-1, 8, -1, 9, -1, 27, -1, 26, -1]
    ch_map[5] = [11, -1, 10, -1, 15, -1, 28, -1, 29]
    ch_map[6] = [-1, -1, -1, 12, -1, 30, -1, -1, -1]
    ch_map[7] = [-1, -1, -1, 13, 14, 31, -1, -1, -1]
    
    # 生成掩码 (8, 9, 1)，合法通道为 1，空通道为 0
    mask = tf.constant((ch_map >= 0).astype(np.float32))
    mask = tf.expand_dims(mask, axis=-1) 
    
    return inputs * mask


# =====================
# 2. 维度转换函数
# =====================
@tf.keras.utils.register_keras_serializable()
def eeg_prepare_for_rnn(x):
    """
    将 (Batch, H=8, W=9, Features=8) 
    转换为 (Batch, Time=8, H=8, W=9, Channels=1) 供 TimeDistributed(Conv2D) 使用
    """
    # 转置为 (Batch, Features/Time, H, W)
    x_transposed = tf.transpose(x, perm=[0, 3, 1, 2])
    # 增加 Channel 维度
    return tf.expand_dims(x_transposed, axis=-1)


# =====================
# 3. CRNN 主网络 (适配 MT_CNN 接口)
# =====================
def create_TF_CRNN(img_size=(8, 9, 8), peri_size=(64,)):
    """
    完全替代 create_MT_CNN 的 CRNN 架构。
    """
    # ---------------- 接口定义 ----------------
    eeg_input = Input(shape=img_size, name='EEG_input')
    peri_input = Input(shape=peri_size, name='Peri_input')

    # ==========================================
    # 分支 1: EEG 处理 (CNN 特征提取 -> 时间均值)
    # ==========================================
    # 1. 强制清零空通道
    x_eeg = Lambda(apply_eeg_spatial_mask, name='EEG_Spatial_Mask')(eeg_input)
    
    # 2. 维度转换处理
    x_eeg = Lambda(eeg_prepare_for_rnn, name='EEG_Reshape_For_CNN')(x_eeg)

    # 3. TimeDistributed CNN 模块 (循环处理 8 个时间步/特征维度)
    # Block 1
    x_eeg = TimeDistributed(Conv2D(64, kernel_size=(3, 3), padding='same'), name='EEG_Conv1')(x_eeg)
    x_eeg = TimeDistributed(BatchNormalization(), name='EEG_BN1')(x_eeg)
    x_eeg = TimeDistributed(ReLU(), name='EEG_ReLU1')(x_eeg)

    # Block 2
    x_eeg = TimeDistributed(Conv2D(128, kernel_size=(3, 3), padding='same'), name='EEG_Conv2')(x_eeg)
    x_eeg = TimeDistributed(BatchNormalization(), name='EEG_BN2')(x_eeg)
    x_eeg = TimeDistributed(ReLU(), name='EEG_ReLU2')(x_eeg)

    # Block 3
    x_eeg = TimeDistributed(Conv2D(256, kernel_size=(3, 3), padding='same'), name='EEG_Conv3')(x_eeg)
    x_eeg = TimeDistributed(BatchNormalization(), name='EEG_BN3')(x_eeg)
    x_eeg = TimeDistributed(ReLU(), name='EEG_ReLU3')(x_eeg)

    # Final Conv (降维)
    x_eeg = TimeDistributed(Conv2D(15, kernel_size=(1, 1)), name='EEG_Conv_Final')(x_eeg)

    # 展开空间维度：(Batch, 8, 8(H)*9(W)*15(C)) -> (Batch, 8, 1080)
    x_eeg = TimeDistributed(Flatten(), name='EEG_Spatial_Flatten')(x_eeg)

    # 时间维度求均值 -> (Batch, 1080) 对应 PyTorch 的 torch.mean(x, dim=1)
    eeg_features = Lambda(lambda val: tf.reduce_mean(val, axis=1), name='EEG_Features')(x_eeg)


    # ==========================================
    # 分支 2: PERI 处理 (LSTM 时序建模)
    # ==========================================
    # 重塑为 (Seq_len=8, Bio_channels=8)
    x_peri = Reshape((8, 8), name='Peri_Reshape')(peri_input)
    
    # Keras 中的 Dense 默认应用在最后一个维度，等同于对每个时间步单独映射
    x_peri = Dense(64, activation=None, name='Peri_FC')(x_peri)
    
    # 双层 LSTM
    x_peri = LSTM(128, return_sequences=True, name='Peri_LSTM1')(x_peri)
    # 最后一层取最后一个时间步的状态 (return_sequences=False) -> (Batch, 128)
    peri_features = LSTM(128, return_sequences=False, name='Peri_LSTM2')(x_peri)


    # ==========================================
    # 分支 3: 融合与双轨分类器 (适配 MT_CNN 输出)
    # ==========================================
    combined = Concatenate(name='Feature_Fusion')([eeg_features, peri_features])

    # Valence 分支
    logits_v = Dense(2, activation=None, name='logits_v')(combined)
    out_v = Activation('softmax', name='out_v')(logits_v)

    # Arousal 分支
    logits_a = Dense(2, activation=None, name='logits_a')(combined)
    out_a = Activation('softmax', name='out_a')(logits_a)

    return Model(inputs=[eeg_input, peri_input], outputs=[out_v, out_a], name='TF_CRNN')




# =====================
# 2. 原生 TensorFlow CCA Loss 层
# =====================
@tf.keras.utils.register_keras_serializable()
class DCCALossLayer(Layer):
    """
    自计算 DCCA Loss 的层。将其接在两路 MLP 之后，它会负责计算典型相关系数，
    并将负相关系数作为额外 Loss 注册到模型计算图中。
    """
    def __init__(self, r1=1e-3, r2=1e-3, **kwargs):
        super().__init__(**kwargs)
        self.r1 = r1
        self.r2 = r2

    def call(self, H1, H2):
        # 将 (batch, dim) 转置为 (dim, batch) 以对齐经典公式推导
        H1_t = tf.transpose(H1)
        H2_t = tf.transpose(H2)

        m = tf.cast(tf.shape(H1_t)[1], tf.float32)

        # 均值居中
        H1bar = H1_t - tf.reduce_mean(H1_t, axis=1, keepdims=True)
        H2bar = H2_t - tf.reduce_mean(H2_t, axis=1, keepdims=True)

        # 计算自协方差和互协方差矩阵，添加正则项以保证正定性
        SigmaHat12 = (1.0 / (m - 1.0)) * tf.matmul(H1bar, H2bar, transpose_b=True)
        SigmaHat11 = (1.0 / (m - 1.0)) * tf.matmul(H1bar, H1bar, transpose_b=True) + self.r1 * tf.eye(tf.shape(H1_t)[0])
        SigmaHat22 = (1.0 / (m - 1.0)) * tf.matmul(H2bar, H2bar, transpose_b=True) + self.r2 * tf.eye(tf.shape(H2_t)[0])

        # 特征值分解
        D1, V1 = tf.linalg.eigh(SigmaHat11)
        D2, V2 = tf.linalg.eigh(SigmaHat22)

        # 过滤极小的特征值防止 D ** -0.5 出现 NaN
        D1 = tf.maximum(D1, 1e-12)
        D2 = tf.maximum(D2, 1e-12)

        # 计算逆平方根矩阵: V * D^(-1/2) * V^T
        SigmaHat11RootInv = tf.matmul(V1, tf.matmul(tf.linalg.diag(D1 ** -0.5), V1, transpose_b=True))
        SigmaHat22RootInv = tf.matmul(V2, tf.matmul(tf.linalg.diag(D2 ** -0.5), V2, transpose_b=True))

        # T = Sigma11^(-1/2) * Sigma12 * Sigma22^(-1/2)
        Tval = tf.matmul(SigmaHat11RootInv, tf.matmul(SigmaHat12, SigmaHat22RootInv))

        # 相关系数 = sqrt(Trace(T^T * T))
        tmp = tf.matmul(Tval, Tval, transpose_a=True)
        corr = tf.sqrt(tf.linalg.trace(tmp) + 1e-12) 

        # 最大化相关性等于最小化其负值
        cca_loss = -corr
        self.add_loss(cca_loss)

        return cca_loss

    def get_config(self):
        config = super().get_config()
        config.update({"r1": self.r1, "r2": self.r2})
        return config


# =====================
# 3. 构造对接 MTCNN 的 DCCA 模型
# =====================
def create_DCCA_model(eeg_input_shape=(8, 9, 8), peri_input_shape=(64,),
                      layer_sizes1=[128, 64], layer_sizes2=[128, 64],
                      outdim_size=32, r1=1e-3, r2=1e-3):
    """
    创建全适配的 DCCA 模型，输入输出接口严格对齐原 MT_CNN。
    """
    eeg_input = Input(shape=eeg_input_shape, name='EEG_input')
    peri_input = Input(shape=peri_input_shape, name='Peri_input')

    # -----------------------
    # 特征整流区
    # -----------------------
    # 过滤掉 (-1) 的填充通道，获取干净的 32 个通道数据
    eeg_valid = Lambda(extract_eeg_channels, name='EEG_Extract')(eeg_input)  # (batch, 32, 8)
    # 将有效通道展平为 1D 向量: 32 * 8 = 256维
    x1 = Flatten(name='EEG_Flatten')(eeg_valid) 
    
    # 外围生理信号直接作为 64维 输入
    x2 = peri_input 

    # -----------------------
    # 投影映射区 (Transform Layers)
    # -----------------------
    # EEG 分支 MLP
    for i, units in enumerate(layer_sizes1):
        x1 = Dense(units, name=f'EEG_Dense_{i}')(x1)
        x1 = BatchNormalization(name=f'EEG_BN_{i}')(x1)
        x1 = ReLU(name=f'EEG_ReLU_{i}')(x1)
    output1 = Dense(outdim_size, name='EEG_OutDim')(x1)

    # 外围生理分支 MLP
    for i, units in enumerate(layer_sizes2):
        x2 = Dense(units, name=f'Peri_Dense_{i}')(x2)
        x2 = BatchNormalization(name=f'Peri_BN_{i}')(x2)
        x2 = ReLU(name=f'Peri_ReLU_{i}')(x2)
    output2 = Dense(outdim_size, name='Peri_OutDim')(x2)

    # -----------------------
    # 典型相关分析 (DCCA) 损失
    # -----------------------
    DCCALossLayer(r1=r1, r2=r2, name='DCCA_Loss_Calculation')(output1, output2)

    # -----------------------
    # 融合与双头分类区
    # -----------------------
    # 等权重融合 (对应原 PyTorch 模型中的 0.5 * H1 + 0.5 * H2)
    fused = Lambda(lambda x: 0.5 * x[0] + 0.5 * x[1], name='Fusion_Layer')([output1, output2])

    # 适配 MTCNN 的 Valence/Arousal 双任务分类头
    v_x = Dense(16, activation='gelu', name='v_x_dense')(fused)
    a_x = Dense(16, activation='gelu', name='a_x_dense')(fused)

    logits_v = Dense(2, activation=None, name='logits_v')(v_x)
    logits_a = Dense(2, activation=None, name='logits_a')(a_x)

    out_v = Activation('softmax', name='out_v')(logits_v)
    out_a = Activation('softmax', name='out_a')(logits_a)

    return Model(inputs=[eeg_input, peri_input], outputs=[out_v, out_a], name='TF_DCCA')







@tf.keras.utils.register_keras_serializable()
class ExtractValidEEGLayer(Layer):
    """过滤 8x9 矩阵中的 -1 填充，仅提取 32 个有效通道"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        eeg_map = build_eeg_mask_map()
        ch_indices = np.unique(eeg_map[eeg_map >= 0])
        self.coords = []
        for ch in ch_indices:
            pos = np.argwhere(eeg_map == ch)[0]
            self.coords.append((pos[0], pos[1]))

    def call(self, eeg_input):
        channels = []
        for (y, x) in self.coords:
            # 提取每个有效通道的特征
            channels.append(eeg_input[:, y, x, :])
        # 堆叠后形状: (Batch, 32, Features)
        return tf.stack(channels, axis=1)

    # === 新增以下部分 ===
    def get_config(self):
        config = super().get_config()
        return config



    

# =====================
# 2. 注意力融合层
# =====================
@tf.keras.utils.register_keras_serializable()
class AttentionFusion(Layer):
    def __init__(self, output_dim, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim

    def build(self, input_shape):
        self.attention_weights = self.add_weight(
            name="attention_weights",
            shape=(self.output_dim,),
            initializer=tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.1),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        x1, x2 = inputs
        
        # 计算每个样本的点积 (Batch, 1)
        tmp1 = tf.reduce_sum(x1 * self.attention_weights, axis=1, keepdims=True)
        tmp2 = tf.reduce_sum(x2 * self.attention_weights, axis=1, keepdims=True)

        # 稳定的 Softmax 计算
        max_val = tf.maximum(tmp1, tmp2)
        numerator = tf.exp(tmp1 - max_val)
        denominator = numerator + tf.exp(tmp2 - max_val)

        alpha_1 = numerator / denominator
        alpha_1 = tf.clip_by_value(alpha_1, clip_value_min=0.0, clip_value_max=1.0)
        alpha_2 = 1.0 - alpha_1

        # 特征融合
        fused_tensor = alpha_1 * x1 + alpha_2 * x2
        return fused_tensor

    def get_config(self):
        config = super().get_config()
        config.update({"output_dim": self.output_dim})
        return config
import numpy as np
import tensorflow as tf

from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Layer, Dense, Flatten, Activation, BatchNormalization
)

# -------------------------------------------------
# 1) CCA Loss: 手动梯度版
# -------------------------------------------------
@tf.custom_gradient
def cca_loss_with_manual_grad(H1, H2, r1, r2):
    """
    H1: [B, D1]
    H2: [B, D2]
    返回标量 loss = -sum(singular_values)
    """

    H1 = tf.cast(H1, tf.float32)
    H2 = tf.cast(H2, tf.float32)
    r1 = tf.cast(r1, tf.float32)
    r2 = tf.cast(r2, tf.float32)

    def forward_numpy(h1, h2, r1_np, r2_np):
        h1 = h1.astype(np.float32)
        h2 = h2.astype(np.float32)
        r1_np = np.float32(r1_np)
        r2_np = np.float32(r2_np)

        m = h1.shape[0]
        o1 = h1.shape[1]
        o2 = h2.shape[1]

        if m < 2:
            raise ValueError(f"CCA requires batch_size >= 2, got {m}")

        h1_bar = h1 - np.mean(h1, axis=0, keepdims=True)
        h2_bar = h2 - np.mean(h2, axis=0, keepdims=True)

        s11 = (h1_bar.T @ h1_bar) / (m - 1) + r1_np * np.eye(o1, dtype=np.float32)
        s22 = (h2_bar.T @ h2_bar) / (m - 1) + r2_np * np.eye(o2, dtype=np.float32)
        s12 = (h1_bar.T @ h2_bar) / (m - 1)

        d1, v1 = np.linalg.eigh(s11)
        d2, v2 = np.linalg.eigh(s22)

        d1 = np.maximum(d1, 1e-12)
        d2 = np.maximum(d2, 1e-12)

        s11_root_inv = v1 @ np.diag(d1 ** -0.5) @ v1.T
        s22_root_inv = v2 @ np.diag(d2 ** -0.5) @ v2.T

        t_val = s11_root_inv @ s12 @ s22_root_inv

        # full_matrices=False 更合理
        u_t, d_t, vh_t = np.linalg.svd(t_val, full_matrices=False)

        loss_val = np.float32(-np.sum(d_t))

        return (
            loss_val,
            h1_bar.astype(np.float32),
            h2_bar.astype(np.float32),
            s11_root_inv.astype(np.float32),
            s22_root_inv.astype(np.float32),
            u_t.astype(np.float32),
            d_t.astype(np.float32),
            vh_t.astype(np.float32),
            np.float32(m),
        )

    loss, h1_bar, h2_bar, s11_root_inv, s22_root_inv, u_t, d_t, vh_t, m = tf.numpy_function(
        forward_numpy,
        [H1, H2, r1, r2],
        [tf.float32] * 9
    )

    # 关键：补 shape
    loss = tf.ensure_shape(loss, [])

    h1_bar = tf.ensure_shape(h1_bar, H1.shape)
    h2_bar = tf.ensure_shape(h2_bar, H2.shape)

    s11_root_inv = tf.ensure_shape(s11_root_inv, [H1.shape[-1], H1.shape[-1]])
    s22_root_inv = tf.ensure_shape(s22_root_inv, [H2.shape[-1], H2.shape[-1]])

    # SVD 的中间 shape 允许保留部分动态维
    u_t = tf.ensure_shape(u_t, [H1.shape[-1], None])
    d_t = tf.ensure_shape(d_t, [None])
    vh_t = tf.ensure_shape(vh_t, [None, H2.shape[-1]])
    m = tf.ensure_shape(m, [])

    def grad(dy):
        def grad_numpy(dy_val, h1_bar_np, h2_bar_np, s11_inv_np, s22_inv_np, u_np, d_np, vh_np, m_np):
            dy_val = np.float32(dy_val)
            m_np = float(m_np)

            delta12 = s11_inv_np @ u_np @ vh_np @ s22_inv_np
            delta11 = -0.5 * (s11_inv_np @ u_np @ np.diag(d_np) @ u_np.T @ s11_inv_np)
            delta22 = -0.5 * (s22_inv_np @ vh_np.T @ np.diag(d_np) @ vh_np @ s22_inv_np)

            grad_h1 = (2.0 * h1_bar_np @ delta11 + h2_bar_np @ delta12.T) / (m_np - 1.0)
            grad_h2 = (2.0 * h2_bar_np @ delta22 + h1_bar_np @ delta12) / (m_np - 1.0)

            return (
                (grad_h1.astype(np.float32) * dy_val),
                (grad_h2.astype(np.float32) * dy_val),
            )

        g1, g2 = tf.numpy_function(
            grad_numpy,
            [dy, h1_bar, h2_bar, s11_root_inv, s22_root_inv, u_t, d_t, vh_t, m],
            [tf.float32, tf.float32]
        )

        g1 = tf.ensure_shape(g1, H1.shape)
        g2 = tf.ensure_shape(g2, H2.shape)

        # r1 / r2 不求梯度
        return g1, g2, None, None

    return loss, grad


def compute_cca_loss(H1, H2, r1=1e-3, r2=1e-3):
    return cca_loss_with_manual_grad(
        H1, H2,
        tf.constant(r1, dtype=tf.float32),
        tf.constant(r2, dtype=tf.float32)
    )


# -------------------------------------------------
# 2) 把 CCA loss 包成 Layer，而不是直接 model.add_loss
# -------------------------------------------------
class CCALossLayer(Layer):
    def __init__(self, r1=1e-3, r2=1e-3, weight=1.0, **kwargs):
        super().__init__(**kwargs)
        self.r1 = float(r1)
        self.r2 = float(r2)
        self.weight = float(weight)

    def call(self, inputs):
        h1, h2 = inputs
        cca = compute_cca_loss(h1, h2, self.r1, self.r2)
        self.add_loss(self.weight * cca)

        # 这一行在大多数 tf.keras 版本可用；
        # 如果你当前环境报 add_metric 相关错误，先删掉它即可。
        self.add_metric(cca, name="cca_loss")

        return inputs

    def get_config(self):
        config = super().get_config()
        config.update({
            "r1": self.r1,
            "r2": self.r2,
            "weight": self.weight,
        })
        return config


# -------------------------------------------------
# 3) 主模型
# -------------------------------------------------
def create_DCCA_AM_adapted(
    img_size=(8, 9, 8),
    peri_size=(64,),
    layer_sizes1=(128, 64),
    layer_sizes2=(128, 64),
    outdim_size=32,
    r1=1e-3,
    r2=1e-3,
    cca_weight=1.0,
):
    eeg_input = Input(shape=img_size, name='EEG_input')
    peri_input = Input(shape=peri_size, name='Peri_input')

    # 假设这两个层你已经自己定义好了
    valid_eeg = ExtractValidEEGLayer(name='EEG_Valid_Extraction')(eeg_input)
    x1 = Flatten(name='EEG_Flatten')(valid_eeg)
    x2 = Flatten(name='Peri_Flatten')(peri_input)

    def build_mlp(x, layer_sizes, prefix):
        for i, size in enumerate(layer_sizes):
            x = Dense(size, name=f'{prefix}_Dense_{i}')(x)
            if i < len(layer_sizes) - 1:
                x = Activation('sigmoid', name=f'{prefix}_Sigmoid_{i}')(x)
                x = BatchNormalization(
                    scale=False,
                    center=False,
                    name=f'{prefix}_BN_{i}'
                )(x)
        return x

    output1 = build_mlp(x1, list(layer_sizes1) + [outdim_size], 'EEG_MLP')
    output2 = build_mlp(x2, list(layer_sizes2) + [outdim_size], 'Peri_MLP')

    # 用一个 Layer 把 CCA loss 挂进图里
    output1, output2 = CCALossLayer(
        r1=r1, r2=r2, weight=cca_weight, name="cca_regularizer"
    )([output1, output2])

    # 假设这个层你已经自己定义好了
    fused_tensor = AttentionFusion(
        output_dim=outdim_size,
        name='Modality_Attention_Fusion'
    )([output1, output2])

    logits_v = Dense(2, activation=None, name='logits_v')(fused_tensor)
    logits_a = Dense(2, activation=None, name='logits_a')(fused_tensor)

    out_v = Activation('softmax', name='out_v')(logits_v)
    out_a = Activation('softmax', name='out_a')(logits_a)

    model = Model(
        inputs=[eeg_input, peri_input],
        outputs=[out_v, out_a],
        name='DCCA_AM_Adapted'
    )

    return model