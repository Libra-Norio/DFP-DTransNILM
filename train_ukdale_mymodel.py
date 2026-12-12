import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import f1_score
import random

os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

SEED = 2024
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

from UKDALE_Parser import UK_Dale_Parser
from config import get_args, update_preprocessing_parameters
from tensorflow.keras import layers, Model

# ==============================================================================
# 1. 配置参数 (原样锁定)
# ==============================================================================
UKDALE_DATA_ROOT = "./data/UK_DALE"
OUTPUT_BASE = "./ukdale_transdisnilm2"
WINDOW_SIZE = 480
STEP = 240
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

APPLIANCES = ['washing_machine', 'microwave', 'dishwasher', 'kettle', 'fridge']
TRAIN_HOUSES = [1, 3, 4, 5]
TEST_HOUSES = [2]

APPLIANCE_PARAMS = {
    'fridge':           {'pos_ratio': 0.5, 'weight_power': 1.5, 'status_weight': 1.0},
    'kettle':           {'pos_ratio': 0.5, 'weight_power': 1.0, 'status_weight': 1.0},
    'washing_machine':  {'pos_ratio': 0.55, 'weight_power': 2.0, 'status_weight': 2.0},
    'microwave':        {'pos_ratio': 0.65, 'weight_power': 2.5, 'status_weight': 3.0},
    'dishwasher':       {'pos_ratio': 0.5, 'weight_power': 1.5, 'status_weight': 2.0},
}

def compute_metrics(y_true, y_pred, threshold):
    mae = np.mean(np.abs(y_true - y_pred))
    sum_true = np.sum(y_true) + 1e-8
    nep = np.sum(np.abs(y_true - y_pred)) / sum_true
    bin_true = (y_true > threshold).astype(int)
    bin_pred = (y_pred > threshold).astype(int)
    f1 = f1_score(bin_true, bin_pred, zero_division=0)
    return {'f1': float(f1), 'mae': float(mae), 'nep': float(nep)}

def get_appliance_params(appliance):
    args = get_args()
    args.dataset_code = 'uk_dale'
    args = update_preprocessing_parameters(args)
    return args.cutoff[appliance], args.threshold[appliance]

def generate_windows(mains, target, status, window_size, step):
    mains = mains.flatten()
    target = target.flatten()
    status = status.flatten()
    half = window_size // 2
    X, y, s = [], [], []
    for start in range(0, len(mains) - window_size + 1, step):
        X.append(mains[start:start+window_size])
        y.append(target[start+half])
        s.append(status[start+half])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(s, dtype=np.float32)

def oversample_windows(X, y, status, target_ratio, threshold):
    np.random.seed(SEED)
    if target_ratio <= 0 or len(X) == 0: return X, y, status
    pos_idx = np.where(status == 1)[0]
    neg_idx = np.where(status == 0)[0]
    if len(pos_idx) == 0: return X, y, status
    total_neg = len(neg_idx)
    desired_pos = int(total_neg * target_ratio / (1 - target_ratio))
    if desired_pos <= len(pos_idx): return X, y, status
    dup_count = desired_pos - len(pos_idx)
    dup_idx = np.random.choice(pos_idx, size=dup_count, replace=True)
    X_rs = np.vstack([X, X[dup_idx]])
    y_rs = np.concatenate([y, y[dup_idx]])
    s_rs = np.concatenate([status, status[dup_idx]])
    shuffle = np.random.permutation(len(X_rs))
    return X_rs[shuffle], y_rs[shuffle], s_rs[shuffle]

# ==============================================================================
# 2. 核心模型代码 (MSC-DTrans)
# ==============================================================================
@tf.keras.utils.register_keras_serializable()
class PositionalEncoding(layers.Layer):
    def __init__(self, d_model=64, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
    def call(self, x):
        seq_len = tf.shape(x)[1]
        position = tf.range(seq_len, dtype=tf.float32)[:, tf.newaxis]
        div_term = tf.exp(tf.range(0, self.d_model, 2, dtype=tf.float32) *
                          -(tf.math.log(10000.0) / tf.cast(self.d_model, tf.float32)))
        pos = position * div_term
        pe = tf.stack([tf.sin(pos), tf.cos(pos)], axis=-1)
        pe = tf.reshape(pe, [seq_len, self.d_model])
        return x + pe[tf.newaxis, :, :]
    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model})
        return config

@tf.keras.utils.register_keras_serializable()
class TransEncoder(layers.Layer):
    def __init__(self, d_model, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ffn = tf.keras.Sequential([
            layers.Dense(d_model*2, activation='relu'),
            layers.Dense(d_model)
        ])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout = layers.Dropout(0.1)
    def call(self, x, training=False):
        attn_output = self.att(x, x, training=training)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        return self.norm2(x + self.dropout(ffn_output))
    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model, "num_heads": self.num_heads})
        return config

def attention_pooling(x):
    score = layers.Dense(1, activation='tanh')(x)       
    weights = layers.Softmax(axis=1)(score)
    weighted_x = layers.Multiply()([x, weights])
    return layers.Lambda(lambda t: tf.reduce_sum(t, axis=1))(weighted_x)

def create_msc_dtrans(window_size, embed_dim=64):
    inputs = layers.Input(shape=(window_size, 1))
    
    # 1. 双频物理先验
    diff_x = layers.Lambda(lambda x: tf.concat([x[:, :1, :], x[:, 1:, :] - x[:, :-1, :]], axis=1))(inputs)
    smooth_x = layers.AveragePooling1D(pool_size=5, strides=1, padding='same')(inputs)
    
    x_phys = layers.Concatenate()([inputs, diff_x, smooth_x])
    x_conv = layers.Conv1D(embed_dim, kernel_size=3, strides=2, padding='same', activation='relu')(x_phys)
    
    x_trans = PositionalEncoding(d_model=embed_dim)(x_conv)
    for _ in range(2): 
        x_trans = TransEncoder(d_model=embed_dim, num_heads=4)(x_trans)
    
    mid_idx = (window_size // 2) // 2 
    
    # 2. 特征提取 (融合了基线的长处)
    diff_max = layers.GlobalMaxPooling1D()(diff_x)  # 微波炉/水壶
    global_max = layers.GlobalMaxPooling1D()(x_trans) # 洗衣机/极值
    
    # ★ 中心切片平均：解决 Fridge 边缘抖动
    center_slice = layers.Lambda(lambda t: t[:, mid_idx-2:mid_idx+3, :])(x_trans)
    center_avg = layers.GlobalAveragePooling1D()(center_slice)
    
    # ★ 注意力池化：解决 Dishwasher 长周期平稳 MAE 和 F1
    att_feat = attention_pooling(x_trans)
    
    # =========================================================================
    # 3. 物理特征解耦多任务
    # =========================================================================
    # 分类头：吃所有特征，稳定边界判定
    merged_cls = layers.Concatenate()([center_avg, global_max, att_feat, diff_max])
    norm_cls = layers.LayerNormalization()(merged_cls)
    cls = layers.Dense(128, activation='relu')(norm_cls)
    cls = layers.Dropout(0.2)(cls)
    status_out = layers.Dense(1, activation='sigmoid', name='status_output')(cls)
    
    # 回归头：去除全局均值的干扰，保留中心切片和注意力特征
    merged_reg = layers.Concatenate()([center_avg, global_max, att_feat])
    norm_reg = layers.LayerNormalization()(merged_reg)
    reg = layers.Dense(512, activation='relu')(norm_reg)
    
    # SGN 门控
    gate = layers.Dense(512, activation='sigmoid')(cls)
    reg_gated = layers.Multiply()([reg, gate])
    
    d = layers.Dense(512, activation='gelu')(reg_gated)
    d = layers.Dense(256, activation='gelu')(d)
    power_raw = layers.Dense(1, activation='linear')(d)
    
    # 纯数据驱动残差
    gate_features = layers.Concatenate()([status_out, power_raw, cls])
    amplifier = layers.Dense(64, activation='relu')(gate_features)
    residual = layers.Dense(1, activation='softplus', kernel_initializer='zeros')(amplifier)
    
    raw_plus_res = layers.Add()([power_raw, residual])
    power_out = layers.Multiply(name='power_output')([raw_plus_res, status_out])
    
    return Model(inputs=inputs, outputs=[power_out, status_out], name="MSC_DTrans")

# ==============================================================================
# 3. 训练主循环 (严格固定阈值)
# ==============================================================================
def main():
    output_root = Path(OUTPUT_BASE)
    output_root.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for appliance in APPLIANCES:
        print(f"\n>>>> 处理电器: {appliance} <<<<")
        max_power, on_threshold = get_appliance_params(appliance)
        conf = APPLIANCE_PARAMS[appliance]
        args = get_args()
        args.dataset_code = 'uk_dale'
        args = update_preprocessing_parameters(args)
        args.ukdale_location = UKDALE_DATA_ROOT
        args.appliance_names = [appliance]
        args.house_indicies = TRAIN_HOUSES
        parser_train = UK_Dale_Parser(args)
        X_train_raw, y_train_raw, s_train_raw = generate_windows(
            parser_train.x, parser_train.y, parser_train.status, WINDOW_SIZE, STEP
        )
        split = int(0.85 * len(X_train_raw))
        X_train, X_val = X_train_raw[:split], X_train_raw[split:]
        y_train, y_val = y_train_raw[:split], y_train_raw[split:]
        s_train, s_val = s_train_raw[:split], s_train_raw[split:]

        args.house_indicies = TEST_HOUSES
        parser_test = UK_Dale_Parser(args, stats=(parser_train.x_mean, parser_train.x_std))
        X_test, y_test_true, s_test = generate_windows(
            parser_test.x, parser_test.y, parser_test.status, WINDOW_SIZE, STEP
        )

        y_train_p = y_train / max_power
        y_val_p = y_val / max_power
        y_train_s = s_train.astype(np.float32)
        y_val_s = s_val.astype(np.float32)

        X_train_bal, y_train_p, y_train_s = oversample_windows(
            X_train, y_train_p, y_train_s, conf['pos_ratio'], 0.5
        )
        pos_count = np.sum(y_train_s == 1)
        neg_count = np.sum(y_train_s == 0)
        pos_weight = (neg_count / pos_count) ** conf['weight_power'] if pos_count > 0 else 1.0
        sample_weight = np.where(y_train_s == 1, pos_weight, 1.0).astype(np.float32)

        X_train_bal = np.expand_dims(X_train_bal, axis=-1)
        X_val = np.expand_dims(X_val, axis=-1)
        X_test = np.expand_dims(X_test, axis=-1)

        model = create_msc_dtrans(window_size=WINDOW_SIZE, embed_dim=64)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss={'power_output': 'mse', 'status_output': 'binary_crossentropy'},
            loss_weights={'power_output': 1.0, 'status_output': conf['status_weight']},
            metrics={'power_output': 'mae'}
        )

        model_dir = output_root / appliance
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "best_model.keras"
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(str(model_path), save_best_only=True,
                                               monitor='val_power_output_mae', mode='min')
        ]
        print("  开始训练...")
        history = model.fit(
            X_train_bal,
            {'power_output': y_train_p, 'status_output': y_train_s},
            validation_data=(X_val, {'power_output': y_val_p, 'status_output': y_val_s}),
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            verbose=0,
            sample_weight={'power_output': sample_weight},
            callbacks=callbacks
        )
        
        if model_path.exists():
            model = tf.keras.models.load_model(str(model_path))
            
        preds = model.predict(X_test, verbose=0)
        y_pred_power = preds[0].flatten() * max_power
        
        best_t = on_threshold
        
        metrics = compute_metrics(y_test_true, y_pred_power, best_t)
        metrics['best_threshold'] = float(best_t)
        all_results[appliance] = metrics
        
        with open(model_dir / "metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)
        pd.DataFrame(history.history).to_csv(model_dir / "history.csv")
        print(f"  {appliance}: F1={metrics['f1']:.4f}, MAE={metrics['mae']:.2f}W, NEP={metrics['nep']:.4f}")
        
    with open(output_root / "summary.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    print("\n全部完成！结果保存在:", OUTPUT_BASE)
    for app, met in all_results.items():
        print(f"{app}: F1={met['f1']:.4f}, MAE={met['mae']:.2f}W, NEP={met['nep']:.4f}")

if __name__ == "__main__":
    main()