import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
import gc
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import f1_score
import random
from tensorflow.keras import layers, Model

SEED = 2024
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

REDD_ROOT = "./data/REDD"
OUTPUT_BASE = "./redd_dual_stream_results"

def load_redd_data(house_ids, appliance, sampling='6s'):
    x_all, y_all = [], []
    aliases = {'microwave': ['microwave'], 'dishwasher': ['dishwasher', 'dishwaser'], 'refrigerator': ['refrigerator', 'fridge']}
    for h in house_ids:
        folder = Path(REDD_ROOT) / f"house_{h}"
        if not folder.exists(): continue
        labels = folder / 'labels.dat'
        if not labels.exists(): continue
        target_ch = None
        with open(labels, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1].lower() in aliases.get(appliance, [appliance]):
                    target_ch = parts[0]; break
        if not target_ch: continue
        try:
            ch1 = pd.read_csv(folder / 'channel_1.dat', sep=' ', header=None, usecols=[0,1], names=['time', 'p1'], dtype={0: np.int32, 1: np.float32})
            ch2 = pd.read_csv(folder / 'channel_2.dat', sep=' ', header=None, usecols=[0,1], names=['time', 'p2'], dtype={0: np.int32, 1: np.float32})
            app_data = pd.read_csv(folder / f'channel_{target_ch}.dat', sep=' ', header=None, usecols=[0,1], names=['time', 'app'], dtype={0: np.int32, 1: np.float32})
            mains = pd.merge(ch1, ch2, on='time', how='outer').fillna(0)
            mains['aggregate'] = mains['p1'] + mains['p2']
            df = pd.merge(mains[['time', 'aggregate']], app_data, on='time', how='inner')
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df = df.set_index('time').resample(sampling).max().fillna(method='ffill', limit=30).dropna()
            df = df[df['aggregate'] > 0]
            df[df < 5] = 0
            x_all.extend(df['aggregate'].values.astype(np.float32))
            y_all.extend(df['app'].values.astype(np.float32))
            del ch1, ch2, app_data, mains, df
            gc.collect()
        except Exception: pass
    return np.array(x_all, dtype=np.float32), np.array(y_all, dtype=np.float32)

def generate_windows(mains, target, window_size, step, threshold):
    half = window_size // 2
    X, y, s = [], [], []
    for start in range(0, len(mains) - window_size + 1, step):
        center_idx = start + half
        if center_idx >= len(target): break
        X.append(mains[start : start+window_size])
        y.append(target[center_idx])
        s.append(1 if target[center_idx] > threshold else 0)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(s, dtype=np.float32)

# ==============================================================================
# 终极融合网络：双流并联架构 (Dual-Stream)
# ==============================================================================
@tf.keras.utils.register_keras_serializable()
class PositionalEncoding(layers.Layer):
    def __init__(self, d_model=64, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
    def call(self, x):
        seq_len = tf.shape(x)[1]
        position = tf.range(seq_len, dtype=tf.float32)[:, tf.newaxis]
        div_term = tf.exp(tf.range(0, self.d_model, 2, dtype=tf.float32) * -(tf.math.log(10000.0) / tf.cast(self.d_model, tf.float32)))
        pos = position * div_term
        pe = tf.stack([tf.sin(pos), tf.cos(pos)], axis=-1)
        pe = tf.reshape(pe, [seq_len, self.d_model])
        return x + pe[tf.newaxis, :, :]
    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model})
        return config

@tf.keras.utils.register_keras_serializable()
class TransformerEncoderLayer(layers.Layer):
    def __init__(self, d_model, num_heads, d_ff, **kwargs):
        super().__init__(**kwargs)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ffn = tf.keras.Sequential([layers.Dense(d_ff, activation='relu'), layers.Dense(d_model)])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
    def call(self, x, training=False):
        attn_output = self.att(x, x, training=training)
        x = self.norm1(x + attn_output)
        ffn_output = self.ffn(x)
        return self.norm2(x + ffn_output)
    def get_config(self):
        return super().get_config()

@tf.keras.utils.register_keras_serializable()
class StepAwareDualAttention(layers.Layer):
    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.channel_mlp = layers.Conv1D(channels, 1, padding='same', activation='sigmoid')
        self.temporal_conv = layers.Conv1D(1, 7, padding='same', activation='sigmoid')
    def call(self, x, raw_input):
        diff = tf.abs(raw_input[:, 1:, :] - raw_input[:, :-1, :])
        diff = tf.pad(diff, [[0,0], [0,1], [0,0]], mode='CONSTANT')
        c_weight = self.channel_mlp(diff) 
        x_c = x * (1.0 + c_weight) 
        t_weight = self.temporal_conv(x_c)
        return x_c * (1.0 + t_weight)
    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels})
        return config

@tf.keras.utils.register_keras_serializable()
class PhysicsEventCausalModeling(layers.Layer):
    def __init__(self, d_model, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.conv_causal = layers.Conv1D(d_model, kernel_size=7, padding='causal', activation='gelu')
        self.norm = layers.LayerNormalization(epsilon=1e-4)
        self.proj = layers.Dense(d_model)
    def call(self, x, raw_input):
        diff = tf.abs(raw_input[:, 1:, :] - raw_input[:, :-1, :])
        diff = tf.pad(diff, [[0,0], [0,1], [0,0]], mode='CONSTANT')
        conv_out = self.conv_causal(x)
        modulated_out = conv_out * (1.0 + tf.nn.tanh(diff))
        out = self.proj(modulated_out)
        return self.norm(x + out)
    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model})
        return config

def create_dual_stream_model(window_size, hidden=64, embed_dim=64):
    inputs = layers.Input(shape=(window_size, 1))
    
    # ================= 右支路：物理因果提取 (Ours) =================
    diff = tf.abs(inputs[:, 1:, :] - inputs[:, :-1, :])
    diff = tf.pad(diff, [[0,0], [0,1], [0,0]], mode='CONSTANT')
    x_in = layers.Concatenate()([inputs, diff])
    
    x_phys = layers.Conv1D(30, 10, padding="same", activation="relu")(x_in)
    x_phys = layers.Conv1D(30, 8, padding="same", activation="relu")(x_phys)
    x_phys = layers.Conv1D(40, 6, padding="same", activation="relu")(x_phys)
    x_phys = layers.Conv1D(50, 5, padding="same", activation="relu")(x_phys)
    x_phys = layers.Conv1D(hidden, 5, padding="same", activation="relu")(x_phys)
    
    local_out = StepAwareDualAttention(channels=hidden)(x_phys, raw_input=inputs)
    global_out = PhysicsEventCausalModeling(d_model=hidden)(local_out, raw_input=inputs)
    
    # ================= 左支路：原版 TransDisNILM 提取 =================
    x_trans = layers.Conv1D(64, kernel_size=3, strides=1, padding='same', activation='linear')(inputs)
    x_trans = layers.MaxPooling1D(pool_size=2, strides=2)(x_trans)
    x_trans = layers.Conv1D(128, kernel_size=3, strides=2, padding='same', activation='relu')(x_trans)
    x_trans = layers.MaxPooling1D(pool_size=2, strides=2)(x_trans)
    x_trans = layers.Conv1D(embed_dim, kernel_size=1, padding='same')(x_trans)
    x_trans = PositionalEncoding(d_model=embed_dim)(x_trans)
    for _ in range(3):
        x_trans = TransformerEncoderLayer(d_model=embed_dim, num_heads=4, d_ff=embed_dim*4)(x_trans)
        
    # ================= 特征融合 =================
    mid = window_size // 2
    c_local = layers.Lambda(lambda t: t[:, mid, :])(local_out)
    c_global = layers.Lambda(lambda t: t[:, mid, :])(global_out)
    
    # 降采样后的中心点
    reduced_len = window_size // 8
    mid_trans = reduced_len // 2
    c_trans = layers.Lambda(lambda t: t[:, mid_trans, :])(x_trans)
    
    # 拼接所有终极特征
    merged = layers.Concatenate()([c_local, c_global, c_trans])
    
    # ================= 原版回归头 (暴力拟合) =================
    d = layers.Dense(256, activation='tanh')(merged)
    d = layers.Dense(128, activation='linear')(d)
    
    power_out = layers.Dense(1, activation='linear', name='power_output')(d)
    
    cls = layers.Dense(64, activation="relu")(merged)
    status_out = layers.Dense(1, activation="sigmoid", name="status_output")(cls)
    
    return Model(inputs=inputs, outputs=[power_out, status_out], name="Dual_Stream_Net")

# ==============================================================================
# 训练流程 (完全对齐 40轮, patience=15, lr=0.001)
# ==============================================================================
if __name__ == "__main__":
    APPLIANCES = ['microwave', 'dishwasher', 'refrigerator']
    CONFIG = {
        'microwave':    {'window': 32,  'step': 2,   'pos_ratio': 0.65, 'status_weight': 5.0, 'cutoff': 1800, 'thresh': 100},
        'dishwasher':   {'window': 32,  'step': 2,   'pos_ratio': 0.6,  'status_weight': 4.0, 'cutoff': 1200, 'thresh': 50},
        'refrigerator': {'window': 480, 'step': 240, 'pos_ratio': 0.5,  'status_weight': 3.0, 'cutoff': 400,  'thresh': 50},
    }
    output_root = Path(OUTPUT_BASE); output_root.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for app in APPLIANCES:
        conf = CONFIG[app]
        print(f"\n--- 🚀 训练 终极双流网络 Dual-Stream: {app.upper()} ---")
        
        x_tr_raw, y_tr_raw = load_redd_data([2, 3, 4, 5, 6], app)
        x_mean, x_std = np.mean(x_tr_raw), np.std(x_tr_raw)
        x_te_raw, y_te_raw = load_redd_data([1], app)
        
        X_all, Y_all, S_all = generate_windows((x_tr_raw - x_mean)/x_std, y_tr_raw, conf['window'], conf['step'], conf['thresh'])
        X_te, Y_te, S_te = generate_windows((x_te_raw - x_mean)/x_std, y_te_raw, conf['window'], conf['step'], conf['thresh'])
        
        X_all = np.expand_dims(X_all, axis=-1)
        X_te = np.expand_dims(X_te, axis=-1)
        
        split = int(0.85 * len(X_all))
        X_tr, Y_tr, S_tr = X_all[:split], Y_all[:split], S_all[:split]
        X_val, Y_val, S_val = X_all[split:], Y_all[split:], S_all[split:]
        
        pos_idx = np.where(S_tr == 1)[0]
        neg_idx = np.where(S_tr == 0)[0]
        if len(pos_idx) > 0:
            target_ratio = conf['pos_ratio']
            desired_pos = int(len(neg_idx) * target_ratio / (1 - target_ratio))
            if desired_pos > len(pos_idx):
                dup_idx = np.random.choice(pos_idx, size=(desired_pos - len(pos_idx)), replace=True)
                X_tr = np.vstack([X_tr, X_tr[dup_idx]])
                Y_tr = np.concatenate([Y_tr, Y_tr[dup_idx]])
                S_tr = np.concatenate([S_tr, S_tr[dup_idx]])
                shuffle_idx = np.random.permutation(len(X_tr))
                X_tr, Y_tr, S_tr = X_tr[shuffle_idx], Y_tr[shuffle_idx], S_tr[shuffle_idx]
        
        model = create_dual_stream_model(window_size=conf['window'])
        
        # 完全对齐基线
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, global_clipnorm=1.0),
            loss={'power_output': 'mse', 'status_output': 'binary_crossentropy'},
            loss_weights={'power_output': 1.0, 'status_output': conf['status_weight']},
            metrics={'power_output': 'mae'}
        )
        
        model_path = output_root / f"{app}_dual_stream.keras"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(str(model_path), monitor='val_power_output_mae', mode='min', save_best_only=True)
        ]
        
        model.fit(X_tr, {'power_output': Y_tr/conf['cutoff'], 'status_output': S_tr}, 
                  validation_data=(X_val, {'power_output': Y_val/conf['cutoff'], 'status_output': S_val}),
                  epochs=40, batch_size=128, callbacks=callbacks, verbose=0)
        
        preds = model.predict(X_te, verbose=0)
        y_pred = np.clip(preds[0].flatten() * conf['cutoff'], 0.0, conf['cutoff'])
            
        mae = np.mean(np.abs(Y_te - y_pred))
        nep = np.sum(np.abs(Y_te - y_pred)) / (np.sum(Y_te) + 1e-8)
        f1 = f1_score((Y_te > conf['thresh']).astype(int), (y_pred > conf['thresh']).astype(int), zero_division=0)
        
        all_results[app] = {'f1': float(f1), 'mae': float(mae), 'nep': float(nep)}
        print(f"✅ Dual-Stream [{app}]: F1={f1:.4f}, MAE={mae:.2f}W, NEP={nep:.4f}")

    with open(output_root / "summary_dual_stream.json", 'w') as f:
        json.dump(all_results, f, indent=2)