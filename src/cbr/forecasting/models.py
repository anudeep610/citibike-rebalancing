"""Keras forecasting models. Every model outputs 160 non-negative scaled counts."""
from __future__ import annotations

import keras
from keras import layers, regularizers

OUT = 160  # 4 horizon steps x 20 zones x 2 directions


def single_layer(in_dim: int = 676, name: str = "single_layer") -> keras.Model:
    """One softplus layer: effectively a non-negative linear regression."""
    inp = keras.Input((in_dim,), name="x")
    return keras.Model(inp, layers.Dense(OUT, activation="softplus")(inp), name=name)


def mlp(in_dim: int = 676, act: str = "relu", units: int = 256, name: str = "mlp") -> keras.Model:
    """Two hidden Dense layers of ``units`` with activation ``act``."""
    inp = keras.Input((in_dim,), name="x")
    x = layers.Dense(units, activation=act)(inp)
    x = layers.Dense(units, activation=act)(x)
    return keras.Model(inp, layers.Dense(OUT, activation="softplus")(x), name=name)


def dnn(hp: dict, in_dim: int = 676, name: str = "dnn") -> keras.Model:
    """Configurable deep network. ``hp``: n_layers, units, dropout, l2, batch_norm (bool)."""
    reg = regularizers.l2(hp["l2"]) if hp.get("l2", 0) > 0 else None
    inp = keras.Input((in_dim,), name="x")
    x = inp
    for _ in range(hp["n_layers"]):
        x = layers.Dense(hp["units"], kernel_regularizer=reg)(x)
        if hp.get("batch_norm"):
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        if hp.get("dropout", 0) > 0:
            x = layers.Dropout(hp["dropout"])(x)
    return keras.Model(inp, layers.Dense(OUT, activation="softplus")(x), name=name)


def rnn(cell: str, lookback: int, known_dim: int = 356, name: str | None = None) -> keras.Model:
    """past_seq (L, 49) -> {SimpleRNN|LSTM|GRU}(64) -> concat known -> Dense(256) -> Dropout(0.2) -> Dense(160)."""
    layer = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}[cell]
    seq = keras.Input((lookback, 49), name="past_seq")
    known = keras.Input((known_dim,), name="known")
    h = layer(64)(seq)
    x = layers.Concatenate()([h, known])
    x = layers.Dropout(0.2)(layers.Dense(256, activation="relu")(x))
    return keras.Model({"past_seq": seq, "known": known}, layers.Dense(OUT, activation="softplus")(x), name=name or f"{cell}_L{lookback}")


def cnn_lstm(lookback: int = 24, rows: int = 48, cols: int = 16, known_dim: int = 356, name: str = "cnn_lstm") -> keras.Model:
    """Per-frame CNN over the city grid image, then an LSTM over time, merged with the known features."""
    seq = keras.Input((lookback, rows, cols, 2), name="grid_seq")
    known = keras.Input((known_dim,), name="known")
    x = layers.TimeDistributed(layers.Conv2D(16, 3, padding="same", activation="relu"))(seq)
    x = layers.TimeDistributed(layers.MaxPooling2D(2))(x)
    x = layers.TimeDistributed(layers.Conv2D(32, 3, padding="same", activation="relu"))(x)
    x = layers.TimeDistributed(layers.MaxPooling2D(2))(x)
    x = layers.TimeDistributed(layers.Flatten())(x)
    x = layers.TimeDistributed(layers.Dense(128, activation="relu"))(x)
    h = layers.LSTM(64)(x)
    x = layers.Concatenate()([h, known])
    x = layers.Dropout(0.2)(layers.Dense(256, activation="relu")(x))
    return keras.Model({"grid_seq": seq, "known": known}, layers.Dense(OUT, activation="softplus")(x), name=name)
