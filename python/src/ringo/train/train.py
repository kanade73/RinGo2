"""ニューラルネットワークの学習。"""

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from ringo.model.mlx_utils import to_float
from ringo.model.network import RinGoNetwork


def loss_fn(
    model: RinGoNetwork,
    x: mx.array,
    target_p: mx.array,
    target_v: mx.array,
    value_weight: float = 1.0,
) -> tuple[mx.array, mx.array, mx.array]:
    """policy の交差エントロピーに重み付きの value の二乗誤差を加える。

    policyは分布、valueは値なので、交差エントロピーと二乗誤差を取る。(メモ)

    Args:
        model: ニューラルネットワーク。
        x: 対象となる配列。
        target_p: policyの正解の値。
        target_v: valueの正解の値。
        value_weight: valueの損失にかける重み。
    Returns:
        重み付きの合計、policy_loss、重みをかける前の value_loss のタプル。
    """
    logits, v = model(x)
    log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    policy_loss = -mx.sum(target_p * log_p, axis=-1).mean()
    value_loss = mx.mean((v - target_v) ** 2)
    return policy_loss + value_weight * value_loss, policy_loss, value_loss


def train(
    model: RinGoNetwork,
    train_inputs: mx.array,
    train_policy: mx.array,
    train_value: mx.array,
    val_inputs: mx.array,
    val_policy: mx.array,
    val_value: mx.array,
    path: Path | str,
    value_weight: float = 1.0,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> float:
    """モデルのトレーニング。

    KataGoなどは SGD + momentum だがこれは長い時間学習すること前提だからである。
    RinGo2では短い時間で学習を効率的に行うため、今のところAdamWを使う。

    Args:
        model: 訓練するネットワーク。
        train_inputs: .npzファイルから読み込まれる形状(N, size, size, 4)の平面。学習用。
        train_policy: Policyの分布。形状は(N, size*size+1)。学習用。
        train_value: 価値。形状は(N,)。学習用。
        val_inputs: 検証用のinputs。
        val_policy: 検証用のpolicy。
        val_value: 検証用のvalue。
        path: 重みの保存先のパス。
        value_weight: valueの損失にかける重み。
        epochs: エポック数。
        batch_size: バッチサイズ。
        lr: 学習率。

    Returns:
        最良の検証損失。
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)  # 最初に保存用のディレクトリを切る
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=1e-4)
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    n = train_inputs.shape[0]
    best = float(math.inf)
    for epoch in range(epochs):
        model.train()  # 推論モードから学習モードに変更
        perm = mx.random.permutation(n)
        total = p_total = v_total = 0.0
        # バッチ処理の部分(メモ)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            (loss, p_loss, v_loss), grads = loss_and_grad(
                model,
                train_inputs[idx],
                train_policy[idx],
                train_value[idx],
                value_weight=value_weight,
            )
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            b = idx.shape[0]
            total += to_float(loss) * b
            p_total += to_float(p_loss) * b
            v_total += to_float(v_loss) * b
        print(
            f"epoch {epoch + 1}: loss {total / n:.4f}"
            f" (policy {p_total / n:.4f}, value {v_total / n:.4f})"
        )
        # ここに検証を入れる(メモ)。
        # 多分メモリに乗るので、スライスしたりしない。
        model.eval()  # 検証のため推論モードに変更
        val_loss, val_p_loss, val_v_loss = loss_fn(
            model, val_inputs, val_policy, val_value, value_weight=value_weight
        )
        print(
            f"validation: loss {val_loss:.4f}"
            f" (policy {val_p_loss:.4f}, value {val_v_loss:.4f})"
            f" best {best:.4f}"
        )
        if val_loss < best:
            best = to_float(val_loss)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            model.save_weights(str(path))
    return best
