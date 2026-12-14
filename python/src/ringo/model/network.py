"""ニューラルネットワークの実装。"""

import mlx.core as mx
import mlx.nn as nn

from ringo.model.features import NUM_PLANES


class ResidualBlock(nn.Module):
    """残差ブロックの実装。"""

    def __init__(self, channels: int):
        """ブロックの初期化。"""
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm(channels)

    def __call__(self, x: mx.array) -> mx.array:
        """残差ブロックの呼び出し。

        3*3畳み込み→正規化→3*3畳み込み→正規化→入力を足す→ReLU

        Args:
            x: ブロックを通る入力。

        Returns:
            残差ブロックの処理が終わった配列。
        """
        skip = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + skip
        return nn.relu(x)


class RinGoNetwork(nn.Module):
    """ニューラルネットワークの実装。"""

    def __init__(self, channels: int = 32, num_blocks: int = 4) -> None:
        """ネットワークの初期化。"""
        super().__init__()
        self.stem_conv = nn.Conv2d(NUM_PLANES, channels, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm(channels)
        self.policy_conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.pass_fc = nn.Linear(channels, 1)
        self.value_fc1 = nn.Linear(channels, channels)
        self.value_fc2 = nn.Linear(channels, 1)
        self.blocks = [ResidualBlock(channels) for _ in range(num_blocks)]

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """ネットワークの呼び出し。

        Args:
            x: encode_board の出力にバッチの軸を足したもの。(N, size, size, NUM_PLANES)

        Returns:
            policy: Policyのロジット。(N, size*size+1)
            value: 価値。(N,)
        """
        # 入口
        x = self.stem_conv(x)
        x = self.stem_bn(x)
        x = nn.relu(x)
        # 胴体
        trunk = x
        for block in self.blocks:
            trunk = block(trunk)
        pooled = trunk.mean(axis=(1, 2))
        # Policy
        p = self.policy_conv(trunk)
        p = p.reshape(p.shape[0], -1)
        pass_logit = self.pass_fc(pooled)
        policy = mx.concatenate([p, pass_logit], axis=1)  # pと結合する
        # value
        v = self.value_fc1(pooled)
        v = nn.relu(v)
        v = self.value_fc2(v)
        v = nn.tanh(v)
        value = v.reshape(v.shape[0])
        return policy, value
