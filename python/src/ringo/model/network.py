"""ニューラルネットワークの実装。"""

import mlx.core as mx
import mlx.nn as nn

from ringo.model.features import NUM_PLANES
from ringo.model.resnet import ResNetTrunk
from ringo.model.transformer import TransformerTrunk


class RinGoNetwork(nn.Module):
    """ニューラルネットワークの実装。"""

    def __init__(
        self,
        arch: str = "resnet",
        channels: int = 32,
        num_blocks: int = 4,
        num_planes: int = NUM_PLANES,
        num_heads: int = 4,
        size: int = 9,
    ) -> None:
        """ネットワークの初期化。

        Args:
            arch: 採用するアーキテクチャ。'resnet', 'transformer'以外の入力が入るとValueError。
            channels: チャンネル数。
            num_blocks: ブロック数。
            num_planes: 平面の数。
            num_heads: ヘッドの数。
            size: 盤のサイズ。
        """
        super().__init__()
        self.policy_conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.pass_fc = nn.Linear(channels, 1)
        self.value_fc1 = nn.Linear(channels, channels)
        self.value_fc2 = nn.Linear(channels, 1)
        if arch == "resnet":
            self.trunk = ResNetTrunk(channels, num_blocks, num_planes)
        elif arch == "transformer":
            self.trunk = TransformerTrunk(channels, num_heads, num_blocks, size)
        elif arch == "transformer-d4":
            self.trunk = TransformerTrunk(channels, num_heads, num_blocks, size, position="d4")
        else:
            raise ValueError(f"unknown arch! {arch}")

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """ネットワークの呼び出し。

        Args:
            x: encode_board の出力にバッチの軸を足したもの。(N, size, size, NUM_PLANES)
            bias: スコアに足す相対位置バイアス。形状(H, L, L)。Noneなら足さない。

        Returns:
            policy: Policyのロジット。(N, size*size+1)
            value: 価値。(N,)
        """
        trunk = self.trunk(x)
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
