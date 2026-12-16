"""ResNetのTrunkの実装。"""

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


class ResNetTrunk(nn.Module):
    """RinGoNetworkでResNet採用時のTrunkの実装。"""

    def __init__(self, channels: int, num_blocks: int, num_planes: int = NUM_PLANES) -> None:
        """ResNetTrunkの初期化。

        Args:
            channels: チャンネル数。
            num_blocks: ブロック数。
            num_planes: 平面の数。
        """
        super().__init__()
        self.stem_conv = nn.Conv2d(num_planes, channels, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm(channels)
        self.blocks = [ResidualBlock(channels) for _ in range(num_blocks)]

    def __call__(self, x: mx.array) -> mx.array:
        """ResNetTrunkの呼び出し。

        Args:
            x: ブロックを通る入力。形状(N, H, W, num_planes)

        Returns:
            ブロックの出力。形状(N, H, W, channels)
        """
        x = self.stem_conv(x)
        x = self.stem_bn(x)
        x = nn.relu(x)
        for block in self.blocks:
            x = block(x)
        return x
