# RinGo2
![Python](https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white)

## 概要

RinGo2はコンピュータ囲碁のプロジェクトで、 Apple Silicon 上で強い囲碁プログラムを目指します。

## 現状
最新版は v1.0-baseline です。9路・sims=100 で、Transformer が ResNet の10世代目に 19/100（95%信頼区間 12.5–27.8%）。
これまでの版と結果は [Releases](https://github.com/kanade73/RinGo2/releases) にあります。

## インストール
リポジトリのルートから `python/` に移動し、依存関係をインストールします。

```sh
# uvが入っていない場合のみ実行
curl -LsSf https://astral.sh/uv/install.sh | sh

cd python
uv sync
```

## 使い方

以下のコマンドは `python/` ディレクトリで実行します。

### プレイヤー同士を対局させる (`ringo match`)

9路盤で、1手あたり20回シミュレーションするPUCT-MCTSとランダムプレイヤーを2局対戦させます。AとBは黒白を交互に担当し、最後にAの勝率が表示されます。

```sh
uv run ringo match --a mcts:sims=20 --b random --size 9 --games 2 --seed 42
```

### GTPエンジンを起動する (`ringo gtp`)

GTPエンジンを起動すると、標準入力からコマンドを受け付けます。次の例では、`play b D4` で黒をD4に打ち、`genmove w` でエンジンに白の手を打たせます。`quit` で終了します。

```sh
uv run ringo gtp --player mcts:sims=200 --size 9 --seed 42 <<'EOF'
play b D4
genmove w
quit
EOF
```

### 学習済みの重みで対局させる

v1.0 の重みを [Releases](https://github.com/kanade73/RinGo2/releases/tag/v1.0-baseline) からダウンロードし、`checkpoints/` に置きます。

```sh
mkdir -p checkpoints
base=https://github.com/kanade73/RinGo2/releases/download/v1.0-baseline
curl -fL -o checkpoints/v1.0-transformer-gen20.safetensors "$base/v1.0-transformer-gen20.safetensors"
curl -fL -o checkpoints/v1.0-target-resnet-gen10.safetensors "$base/v1.0-target-resnet-gen10.safetensors"
```

`eval=nn` でNNを評価器にし、`weights=` に重みのファイル、`arch=` にその重みのモデル（`resnet` 、 `transformer`、もしくは `transformer-d4` 既定値は `resnet`）を指定します。次の例では、Transformer と ResNet を2局対戦させます。`ringo gtp` の `--player` にも同じ書き方が使えます。

```sh
uv run ringo match \
  --a mcts:sims=100,eval=nn,arch=transformer,weights=checkpoints/v1.0-transformer-gen20.safetensors \
  --b mcts:sims=100,eval=nn,arch=resnet,weights=checkpoints/v1.0-target-resnet-gen10.safetensors \
  --size 9 --games 2 --seed 42 --random-moves 4
```

### 自己対戦で世代を重ねる (`scripts/selfplay_loop.sh`)

初期重みから、自己対戦 → 学習 → 前の世代との対局を世代ごとに繰り返します。まず、現行モデルの9路盤用のランダムな初期重みを生成します。

```sh
mkdir -p checkpoints
uv run python - <<'PY'
import mlx.core as mx

from ringo.model.network import RinGoNetwork

mx.random.seed(42)
for arch in ("resnet", "transformer", "transformer-d4"):
    RinGoNetwork(arch=arch, size=9).save_weights(f"checkpoints/{arch}-init.safetensors")
PY
```

使いたいモデルに対応するコマンドを実行します。10世代分の自己対戦・重み・ログは、それぞれ `runs/resnet-example/` と `runs/transformer-example/` に書き出されます。途中で止めても、同じ自己対戦コマンドで続きから再開できます。局数やシミュレーション回数は環境変数で変えられます（スクリプト冒頭を参照）。

```sh
scripts/selfplay_loop.sh checkpoints/resnet-init.safetensors resnet-example 10
ARCH=transformer scripts/selfplay_loop.sh checkpoints/transformer-init.safetensors transformer-example 10
```

Transformerには2種類のものがあり、片方は #28 で実装された盤面を回転・鏡映しても対応する着手の評価が変わらない方式を使用することもできます。その場合は上のコマンドの `ARCH=...` より後を以下に変更します。

```sh
ARCH=transformer-d4 scripts/selfplay_loop.sh checkpoints/transformer-d4-init.safetensors transformer-d4-example 10
```

## 構成

```text
.
├── .github/
│   └── workflows/
├── cpp/  # C++での実装（未実装）
└── python/  # Python実装
    ├── src/
    │   └── ringo/
    │       ├── core/  # 盤やスコアなど囲碁に関する実装
    │       ├── engine/  # 探索やGTPエンジンの実装
    │       ├── model/  # ニューラルネットワークの実装
    │       └── train/  # ニューラルネットワークの学習の実装
    └── tests/
        ├── core/
        ├── engine/
        ├── model/
        └── train/
```

## 開発

`python/` ディレクトリで、CIと同じチェックを実行できます。

```sh
uv sync --locked            # ロックファイルに従って依存関係をインストール
uv run ruff check           # リント
uv run ruff format --check  # フォーマットの確認
uv run ty check             # 型チェック
uv run pytest               # テストスイートの実行
```

## 今後
v1.0 を基準に、変更ごとに強さを測って比べます。
- 目標: Transformer で、ResNet の10世代目に勝ち越す（v1.0 では 19/100）。
- C++ への移植は、ネットワークの形が固まってから行います。

## ライセンス
[MIT License](LICENSE)
