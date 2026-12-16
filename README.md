# RinGo2
![Python](https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

## 概要

RinGo2はコンピュータ囲碁のプロジェクトで、 Apple Silicon 上で強い囲碁プログラムを目指します。
個人の学習用途でもあるため、まず人間が Python で実装します。その後 Apple Silicon の性能をフルに活かすためにエージェントがC++に移植します。

## 現状
- UCT-MCTSの実装を終えました。(v0.1-uct) 9路・sims=100 で random に 19/20（95%、95%信頼区間 76.4–99.1%）
- NNなしのPUCT-MCTSの実装を終えました。(v0.2-puct) 9路・sims=100 で random に 19/20（95%、95%信頼区間 76.4–99.1%）、UCT に 12/20
- 学習していないNNを評価器にしたPUCT-MCTSの実装を終えました。(v0.3-nn-eval) 9路で最後まで対局できることを確認しました。学習前のため random に 1/10
- v0.2 の自己対戦をまねて NN を学習しました（v0.4 はタグなし）。v0.2 には 7/20 でした。弱い自己対戦の勝敗ラベルでは序盤の value が学べず、「教師をまねて教師に勝つ」という目標が、ラベルの質という本質的な問題に合っていなかったと分かりました。
- NN 自身の自己対戦で10世代を重ねました。(v0.5-selfplay) 9路・sims=100 で、10世代目が0世代目（v0.4 の NN）に 38/40（95%、95%信頼区間 83.5–98.6%）、黒番 18/20・白番 20/20。v0.2 にも 40/40（95%信頼区間 91.2–100%）。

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

### 自己対戦で世代を重ねる (`scripts/selfplay_loop.sh`)

最初の重みから、自己対戦 → 学習 → 前の世代との対局 を世代ごとに繰り返します。次の例では、`runs/v0.5/` に10世代分の自己対戦・重み・ログを書き出します。途中で止めても、同じコマンドで続きから再開します。局数やシミュレーション回数は環境変数で変えられます（スクリプト冒頭を参照）。

```sh
scripts/selfplay_loop.sh checkpoints/v0.4-clean.safetensors v0.5 10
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

## ロードマップ
### 実装(~v1.0)
AlphaZero 型のエンジンを一通り動くように作ります。
- ~~**v0.4-imitation** v0.2 の自己対戦をまねてNNを学習し、v0.2 に勝ち越す。~~ 目標の立て方が合っていなかったため、ラベルの質を上げる v0.5 に引き継ぎました。
- ~~**v0.5-selfplay** NN自身の自己対戦で世代を重ね、世代が進むほど強くなる。~~ 達成しました。
- **v1.0-baseline** C++に移植し、以降の実験の基準にする。

### 強化(v1.0~)
v1.0 を最初の基準にして変更ごとに強さを測って比べます。
- 例: 入力特徴（履歴など）、ネットワークの大きさ、探索の工夫
