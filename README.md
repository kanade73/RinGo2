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

### 世代ごとのAttentionを解析する (`ringo analyze`)

同じ局面セットに対する Transformer のAttentionを各世代で解析し、ブロック・ヘッド別の統計量を `gen-N.json` に保存します。`gen-0.safetensors` を含む世代番号の数値順に処理し、欠番は無視します。Attention行列はJSONに保存しません。

局面セットは盤サイズと、再現する局面のID・着手列を持つJSONです。座標は左上を `[0, 0]` とする `[x, y]`、パスは `"pass"` で記録します。`ply` は再生する着手数で、省略時は着手列をすべて再生します。着手列をファイルに含めるため外部棋譜への参照はなく、ファイル内容のSHA-256が変わると再解析されます。

```json
{
  "schema_version": 1,
  "size": 9,
  "positions": [
    {"id": "empty", "moves": []},
    {"id": "opening", "moves": [[2, 2], [6, 6], [2, 6], [6, 2]]},
    {"id": "middle", "moves": [[2, 2], [6, 6], [2, 6], [6, 2], [4, 4], [3, 5], [5, 3], [1, 4], [7, 4], [4, 1], [4, 7], [0, 4]], "ply": 12},
    {"id": "endgame", "moves": [[2, 2], [6, 6], [2, 6], [6, 2], [4, 4], [3, 5], [5, 3], [1, 4], [7, 4], [4, 1], [4, 7], [0, 4], [8, 4], [4, 0], [4, 8], [2, 4], [6, 4], [4, 2], [4, 6], [1, 1], [7, 7], [1, 7], [7, 1], [3, 3]], "ply": 24}
  ]
}
```

上の着手列は形式の例です。実験では、序盤・中盤・終盤を代表する局面を実際の棋譜から選び、同じファイルをすべての世代で使います。

```sh
uv run ringo analyze --run runs/transformer-d4 --arch transformer-d4 \
  --positions data/analysis/positions.json --out analysis/transformer-d4
```

モデル設定を既定値 (channels=32, blocks=4, heads=4) から変更した重みには、対応する値を `--channels`、`--blocks`、`--heads` で指定します。`--batch-size` は一度に推論する局面数で、既定値は1です。

各JSONの `blocks` 配列は0始まりのブロックとヘッドを持ち、各指標に `mean`、`std`、`p05`、`p25`、`p50`、`p75`、`p95`、`within_var`、`between_var`、`eta_sq` を記録します。分位点はNumPyの線形補間、分散は `ddof=0` です。Attention Entropyと集計はfloat64で計算し、`effective_size` は各交点でEntropyを指数変換した後の算術平均です。`eta_sq` は全分散が0のとき `null` になります。

`gen-0.json` のメタデータとブロック・ヘッド別結果は次のような形です (ハッシュ値と統計値は例です)。

```json
{
  "metadata": {
    "generation": 0,
    "arch": "transformer-d4",
    "board_size": 9,
    "model_config": {"channels": 32, "blocks": 4, "heads": 4},
    "position_count": 4,
    "weights_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "positions_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
    "analysis_settings": {
      "metrics": ["entropy", "effective_size", "self_mass", "local_mass", "excess_local_mass"],
      "quantile_method": "linear",
      "std_ddof": 0,
      "variance_ddof": 0,
      "position_weighting": "equal",
      "effective_size_aggregation": "arithmetic_mean_of_exp_entropy",
      "entropy_dtype": "float64",
      "summary_dtype": "float64"
    },
    "schema_version": 1,
    "analysis_version": 2
  },
  "blocks": [
    {
      "index": 0,
      "heads": [
        {
          "index": 0,
          "metrics": {
            "entropy": {
              "mean": 3.28,
              "std": 0.41,
              "p05": 2.61,
              "p25": 3.01,
              "p50": 3.31,
              "p75": 3.56,
              "p95": 3.88,
              "within_var": 0.12,
              "between_var": 0.05,
              "eta_sq": 0.29
            }
          }
        }
      ]
    }
  ]
}
```

実際のJSONは全ブロック・全ヘッドと5指標を含みます。

JSONには重みと局面セットのSHA-256、モデル構成、解析設定、`schema_version`、`analysis_version` が含まれます。これらが一致し、JSONが完全で有効な場合は推論を省略します。新しい世代だけが追加された場合は既存世代を再利用し、重み・局面セット・解析設定・バージョンが変わった世代や破損したJSONは再解析します。

### Attention の推移と盤面を可視化する (`ringo report`)

`analyze` の出力から、ブラウザでオフライン閲覧できる単一の HTML を作ります。実験ごとに別の集計ディレクトリを使ってください。条件が異なる世代や古い形式の JSON が混ざっている場合は生成を中止します。

```sh
# 世代推移と全ヘッドの比較だけなら再推論は不要
uv run ringo report --stats analysis/transformer-d4 --out analysis/trends.html

# 上の局面セットのうち、指定した局面と世代の組み合わせだけ盤面も埋め込む
uv run ringo report --stats analysis/transformer-d4 --out analysis/boards.html \
  --run runs/transformer-d4 --positions data/analysis/positions.json \
  --generation 0 --generation 10 --position opening --position middle
```

- 全ヘッドの表からセルを選ぶとそのヘッドの推移が表示されます。グラフを押すと比較する世代が変わります。平均の帯は全局面・交点の第1〜第3四分位数です。B1/H1 が JSON のブロック0・ヘッド0です。
- 詳細には集計時と同じ重み・局面ファイルが必要です。世代の指定を省略すると最新世代、局面 ID の指定を省略すると先頭局面を使います。盤上を押すと、その交点からの参照先を表示します。座標は左下を A1 とし、列名は I を飛ばします。
- HTML には指定した盤面とその全層の Attention が含まれます。4ブロック・4ヘッドで1世代1局面あたり9路で約0.53 MiB、19路で約10.6 MiB 増えます。詳細を絞るとファイルを小さく保てます。重みは埋め込みません。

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
