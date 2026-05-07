# LLM Multi-Agent Fire Evacuation Simulation

## 概要

LLMエージェントの**創発性**と**自律性**を発現させることを目的とした2次元空間マルチエージェントシミュレーション。エージェントには生の数値データ（占有率、火災の強度・距離等）のみを提供し、行動指示や定性的評価（「危険」「快適」等）は一切与えない。エージェント自身が状況を解釈し、**意思決定・コミュニケーション（日本語）を通じて集団的な行動パターンが創発する**様子を観察する。

フィールドに複数の場所（左右のバー）が存在し、シミュレーション途中で複数の火災イベントが発生する。エージェントは自律的に危険を察知・伝達し、全員を安全な場所へ避難させる。

---

## 主な特徴

| 特徴 | 詳細 |
|------|------|
| **ハイブリッド知性** | 安全判断はルール、曖昧な社会的判断はLLMが担当 |
| **日本語コミュニケーション** | エージェント間メッセージは日本語で生成 |
| **創発的役割分化** | 指揮者・情報中継者・生存確認者など役割が自然発生 |
| **完全ローカル実行** | Ollama使用（APIコスト¥0） |
| **62テスト** | TDD手法による品質保証 |

---

## パフォーマンス実績

- **避難成功率**: 15/15 (100%)
- **平均実行時間**: 0.57分 (34秒) ※ベースライン比 -97.6%
- **実行時間範囲**: 0.30〜0.95分 (分散比 3.17x)
- **LLM呼び出し**: 火災文脈がある瞬間のみ (無駄なAPIコール排除)
- **動画長**: 約27秒 (90ステップ × 3フレーム @ 10fps)

---

## 必要な環境

- Python 3.8以上
- [Ollama](https://ollama.ai/) (LLMサーバー)
- FFmpeg (動画生成を行う場合のみ)
- 必要なPythonパッケージ (`requirements.txt` 参照)

---

## セットアップ

### 1. 仮想環境の作成

#### macOS/Linux:
```bash
chmod +x setup_mac.sh
./setup_mac.sh
source venv/bin/activate
```

#### Windows:
```cmd
setup_win.bat
venv\Scripts\activate.bat
```

#### 手動:
```bash
python -m venv venv
# macOS/Linux: source venv/bin/activate
# Windows:     venv\Scripts\activate.bat
pip install -r requirements.txt
```

### 2. Ollamaのセットアップ

```bash
# Ollamaサーバーを起動
ollama serve

# 使用するモデルをダウンロード (例: llama3.2)
ollama pull llama3.2
```

### 3. 設定ファイルの編集

`config.yaml` の `llm.model` を、インストール済みのモデル名に変更:

```yaml
llm:
  model: "llama3.2"  # ollama list で確認したモデル名を指定
  base_url: "http://localhost:11434"
```

---

## 実行方法

```bash
# シミュレーション実行
python main.py

# カスタム設定で実行
python main.py --config config.yaml
```

### 動画生成

```bash
# シミュレーション後、output/ から動画を生成
python visualization/generate_video.py output/ -o output/simulation.mp4 --fps 10 --dpi 120
```

| オプション | デフォルト | 説明 |
|---|---|---|
| `data_dir`（必須） | — | シミュレーション結果のディレクトリ |
| `-o`, `--output` | `simulation.mp4` | 出力MP4ファイル名 |
| `--fps` | `10` | フレームレート |
| `--dpi` | `120` | 画像解像度 |
| `--spf` | `3` | ステップあたりのフレーム数 |

### ブラウザビューア

`visualization/viewer.html` をブラウザで開き、`output/` フォルダを選択してインタラクティブに再生できます。

---

## アーキテクチャ

### ハイブリッド知性設計

```
センサー層   : 直接知覚 (火災半径内) + SYS-WARN即時伝播
              ↓
判断層      : [安全判断 → ルールエンジン]
              [曖昧な社会的判断 → LLM (llama3.2/qwen3.5)]
              ↓
行動層      : 移動 / 滞在 / 通信 (日本語メッセージ)
```

### 重要な最適化

| 最適化 | 効果 |
|--------|------|
| Phase 3 context-skip | 火災文脈なし → LLMスキップ (前フェーズのムダ排除) |
| SYS-WARN即時伝播 | 火災検知同ステップで近傍全員へ伝播 |
| Transitive relay | 検証済みknown_firesを連鎖中継 |
| Canonical fire ID | 位置ベースID統一 (幽霊火災誤認を根絶) |
| Path lookahead | 8ユニット先を投影し火災回避を早期計画 |
| Organic drift | 避難後3層同心円軌道 (tier0/1/2) で自然な動きを演出 |

### フェーズ構成

各ステップの実行順序:

0. **火災活性化** — `step >= start_step` の火災を発生
1. **Phase 1: メッセージ決定** — 文脈に応じてLLM呼び出しまたはスキップ
2. **Phase 2: メッセージ送信** — 移動前の位置で近傍エージェントへ配信
3. **Phase 3: 行動決定** — ルールorLLMで move/stay を決定
4. **Phase 4: 移動実行** — グリッド上で1ステップ移動

---

## 設定ファイル（config.yaml）

主要パラメータ:

```yaml
simulation:
  duration: 90          # シミュレーションステップ数
  half_space_size: 25   # フィールド半径 (-25〜+25)

agents:
  num_agents: 15
  communication_radius: 5

places:
  - name: "left_bar"
    type: "bar"
    center_x: -15
    center_y: 0
    half_size: 5
    capacity: 12
  - name: "right_bar"
    type: "bar"
    center_x: 15
    center_y: 0
    half_size: 5
    capacity: 10

fires:
  - name: "fire_1"
    start_step: 35
    intensity: 0.8
    radius: 15
    center_x: 15
    center_y: 10
  - name: "fire_2"
    start_step: 45
    intensity: 0.5
    radius: 8
    center_x: -10
    center_y: -10

llm:
  model: "llama3.2"      # 使用するOllamaモデル
  base_url: "http://localhost:11434"
  temperature: 0.5

optimization:
  use_rule_navigation: true     # ハイブリッドモード (推奨)
  use_immediate_warnings: true  # SYS-WARN即時伝播
  bar_ambiguity_threshold: 10   # LLM委譲ゾーン幅
```

---

## テスト

```bash
# 62テスト全実行
python -m pytest test_*.py -q

# 個別実行例
python -m pytest test_canonical_fire_id.py test_immediate_warning.py -v
```

テストファイル一覧 (62テスト):

| ファイル | テスト数 | 対象機能 |
|---------|---------|---------|
| `test_canonical_fire_id.py` | 7 | 火災ID正規化 |
| `test_global_awareness.py` | 7 | 全体認知度管理 |
| `test_immediate_warning.py` | 5 | SYS-WARN即時伝播 |
| `test_path_lookahead.py` | 10 | 経路先読み安全確認 |
| `test_phase3_context_skip.py` | 7 | LLMスキップ最適化 |
| `test_rule_navigation.py` | 11 | ルールベース航法 |
| `test_saturation_skip.py` | 6 | 情報飽和検出 |
| `test_source_preservation.py` | 4 | 情報源信頼度保持 |
| `test_transitive_sys_warn.py` | 5 | 中継SYS-WARN伝播 |

---

## 出力

- `output/frame_*.png` — シミュレーションフレーム画像
- `output/messages.jsonl` — エージェント間メッセージ履歴
- `output/memory_reasoning.jsonl` — 行動理由・記憶ログ
- `output/simulation.mp4` — 動画 (generate_video.py で生成)
- `simulation.log` — 詳細ログ

---

## ライセンス

GNU General Public License v3.0 — 詳細は [LICENSE.txt](LICENSE.txt) を参照。
