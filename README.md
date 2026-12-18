# shiori

Discord 通話の録音 (Craig) を Whisper で文字起こしし、Claude Code に要約させて Notion に投稿するパイプライン。

```
Craig (録音) ─► Groq Whisper (文字起こし) ─► Claude Code (要約) ─► Notion (投稿)
```

## 前提

- [uv](https://github.com/astral-sh/uv) (`brew install uv` または `nix-shell -p uv`)
- `ffmpeg` / `ffprobe` が PATH 上にあること
- `claude` CLI (Claude Code) が PATH 上にあること
- Notion インテグレーションを親ページ/DB に「招待」済みであること

依存は `pyproject.toml` に宣言済み。`uv run shiori` が初回に自動で揃えます (`uv sync` 不要)。

## ファイル構成

```
pyproject.toml
uv.lock
src/shiori/
  __main__.py        # python -m shiori
  cli.py             # argparse + main
  config.py          # .env ロード、定数、出力ファイル名生成
  util.py            # log / require_env / stream_download
  recording.py       # ローカル / 直接URL / Craig 共有URL 取得
  audio.py           # ffmpeg ラッパ + ZIP 解析 (Track)
  whisper.py         # Groq Whisper + マルチトラック合成 (Segment)
  summarize.py       # Claude Code 呼び出し + プロンプト
  notion.py          # Notion API + Markdown→blocks 変換
```

## セットアップ

```bash
# .env.example をコピーして値を埋める
cp .env.example .env
$EDITOR .env
```

`.env` の中身:

```
GROQ_API_KEY=gsk_xxx
NOTION_API_KEY=secret_xxx
NOTION_PARENT_ID=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

プロジェクトルートの `.env` を自動で読み込みます。既に `export` 済みの環境変数は `.env` で上書きしません。

## 使い方

入力フォーマットによって動作モードが切り替わります。

| 入力 | モード | 話者分離 | コスト |
|---|---|---|---|
| `.flac` / `.m4a` 等 単一音声 (mix) | single | なし | 1 トラック分 |
| **Craig マルチトラック ZIP** | multitrack | あり (`話者: 発言`) | トラック数 × 録音長 |

録音ファイルは `input/` に置き、文字起こし/要約は `output/` に自動保存されます (中身は `.gitignore` 済み)。

### single (mix) モード

```bash
uv run shiori input/craig-xxx.flac
```

出力先 / Notion タイトルは実行時刻から自動決定:
- `output/yyyy-mm-dd_HHMM.transcript.txt`
- `output/yyyy-mm-dd_HHMM.summary.md`
- Notion ページタイトル: `yyyy-mm-dd mtg` (時刻なし)

同じ日に複数回実行しても時刻サフィックスで上書きを回避します。`--post-only` は当日の最新ペアを自動で拾います。

### multitrack モード (推奨: 話者付き議事録)

Craig の共有 URL (`https://craig.horse/rec/<id>?key=<key>`) を直接渡せば cook → multi-track FLAC ZIP の取得まで自動でやります:

```bash
uv run shiori "https://craig.horse/rec/bZvlP9mrDcvU?key=55bRwv"
```

トラック名 (`1-shuya.flac` 等) から話者名を取得し、**各トラックの無音区間をカットしてから秒数・サイズ上限内のチャンクに詰め、Whisper の `verbose_json` に投げて元録音のタイムスタンプへ復元**します。

- 話していない無音区間を送信しないため、Groq の ASPH/ASPD (時間・日あたりの音声秒数制限) 消費と幻聴を大幅に削減
- 1 チャンクを最大 600 秒 / 24MB 以内に分割し、単一リクエストでの 413 エラー (ASPH 上限超過) を防止
- 429 レート制限時は `whisper-large-v3-turbo` へ自動フォールバックし、両モデルが制限中の場合は `Retry-After` に従って待機・再試行
- Whisper が返す `no_speech_prob > 0.6` のセグメントを捨てて幻聴をさらに抑制

文字起こし出力例:

```
[00:00:05] shuya: えーと、今日は週次定例ですね
[00:00:08] alice: はい、よろしくお願いします
[00:00:12] bob:   アジェンダを確認します
```

### その他

```bash
# モード強制 (自動判定を上書き)
uv run shiori input.zip --mode single
uv run shiori input.flac --mode multitrack

# Notion 投稿せず結果だけ確認
uv run shiori recording.flac --skip-notion

# Notion 投稿だけリトライ (当日の output/yyyy-mm-dd_HHMM.* の最新ペアを読む)
uv run shiori --post-only

# DB のカテゴリープロパティを付ける
uv run shiori --post-only --property 'カテゴリー=議事録'

# python 直接呼び出しでも動く
uv run python -m shiori input.zip
```

## オプション

| フラグ | 説明 |
|---|---|
| `--language` | Whisper 言語コード (既定 `ja`、空文字で自動判定) |
| `--parent-type {auto,page,database}` | Notion 親種別 (既定: auto = API 自動判定) |
| `--claude-bin` | `claude` CLI のパス |
| `--context-file PATH` | 要約時に Claude へ渡す事前情報 (参加者・議題・固有名詞等) のテキストファイル |
| `--skip-notion` | Notion 投稿をスキップ |
| `--keep-workdir` | 中間ファイルの作業ディレクトリを残す |
| `--mode {auto,single,multitrack}` | 動作モード強制 (既定: auto) |
| `--post-only` | Whisper/Claude をスキップして当日の `output/yyyy-mm-dd_HHMM.*` 最新ペアを投稿 |
| `--property NAME=VALUE` | DB の追加プロパティ。複数回指定可。multi_select は `,` 区切り。例: `--property 'カテゴリー=議事録,定例'` |

## パイプラインの流れ

### single モード
1. **取得** (`recording.py`): ローカルパス or HTTP(S) URL を受け取り、必要ならダウンロード。
2. **変換** (`audio.py`): `ffmpeg` で 16kHz / モノラル / FLAC に変換。24MB または 600 秒を超える場合は時間ベースで分割。
3. **文字起こし** (`whisper.py`): Groq の `whisper-large-v3` (環境変数 `WHISPER_MODEL` で変更可、429 時は `whisper-large-v3-turbo` へフォールバック / 待機リトライ)。前チャンクの末尾を次チャンクの `prompt` に渡して文脈を継承。
4. **要約** (`summarize.py`): `claude -p <prompt>` を非対話で実行し、議事録 Markdown を生成。
5. **投稿** (`notion.py`): Markdown を見出し/箇条書き/TODO/段落の Notion ブロックに変換して投稿。文字起こし全文も末尾に添付。

### multitrack モード
1. **取得**: 上と同じ。Craig 共有 URL なら v1 API 経由で cook → ZIP ダウンロードまで自動。
2. **展開** (`audio.py`): ZIP を解凍し、`1-<speaker>.flac` 形式から (index, 話者名, 音声パス) のトラックを抽出。
3. **無音除去・チャンク化** (`audio.py`): 各トラックを 16kHz/mono PCM へ展開し、`ffmpeg silencedetect` で無音区間を除去。発話区間を 600 秒 / 24MB 以内の FLAC チャンクに詰め、元録音時刻との対応表を保持。
4. **トラック単位の文字起こし** (`whisper.py`): 各チャンクを Groq Whisper の `verbose_json` に投入し、セグメント (`start/end/text/no_speech_prob`) を取得。`no_speech_prob > 0.6` のセグメントを捨て、対応表で元録音の絶対秒に復元。429 時はフォールバックモデル切替・待機リトライを行う。
5. **時系列マージ**: 全話者のセグメントを `start` でソートし、`[hh:mm:ss] 話者: 発言` 形式の文字起こしを生成。
6. **要約 / 投稿**: single と同じ。Claude には「話者ラベル付き」を明示するプロンプトを渡し、議事録の担当者特定に活用させる。
