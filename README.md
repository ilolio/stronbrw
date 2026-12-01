# PP-DocLayout-S Web

PaddlePaddle の文書レイアウト検出モデル [PP-DocLayout-S](https://huggingface.co/PaddlePaddle/PP-DocLayout-S) を、ブラウザ内で ONNX Runtime Web により推論し、検出結果を可視化する Web ツールです。
画像や PDF はブラウザの外に送信されません。

## 機能

- 入力: 画像ファイル (PNG / JPEG / WebP など)、PDF、ドラッグ&ドロップ、クリップボードからの貼り付け
- PDF はページ単位で描画して推論します (長辺 2000px で描画)。ページ送りで次のページを推論します。
- 実行バックエンド: WASM (CPU) / WebGPU
- 可視化: クラスごとに色分けした矩形とラベル (日本語 / 英語)、塗りの濃さ調整、クラス単位の表示切り替え
- 結果一覧: 検出領域の表。表の行と画像上の矩形はマウスオーバーで相互にハイライトされます。
- フィルタ: スコア閾値、クラス間重複除去 (IoU 閾値指定)
- 出力: 検出結果の JSON、可視化画像の PNG
- 計測表示: モデル読み込み時間、前処理時間、推論時間、NMS 時間

## 使い方

```bash
npm install
npm run dev      # 開発サーバー (http://localhost:5173)
npm run build    # dist/ に静的ファイルを出力
npm run preview  # dist/ をローカル配信 (http://localhost:4173)
```

起動するとサンプル画像 (`public/samples/sample-page.jpg`) を読み込んで推論します。

## 推論処理

| 項目 | 内容 |
| --- | --- |
| モデル | `models/pp_doclayout_s.onnx` (PicoDet 系、約 4.9MB) |
| 入力 `image` | `float32 [1, 480, 480, 3]` (NHWC)。アスペクト比を保持せず 480×480 にリサイズし、ImageNet の平均・標準偏差で正規化した RGB |
| 入力 `scale_factor` | `float32 [1, 2]` = `[480 / 高さ, 480 / 幅]` |
| 出力 `boxes` | `float32 [1, 4789, 4]` = アンカーごとの `[x1, y1, x2, y2]`。座標は元画像のピクセル座標 |
| 出力 `scores` | `float32 [1, 23, 4789]` = クラスごと・アンカーごとのスコア |

推論は Web Worker 内で実行され、前処理も Worker 内の `OffscreenCanvas` で行います。
リサイズはブラウザの画像補間 (`imageSmoothingQuality = "high"`) を使うため、Paddle の bicubic リサイズとはスコアが 0.03 程度異なることがあります。

モデルは NMS の直前で出力を切っており、NMS は Worker 内の JavaScript (`src/nms.ts`) で行います。
NMS の条件は元の Paddle モデルと同じで、クラスごとに IoU 0.6 を超える重複を除去し (スコア 0.025 超、1 クラス最大 1000 件)、全クラスからスコア上位 100 件を残します。

その後、画面表示用に次の 2 つのフィルタを適用します。

1. スコア閾値未満の検出を除外します (既定 0.5)。
2. 「クラス間の重複を除去」が有効な場合、異なるクラスの矩形同士で IoU が閾値 (既定 0.8) を超えるとき、スコアの低い方を除外します。NMS はクラスごとのため、同一領域が `text` と `abstract` のように 2 つのラベルで残ることがあり、それを除外するための処理です。

### クラス一覧

`paragraph_title`, `image`, `text`, `number`, `abstract`, `content`, `figure_title`, `formula`, `table`, `table_title`, `reference`, `doc_title`, `footnote`, `header`, `algorithm`, `footer`, `seal`, `chart_title`, `chart`, `formula_number`, `header_image`, `footer_image`, `aside_text` の 23 クラスです。
並び順はモデルのクラス ID と一致しており、`src/labels.ts` で定義しています。

### JSON 出力形式

```json
{
  "model": "PP-DocLayout-S",
  "source": "sample-page.jpg",
  "page": null,
  "width": 1240,
  "height": 1754,
  "backend": "wasm",
  "settings": { "scoreThreshold": 0.5, "crossClassNms": true, "crossClassIou": 0.8 },
  "timings_ms": { "preprocessMs": 35.0, "inferenceMs": 110.2 },
  "detections": [
    { "label": "text", "label_ja": "テキスト", "class_id": 2, "score": 0.9221, "bbox": [83.8, 551.1, 599.2, 673.2] }
  ]
}
```

`page` は PDF の場合のみページ番号 (1 始まり) が入ります。
`detections` には画面に表示されている検出 (閾値・重複除去・クラス表示切り替えを適用した後) のみが含まれます。

## 配信時の注意

- WASM のマルチスレッド実行には `SharedArrayBuffer` が必要で、ページがクロスオリジン分離されている必要があります。
  - `vite dev` / `vite preview` では `vite.config.ts` で `Cross-Origin-Opener-Policy: same-origin` と `Cross-Origin-Embedder-Policy: require-corp` を付けています。
  - これらのヘッダーを付けられない静的ホスティング (GitHub Pages など) 向けに、`public/coi-serviceworker.js` ([coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker)) を読み込んでいます。初回アクセス時に Service Worker を登録してページを 1 回再読み込みし、以降は Service Worker がヘッダーを付与します。
  - Service Worker が使えない環境 (HTTP 配信、一部のプライベートブラウジングなど) ではシングルスレッドで動作します。実行環境欄に使用スレッド数が表示されます。
- WebGPU を選択してブラウザが非対応の場合はエラーを表示します。WASM への自動切り替えは行いません。
- `dist/assets/` の ONNX Runtime WASM バイナリは約 30MB (gzip 後 約 7MB) です。
- `vite.config.ts` で `base: "./"` としているため、任意のサブパスに配置できます。

## GitHub Pages へのデプロイ

`.github/workflows/deploy-pages.yml` が `main` ブランチへの push 時 (および手動実行時) にビルドし、`dist/` を GitHub Pages に公開します。
事前にリポジトリの Settings → Pages → Build and deployment → Source を「GitHub Actions」に設定してください。
公開 URL は `https://<owner>.github.io/<repository>/` です。

## モデルの変換

`models/pp_doclayout_s.onnx` は、Hugging Face 上の公式 Paddle 推論モデル (`inference.json` / `inference.pdiparams`) を paddle2onnx 2.1.0 で opset 14 の ONNX に変換し、`tools/prepare_web_model.py` で ONNX Runtime Web の WebGPU 実行向けに次の 3 点を変更したものです。

- NMS 以降のノードを削除し、NMS の入力 (`boxes` / `scores`) を出力にする。NMS 後のインデックス処理は WebGPU 実行時にスコアがすべて 0 になるため。
- 1 次元ベクトルを第 2 入力に取る `MatMul` (`[N, 8] × [8]`) を、`[N, 8] × [8, 1]` と `Reshape` に置き換える。WebGPU の `MatMul` が 1 次元の第 2 入力を受け付けず `shared dimension does not match` で失敗するため。
- 入力 `image` を NCHW `[1, 3, 480, 480]` から NHWC `[1, 480, 480, 3]` に変更し、直後に NCHW へ戻す `Transpose` を置く。WebGPU 実行時は Conv が NHWC で計算され、ONNX Runtime が先頭の Conv の前に NCHW→NHWC の `Transpose` を挿入するが、これと打ち消し合うため入力画像全体の並べ替えが発生しなくなる。

再生成する場合は Python 3.11 を用意して次を実行します。

```bash
./tools/convert_model.sh                     # .convert/ に作業ファイルを作成し、models/ に出力
.convert/venv/bin/python tools/verify_onnx.py .convert/model models/pp_doclayout_s.onnx public/samples/sample-page.jpg
```

`verify_onnx.py` は ONNX Runtime の出力に `src/nms.ts` と同じ NMS を NumPy で適用し、同一入力に対する Paddle Inference の最終出力と比較します。最大絶対誤差が 1e-3 を超えると失敗します。

## ディレクトリ構成

| パス | 内容 |
| --- | --- |
| `src/main.ts` | UI、入力処理、描画、エクスポート |
| `src/worker.ts` | ONNX Runtime Web による前処理と推論 (Web Worker) |
| `src/nms.ts` | クラスごとの NMS と上位 100 件の選択 |
| `src/postprocess.ts` | 表示用のスコア閾値とクラス間重複除去 |
| `src/pdf.ts` | pdf.js による PDF ページの描画 |
| `src/labels.ts` | クラス名、日本語名、表示色 |
| `models/` | ONNX モデル。ビルド時にファイル名へ内容のハッシュが付き、`dist/assets/` に出力される |
| `public/samples/` | サンプル画像 (`tools/sample_page.html` を描画したもの) |
| `public/coi-serviceworker.js` | COOP/COEP ヘッダーを付与する Service Worker |
| `.github/workflows/deploy-pages.yml` | GitHub Pages へのデプロイ |
| `tools/` | モデル変換・検証スクリプト、サンプルページの HTML |

## ライセンス

- PP-DocLayout-S モデル: Apache License 2.0 (PaddlePaddle)
- onnxruntime-web: MIT
- pdfjs-dist: Apache License 2.0
- coi-serviceworker: MIT (`public/coi-serviceworker.LICENSE.txt`)
- Vite: MIT / TypeScript: Apache License 2.0 (開発時のみ)
