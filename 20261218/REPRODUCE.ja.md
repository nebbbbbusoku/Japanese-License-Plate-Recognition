# 実行環境と再現手順

## 確認済みの環境

Windows、Python 3.11.15、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、CUDA 12.8、NVIDIA GeForce RTX 5070。
依存関係は requirements.txt に固定している。EasyOCR 1.7.2、Streamlit 1.68.0、pandas 3.1.2 を含む。

## 環境の作成

Anaconda Prompt を開き、プロジェクトのルートに移動して実行する。
保存場所は変更できる。以下のパスは現在の例である。

```bat
conda env create -f environment.yml
conda activate jp_plate
python -m pip check
python -B src/check_environment.py
python -m streamlit run src/app.py --server.address 127.0.0.1
```

既に同名環境がある場合は、検証用に別名で作成できる。

```bat
conda env create -f environment.yml -n jp_plate_repro
conda activate jp_plate_repro
```

Conda が使えない PowerShell では Anaconda Prompt を使用する。既存環境での起動例は次のとおり。

```powershell
.\start.ps1 -Python 'C:\Users\l4423\miniconda3\envs\jp_plate\python.exe'
```

起動先は http://localhost:8501/ 。画像フォルダは train/images を選ぶと、ラベルファイルの形式エラー表示を避けられる。

## 必要なファイル

- src/ にアプリと各処理モジュールを配置する。
- config/area_names.json を含める。
- results/yolov8n_50epochs/weights/best.pt を含める。
- results/yolov8n_region_50epochs/weights/best.pt を含める。
- 推論デモは学習データセットなしで実行できる。画像は画面から選択する。
- EasyOCR は初回にモデルを取得するため通信が必要。オフラインで利用する場合は craft_mlt_25k.pth と japanese_g2.pth を実行ユーザーの ~/.EasyOCR/model/ に用意する。
- assets_manifest.json は確認時のモデルと辞書の SHA-256 を記録している。
- GPU 実行には対応する NVIDIA ドライバーが必要。アプリの推論は CUDA が利用できない場合 CPU を選択する。train.py と test.py は現在 GPU を指定している。

## ディレクトリの役割

| 場所 | 内容 |
|---|---|
| src/app.py | Streamlit 画面 |
| src/batch.py | フォルダ内の画像を順次処理 |
| src/pipeline.py | モデルを一度読み込み、各処理を呼び出す |
| src/detect.py、detect_region.py | プレートと内部領域の検出 |
| src/recognize_region.py、review.py | OCR、地名照合、確認項目の生成 |
| src/preprocess.py | V5 からプレート検出用データを生成 |
| src/train*.py、test*.py | 検出モデルの学習と評価 |
| config/ | 地名辞書 |
| datasets/plate_v1 | 領域検出用の元データ |
| datasets/plate_v5 | プレート抽出用の元データ |
| datasets/plate_detection | 前処理済みのプレート検出用データ |
| datasets/plate_external | 学習に使用しない外部画像 |
| results/ | 学習モデル、評価結果、中間画像 |
| samples/ | 単独スクリプト用の入力画像 |
| models/、notebooks/ | 現在は予約ディレクトリ |

既存コードの参照を維持するため、モデルやデータは移動していない。yolo26n.pt は現在の YOLOv8 推論経路では使用しない。

## 動作確認

```bat
python -B src/check_environment.py --image datasets/plate_v5/test/images/jp00004.jpg
```

依存関係、モデルと辞書の存在、チェックサム、CUDA 状態を確認し、指定画像でパイプラインを実行する。
学習の再実行は、データセットの同じ版と分割、yolov8n.pt、各 train スクリプトを使用する。外部データは学習に追加しない。
Roboflow の元 YAML にある相対パスは環境によって解決先が変わるため、再学習時は data.yaml の train/val/test が実際の各 images ディレクトリを指すことを確認する。

## 留意点

requirements.txt は現在動作している環境の完全な記録であり、opencv-python と opencv-python-headless が共存している。現在の cv2 は 5.1.0。GUI を使う旧プレビューは headless 環境では動作しないことがある。Streamlit の表示はこの GUI に依存しない。
OCR の誤認識は残る。書式と辞書の照合通過は正解を保証しない。画面の結果保存は現在のセッション内であり、ブラウザーの再読み込みやサーバー再起動後の永続保存ではない。必要な結果は CSV で保存する。
機種やライブラリの実行条件によって信頼度が変わる場合がある。

## 今回の確認結果

- 新しい Python 3.11.15 の隔離環境に requirements.txt から実際にインストールした。
- pip check は依存関係の不整合を検出しなかった。
- 同じ PC の新環境で CUDA を利用し、jp00004.jpg の検出、領域 OCR、目視確認を実行できた。
- Streamlit AppTest で app.py の初期画面を実行し、例外がないことを確認した。
- 別の PC への導入、Conda 自体による新環境作成、CPU 推論、50 epoch の再学習は今回の検証に含めていない。
