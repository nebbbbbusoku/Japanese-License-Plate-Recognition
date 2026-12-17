import torch
from ultralytics import YOLO
from pathlib import Path

# プロジェクトのルートディレクトリを取得する
# 获取项目根目录
ROOT_DIR = Path(__file__).resolve().parent.parent

# データセットの設定ファイルを指定する
# 指定数据集配置文件
DATA_YAML = ROOT_DIR / "datasets" / "plate_detection" / "data.yaml"

if __name__ == "__main__":
    # GPUの利用可能性を確認する
    # 检查GPU是否可用
    print("CUDA利用可能：", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU名：", torch.cuda.get_device_name(0))

    # 学習済みモデルを読み込む
    # 加载预训练模型
    model = YOLO("yolov8n.pt")

    # モデルの情報を表示する
    # 显示模型信息
    model.info()

    # モデルの学習を開始する
    # 开始模型训练
    results = model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        seed=16,
        project=str(ROOT_DIR / "results"),
        name="yolov8n_50epochs"
    )