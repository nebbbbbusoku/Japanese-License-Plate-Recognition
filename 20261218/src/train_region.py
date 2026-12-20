from pathlib import Path
from ultralytics import YOLO
import torch
import yaml

# プロジェクトのルートディレクトリを取得する
# 获取项目根目录
ROOT_DIR = Path(__file__).resolve().parent.parent

# V1データセットのパスを指定する
# 指定V1数据集路径
DATA_DIR = ROOT_DIR / "datasets" / "plate_v1"

# YAMLファイルのパスを指定する
# 指定YAML文件路径
DATA_YAML = DATA_DIR / "data.yaml"


if __name__ == "__main__":

    # データセットの設定を読み込む
    # 读取数据集配置
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # クラス情報を確認する
    # 检查类别信息
    print("クラス数：", data["nc"])
    print("クラス名：", data["names"])

    # データセットの構成を確認する
    # 检查数据集结构
    for split in ["train", "valid", "test"]:

        image_dir = DATA_DIR / split / "images"
        images = list(image_dir.glob("*.jpg"))

        print(f"{split}：{len(images)} 枚")

    # GPUの利用可能性を確認する
    # 检查GPU是否可用
    print("CUDA利用可能：", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU名：", torch.cuda.get_device_name(0))

    # 学習済みモデルを読み込む
    # 加载预训练模型
    model = YOLO("yolov8n.pt")

    # ナンバープレート内の領域検出モデルを学習する
    # 训练车牌内部区域检测模型
    results = model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        seed=16,
        fliplr=0.0,
        project=str(ROOT_DIR / "results"),
        name="yolov8n_region_50epochs"
    )