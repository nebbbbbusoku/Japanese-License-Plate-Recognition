from pathlib import Path
from ultralytics import YOLO

# プロジェクトのルートディレクトリを取得する
# 获取项目根目录
ROOT_DIR = Path(__file__).resolve().parent.parent

# 学習済みの領域検出モデルを指定する
# 指定训练好的区域检测模型
MODEL_PATH = (
    ROOT_DIR / "results" / "yolov8n_region_50epochs"
    / "weights" / "best.pt"
)

# V1データセットの設定ファイルを指定する
# 指定V1数据集配置文件
DATA_YAML = ROOT_DIR / "datasets" / "plate_v1" / "data.yaml"


if __name__ == "__main__":

    # 学習済みモデルを読み込む
    # 加载训练好的模型
    model = YOLO(str(MODEL_PATH))

    # テストデータでモデルを評価する
    # 使用测试集评估模型
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        project=str(ROOT_DIR / "results"),
        name="region_evaluation"
    )

    # 評価結果を表示する
    # 显示评价结果
    print("\n===== テスト結果 =====")
    print(f"Precision：{metrics.box.mp:.4f}")
    print(f"Recall：{metrics.box.mr:.4f}")
    print(f"mAP50：{metrics.box.map50:.4f}")
    print(f"mAP50-95：{metrics.box.map:.4f}")