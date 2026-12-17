import cv2
import random
import yaml

# 既存の関数と変数をインポートする
# 导入已有的函数和变量
from check_dataset import DATASET_DIR, yolo_to_pixel

# 前処理後のデータセットのパスを取得する
# 获取预处理后的数据集路径
DATA_DIR = DATASET_DIR / "plate_detection"

# YAMLファイルを読み込む
# 读取YAML配置文件
with open(DATA_DIR / "data.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

# データセットの設定を確認する
# 检查数据集的配置
print("クラス数：", data["nc"])
print("クラス名：", data["names"])

# 各データセットのパスを確認する
# 检查各数据集的路径
for split in ["train", "val", "test"]:

    image_dir = DATA_DIR / data[split]

    print(f"{split}：{image_dir.exists()}")

# 乱数シードを固定する
# 固定随机种子
SEED = 16
rng = random.Random(SEED)

# 訓練用画像とラベルのパスを取得する
# 获取训练集图片和标注路径
image_dir = DATA_DIR / data["train"]
label_dir = image_dir.parent / "labels"

# 画像をランダムに5枚抽出する
# 随机抽取5张图片
image_paths = sorted(image_dir.glob("*.jpg"))
sample_images = rng.sample(image_paths, 5)

# 画像を1枚ずつ処理する
# 逐张处理图片
for image_path in sample_images:

    # 画像を読み込む
    # 读取图片
    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]

    # 対応するラベルファイルを取得する
    # 获取对应的标注文件
    label_path = label_dir / (image_path.stem + ".txt")

    with open(label_path, "r", encoding="utf-8") as f:

        for line in f:

            # アノテーションを読み込む
            # 读取标注数据
            parts = line.strip().split()
            class_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])

            # ピクセル座標に変換する
            # 转换为像素坐标
            x1, y1, x2, y2 = yolo_to_pixel(
                cx, cy, w, h, width, height
            )

            # クラス名を取得する
            # 获取类别名称
            class_name = data["names"][class_id]

            # ナンバープレートの矩形を描画する
            # 绘制车牌矩形框
            cv2.rectangle(
                image, (x1, y1), (x2, y2), (0, 255, 0), 2
            )

            # クラス名を表示する
            # 显示类别名称
            cv2.putText(
                image,
                class_name,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # 結果を表示する
    # 显示结果
    cv2.imshow("Detection Dataset Preview", image)
    cv2.waitKey(0)

cv2.destroyAllWindows()
