import random
import cv2

# check_datasetから必要な変数と関数をインポートする
# 从check_dataset导入需要的变量和函数
from check_dataset import PLATE_V1, draw_annotations

# 訓練用画像とラベルのディレクトリを取得する
# 获取训练集图片和标注文件的目录
image_dir = PLATE_V1 / "train" / "images"
label_dir = PLATE_V1 / "train" / "labels"

# すべてのJPG画像をリストとして取得する
# 获取所有JPG图片并转换为列表
image_paths = list(image_dir.glob("*.jpg"))

# 画像の総数を表示する
# 显示图片总数
print(f"画像の総数：{len(image_paths)} 枚")

# 重複しないように5枚の画像をランダムに抽出する
# 随机抽取5张不重复的图片
# 再現性を確保するために乱数シードを固定する
# 固定随机种子以确保实验可复现
SEED = 16

# 独立した乱数生成器を作成する
# 创建独立的随机数生成器
rng = random.Random(SEED)

# 画像をランダムに5枚抽出する
# 随机抽取5张图片
sample_images = rng.sample(image_paths, 5)

# 抽出した画像を1枚ずつ処理する
# 逐张处理随机抽取的图片
for image_path in sample_images:

    # 対応するラベルファイルのパスを取得する
    # 获取对应标注文件的路径
    label_path = label_dir / (image_path.stem + ".txt")

    # インポートした関数を使用してアノテーションを描画する
    # 使用导入的函数绘制标注框
    image = draw_annotations(image_path, label_path)

    # アノテーション付きの画像を表示する
    # 显示带有标注框的图片
    cv2.imshow("Random Preview", image)

    # キー入力を待つ
    # 等待键盘输入
    cv2.waitKey(0)

# すべてのウィンドウを閉じる
# 关闭所有窗口
cv2.destroyAllWindows()