from pathlib import Path
import cv2

# プロジェクトのルートディレクトリを取得する
# 获取项目根目录
ROOT_DIR = Path(__file__).resolve().parent.parent

# データセットのディレクトリを取得する
# 获取数据集目录
DATASET_DIR = ROOT_DIR / "datasets"

# 2つのデータセットのパスを定義する
# 定义两个数据集的路径
PLATE_V1 = DATASET_DIR / "plate_v1"
PLATE_V5 = DATASET_DIR / "plate_v5"

# クラスIDに対応するクラス名を定義する
# 定义类别ID对应的类别名称
class_names = {
    0: "Area",
    1: "Class Number",
    2: "Kana",
    3: "Plate Number"
}

# クラスごとの色をBGR形式で定義する
# 使用BGR格式定义各类别的颜色
colors = {
    0: (0, 255, 0),
    1: (255, 0, 0),
    2: (0, 0, 255),
    3: (0, 255, 255)
}



#-------------------------------------------------

# データセット内の画像枚数を集計する関数
# 统计数据集中图片数量的函数
def count_images(dataset_path):

    # 訓練用・検証用・テスト用のデータを順番に処理する
    # 依次处理训练集、验证集和测试集
    for split in ["train", "valid", "test"]:

        # 画像フォルダのパスを取得する
        # 获取图片文件夹路径
        image_dir = dataset_path / split / "images"

        # JPG形式の画像ファイルを取得する
        # 获取JPG格式的图片文件
        images = list(image_dir.glob("*.jpg"))

        # 画像の枚数を表示する
        # 显示图片数量
        print(f"{split}: {len(images)} 枚")

#-------------------------------------------------

# 画像とアノテーションファイルの対応を確認する関数
# 检查图片与标注文件是否对应的函数
def check_labels(dataset_path):

    for split in ["train", "valid", "test"]:

        # 画像とラベルのディレクトリを取得する
        # 获取图片和标注文件的目录
        image_dir = dataset_path / split / "images"
        label_dir = dataset_path / split / "labels"

        # 拡張子を除いたファイル名を集合として取得する
        # 获取去除扩展名后的文件名集合
        images = {p.stem for p in image_dir.glob("*.jpg")}
        labels = {p.stem for p in label_dir.glob("*.txt")}

        # 対応するラベルが存在しない画像を取得する
        # 找出缺少标注文件的图片
        missing_labels = images - labels

        # 対応する画像が存在しないラベルを取得する
        # 找出缺少对应图片的标注文件
        missing_images = labels - images

        # 確認結果を表示する
        # 显示检查结果
        print(f"\n[{split}]")
        print(f"画像数：{len(images)}")
        print(f"ラベル数：{len(labels)}")
        print(f"ラベルがない画像：{len(missing_labels)}")
        print(f"画像がないラベル：{len(missing_images)}")




#-------------------------------------------------

# YOLO形式の座標をピクセル座標に変換する関数
# 将YOLO格式的坐标转换为像素坐标的函数
def yolo_to_pixel(cx, cy, w, h, img_width, img_height):

    # 左上の座標を計算する
    # 计算左上角坐标
    x1 = int((cx - w / 2) * img_width)
    y1 = int((cy - h / 2) * img_height)

    # 右下の座標を計算する
    # 计算右下角坐标
    x2 = int((cx + w / 2) * img_width)
    y2 = int((cy + h / 2) * img_height)

    # 変換後の座標を返す
    # 返回转换后的坐标
    return x1, y1, x2, y2

#-------------------------------------------------

# アノテーション付きの画像を生成する関数
# 生成带有标注框图片的函数
def draw_annotations(image_path, label_path):

    # OpenCVを使用して画像を読み込む
    # 使用OpenCV读取图片
    image = cv2.imread(str(image_path))

    # 画像が正常に読み込まれたか確認する
    # 检查图片是否成功读取
    if image is None:
        raise ValueError("画像の読み込みに失敗しました")

    # 画像の高さ・幅・チャンネル数を取得する
    # 获取图片的高度、宽度和通道数
    height, width, channels = image.shape

    print("\n===== 画像情報 =====")
    print("ファイル名：", image_path.name)
    print("画像の幅：", width)
    print("画像の高さ：", height)
    print("チャンネル数：", channels)

    # 画像を表示する
    # 显示图片
    #cv2.imshow("Original Image", image)
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()

    #-------------------------------------------------


    # ラベルファイルの存在を確認する
    # 检查标注文件是否存在
    if not label_path.exists():
        raise FileNotFoundError("ラベルファイルが見つかりません")

    # ラベルファイルを読み込む
    # 读取标注文件
    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # アノテーションの内容を表示する
    # 显示标注内容
    print("\n===== アノテーション情報 =====")



    # アノテーションを1行ずつ処理する
    # 逐行处理标注数据
    for line in lines:

        # 空白文字で文字列を分割する
        # 使用空白字符分割字符串
        parts = line.strip().split()

        # クラスIDを整数に変換する
        # 将类别ID转换为整数
        class_id = int(parts[0])

        # 座標とサイズを浮動小数点数に変換する
        # 将坐标和尺寸转换为浮点数
        cx, cy, w, h = map(float, parts[1:])

        # YOLO形式の座標をピクセル座標に変換する
        # 将YOLO格式坐标转换为像素坐标
        x1, y1, x2, y2 = yolo_to_pixel(cx, cy, w, h, width, height)

        print(f"クラスID：{class_id}")
        print(f"左上座標：({x1}, {y1})")
        print(f"右下座標：({x2}, {y2})")

        # クラスIDに対応する色と名前を取得する
        # 获取类别ID对应的颜色和名称
        color = colors[class_id]
        class_name = class_names[class_id]

        # クラスごとに異なる色で矩形を描画する
        # 使用不同颜色绘制各类别的矩形框
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # 矩形の上部にクラス名を表示する
        # 在矩形框上方显示类别名称
        cv2.putText(
            image,
            class_name,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )
    # 描画後の画像を返す
    # 返回绘制完成的图片
    return image

# このファイルが直接実行された場合のみ処理を行う
# 仅在直接运行此文件时执行以下处理
if __name__ == "__main__":
    # パスの存在を確認する
    # 检查路径是否存在
    print("プロジェクトルート：", ROOT_DIR)
    print("V1 データセットの存在確認：", PLATE_V1.exists())
    print("V5 データセットの存在確認：", PLATE_V5.exists())

    # 各データセットの画像枚数を確認する
    # 检查各数据集的图片数量
    print("\n===== Plate V1 =====")
    count_images(PLATE_V1)

    print("\n===== Plate V5 =====")
    count_images(PLATE_V5)

    # 各データセットの整合性を確認する
    # 检查各数据集的一致性
    print("\n===== V1 ラベル確認 =====")
    check_labels(PLATE_V1)

    print("\n===== V5 ラベル確認 =====")
    check_labels(PLATE_V5)

    # 実際のアノテーションデータを使用してテストする
    # 使用实际标注数据进行测试
    result = yolo_to_pixel(
        0.39296875,
        0.22734375,
        0.28359375,
        0.29296875,
        640,
        640
    )

    print("変換後の座標：", result)

    # 訓練用画像のディレクトリを取得する
    # 获取训练集图片目录
    image_dir = PLATE_V1 / "train" / "images"

    # 最初の画像ファイルを取得する
    # 获取第一张图片文件
    image_path = next(image_dir.glob("*.jpg"))

    # アノテーションファイルのディレクトリを取得する
    # 获取标注文件目录
    label_dir = PLATE_V1 / "train" / "labels"

    # 画像と同じファイル名のラベルを取得する
    # 获取与图片同名的标注文件
    label_path = label_dir / (image_path.stem + ".txt")

    # アノテーションを描画する関数を呼び出す
    # 调用绘制标注框的函数
    image = draw_annotations(image_path, label_path)

    # アノテーション付きの画像を表示する
    # 显示带有标注框的图片
    cv2.imshow("Annotation Preview", image)

    # キー入力を待つ
    # 等待键盘输入
    cv2.waitKey(0)

    # すべてのウィンドウを閉じる
    # 关闭所有窗口
    cv2.destroyAllWindows()