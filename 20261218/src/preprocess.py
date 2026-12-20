from pathlib import Path
import yaml
import shutil

# データセットのパスをインポートする
# 导入数据集路径
from check_dataset import PLATE_V5

# ポリゴン座標を矩形の座標に変換する関数
# 将多边形坐标转换为矩形框坐标的函数
def polygon_to_bbox(coords):

    # X座標とY座標をそれぞれ抽出する
    # 分别提取X坐标和Y坐标
    x_coords = coords[0::2]
    y_coords = coords[1::2]

    # 各座標の最小値と最大値を取得する
    # 获取各坐标的最小值和最大值
    x_min = min(x_coords)
    x_max = max(x_coords)

    y_min = min(y_coords)
    y_max = max(y_coords)

    # 矩形の中心座標を計算する
    # 计算矩形框的中心坐标
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2

    # 矩形の幅と高さを計算する
    # 计算矩形框的宽度和高度
    w = x_max - x_min
    h = y_max - y_min

    # YOLO形式の座標を返す
    # 返回YOLO格式的坐标
    return cx, cy, w, h

# YAMLファイルのパスを取得する
# 获取YAML文件路径
yaml_path = PLATE_V5 / "data.yaml"

# YAMLファイルを読み込む
# 读取YAML文件
with open(yaml_path, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

# クラス名の一覧を取得する
# 获取类别名称列表
class_names = data["names"]

# クラスの総数を取得する
# 获取类别总数
num_classes = data["nc"]

# ナンバープレートのクラスIDを取得する
# 获取车牌的类别ID
plate_id = class_names.index("NumberPLATE")

# 確認結果を表示する
# 显示检查结果
print(f"クラス総数：{num_classes}")
print(f"ナンバープレートのクラスID：{plate_id}")
print(f"クラス名：{class_names[plate_id]}")

# 1つのラベルファイルからナンバープレートの情報を抽出する関数
# 从单个标注文件中提取车牌信息的函数
def process_label_file(label_path, plate_id):

    # ラベルファイルを読み込む
    # 读取标注文件
    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # ナンバープレートの情報を格納するリスト
    # 创建用于存储车牌信息的列表
    plate_labels = []

    # アノテーションを1行ずつ処理する
    # 逐行处理标注数据
    for line in lines:

        # 空白文字で分割する
        # 使用空白字符分割
        parts = line.strip().split()

        # 空行をスキップする
        # 跳过空行
        if not parts:
            continue

        # クラスIDを取得する
        # 获取类别ID
        class_id = int(parts[0])

        # ナンバープレートのデータのみを抽出する
        # 只提取车牌类别的数据
        if class_id == plate_id:
            # アノテーション形式を判定する
            # 判断标注格式
            if len(parts) == 5:
                pass

            elif len(parts) >= 7 and len(parts) % 2 == 1:

                # 座標データを浮動小数点数に変換する
                # 将坐标数据转换为浮点数
                coords = list(map(float, parts[1:]))

                # ポリゴンを矩形に変換する
                # 将多边形转换为矩形框
                cx, cy, w, h = polygon_to_bbox(coords)

                # YOLO形式のデータを再構成する
                # 重新构建YOLO格式的数据
                parts = [parts[0], str(cx), str(cy), str(w), str(h)]

            else:
                print("不正なアノテーション形式")
                continue

            # クラスIDを0に変更する
            # 将类别ID修改为0
            parts[0] = "0"

            # 変更後のデータをリストに追加する
            # 将修改后的数据添加到列表
            plate_labels.append(parts)

                # 処理後のラベルデータを返す
    # 返回处理后的标注数据
    return plate_labels

# 処理後のデータセットの保存先を定義する
# 定义处理后数据集的保存路径
OUTPUT_DIR = PLATE_V5.parent / "plate_detection"

# 各データセットを順番に処理する
# 依次处理各数据集
for split in ["train", "valid", "test"]:

    label_dir = PLATE_V5 / split / "labels"
    # 元画像のディレクトリを取得する
    # 获取原始图片目录
    image_dir = PLATE_V5 / split / "images"

    # 出力先のディレクトリを定義する
    # 定义输出目录
    output_image_dir = OUTPUT_DIR / split / "images"
    output_label_dir = OUTPUT_DIR / split / "labels"

    # ディレクトリが存在しない場合は作成する
    # 如果目录不存在则创建
    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)

    # 統計用の変数を初期化する
    # 初始化统计变量
    total_files = 0
    valid_files = 0
    total_plates = 0

    # すべてのラベルファイルを処理する
    # 处理所有标注文件
    for label_path in sorted(label_dir.glob("*.txt")):

        total_files += 1

        plate_labels = process_label_file(label_path, plate_id)

        # ナンバープレートが存在する場合
        # 如果存在车牌标注
        if plate_labels:
            valid_files += 1
            total_plates += len(plate_labels)

            # ラベルに対応する元画像のパスを取得する
            # 获取标注文件对应的原始图片路径
            image_path = image_dir / (label_path.stem + ".jpg")

            # コピー先の画像パスを取得する
            # 获取图片复制的目标路径
            output_image_path = output_image_dir / image_path.name

            # 元画像を新しいデータセットにコピーする
            # 将原始图片复制到新数据集
            shutil.copy2(image_path, output_image_path)

            # 出力先のラベルファイルのパスを取得する
            # 获取输出标注文件的路径
            output_label_path = output_label_dir / label_path.name

            # 処理後のアノテーションを保存する
            # 保存处理后的标注数据
            with open(output_label_path, "w", encoding="utf-8") as f:

                for label in plate_labels:

                    # リストを空白区切りの文字列に変換する
                    # 将列表转换为空格分隔的字符串
                    line = " ".join(label)

                    # ファイルに1行ずつ書き込む
                    # 逐行写入文件
                    f.write(line + "\n")

    # 集計結果を表示する
    # 显示统计结果
    print(f"\n===== {split} =====")
    print(f"総ファイル数：{total_files}")
    print(f"有効ファイル数：{valid_files}")
    print(f"除外ファイル数：{total_files - valid_files}")
    print(f"ナンバープレート総数：{total_plates}")