from pathlib import Path
import numpy as np
import cv2

from pipeline import PlateRecognitionSystem


# 指定フォルダ内の画像ファイルを取得する
# 获取指定文件夹内的图片文件
def get_image_paths(folder_path):

    folder_path = Path(folder_path)

    # 対応する画像形式を定義する
    # 定义支持的图片格式
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # サブフォルダを含めて画像を検索する
    # 包含子文件夹在内搜索图片
    image_paths = sorted([
        path for path in folder_path.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    ])

    return image_paths

# 複数の画像を順番に処理する
# 按顺序批量处理图片
def process_images(image_paths, system, *, rectify=False, weighted=False):

    for image_path in image_paths:

        # アップロードされた画像とローカル画像の両方に対応する
        # 同时支持上传图片和本地图片
        if hasattr(image_path, "getvalue"):
            image_bytes = np.frombuffer(
                image_path.getvalue(),
                dtype=np.uint8
            )
            image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        else:
            image = cv2.imread(str(image_path))

        if image is None:
            yield image_path, None
            continue

        # パイプラインを実行する
        # 调用完整识别流程
        results = system.run(image, rectify=rectify, weighted=weighted)

        # 画像ごとに認識結果を返す
        # 每处理一张图片就返回一次识别结果
        yield image_path, results

if __name__ == "__main__":

    # プロジェクトのルートディレクトリを取得する
    # 获取项目根目录
    ROOT_DIR = Path(__file__).resolve().parent.parent

    # 外部データセットを指定する
    # 指定外部数据集
    folder_path = ROOT_DIR / "datasets" / "plate_external"

    image_paths = get_image_paths(folder_path)

    print("画像総数：", len(image_paths))

    # 認識システムを初期化する
    # 初始化识别系统
    system = PlateRecognitionSystem()

    # 最初の3枚で動作を確認する
    # 使用前3张图片测试运行
    for image_path, results in process_images(image_paths[:3], system):

        print("\n===== 認識結果 =====")
        print("画像名：", image_path.name)

        if results is None:
            print("画像を読み込めませんでした。")
            continue

        print("検出数：", len(results))

        for plate in results:
            print("認識結果：", plate["fields"])
            print("確認項目：", plate["review_items"])