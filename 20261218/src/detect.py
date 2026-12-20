import argparse
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "results" / "yolov8n_50epochs" / "weights" / "best.pt"
SAMPLE_DIR = ROOT_DIR / "samples"
CROP_DIR = ROOT_DIR / "results" / "crops"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# 引数で指定した画像、またはフォルダ内の最初の画像を読み込む
# 读取命令行指定的图片，未指定时取目录中的第一张图片
def load_input(directory):
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", type=Path, help="入力画像のパス")
    path = parser.parse_args().image
    if path is None:
        paths = sorted(directory.glob("*"))
        path = next((p for p in paths if p.is_file() and
                     p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}), None)
    if path is None or not path.is_file():
        raise SystemExit(f"画像がありません。画像のパスを指定してください：{path or directory}")
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"画像を読み込めません：{path}")
    return path, image


# 2つの検出モデルで共通の座標変換と切り出し
# 两个检测模型共用坐标转换和裁剪逻辑
def crop_box(image, box):
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    return {
        "bbox": (x1, y1, x2, y2),
        "confidence": float(box.conf.item()),
        "image": image[y1:y2, x1:x2].copy(),
    }


# 画像をメモリ上で処理し、単独実行時のみ検出画像を保存する
# 在内存中处理图片，仅独立运行时保存检测图
def detect_plate(model, image, device=DEVICE, *, source_path=None):
    options = {}
    if source_path is not None:
        options = dict(save=True, project=str(ROOT_DIR / "results"), name="detection")
    result = model.predict(
        source=str(source_path) if source_path else image, imgsz=640,
        conf=0.25, device=device, verbose=False, **options
    )[0]
    if source_path and getattr(cv2, "currentUIFramework", lambda: "")():
        cv2.imshow("License Plate Detection", result.plot())
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return [crop_box(result.orig_img, box) for box in result.boxes]


def main():
    path, image = load_input(SAMPLE_DIR)
    plates = detect_plate(YOLO(str(MODEL_PATH)), image, source_path=path)
    print(f"検出数：{len(plates)}")
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    for i, plate in enumerate(plates):
        dest = CROP_DIR / f"{path.stem}_plate_{i}.jpg"
        if not cv2.imwrite(str(dest), plate["image"]):
            raise OSError(f"保存できません：{dest}")
        print(f"信頼度：{plate['confidence']:.2%}　保存先：{dest}")


if __name__ == "__main__":
    main()
