import cv2
from ultralytics import YOLO

if __package__:
    from .detect import CROP_DIR, DEVICE, ROOT_DIR, crop_box, load_input
else:
    from detect import CROP_DIR, DEVICE, ROOT_DIR, crop_box, load_input

MODEL_PATH = ROOT_DIR / "results" / "yolov8n_region_50epochs" / "weights" / "best.pt"
REGION_DIR = ROOT_DIR / "results" / "regions"


# 同一クラスでは最も信頼度が高い領域を残す
# 同类候选框保留置信度最高的区域
def detect_regions(model, plate_image, device=DEVICE, *, conf=0.10, source_path=None):
    options = {}
    if source_path is not None:
        options = dict(save=True, project=str(ROOT_DIR / "results"), name="region_detection",
                       show_labels=False, show_conf=False, line_width=1)
    result = model.predict(
        source=str(source_path) if source_path else plate_image, imgsz=640,
        conf=conf, device=device, verbose=False, **options
    )[0]
    regions = {}
    for box in result.boxes:
        name = model.names[int(box.cls.item())]
        if name not in regions or box.conf.item() > regions[name]["confidence"]:
            regions[name] = crop_box(result.orig_img, box)
    return regions


def main():
    path, image = load_input(CROP_DIR)
    # 単独実行では従来の閾値を維持する
    # 独立运行时保留原来的阈值
    regions = detect_regions(YOLO(str(MODEL_PATH)), image, conf=0.25, source_path=path)
    REGION_DIR.mkdir(parents=True, exist_ok=True)
    print("\n===== 領域検出結果 =====")
    for name, item in regions.items():
        dest = REGION_DIR / f"{name}.png"
        if not cv2.imwrite(str(dest), item["image"]):
            raise OSError(f"保存できません：{dest}")
        print(f"クラス名：{name}　信頼度：{item['confidence']:.2%}　保存先：{dest}")
    if not regions:
        print("文字領域が検出されませんでした。")


if __name__ == "__main__":
    main()
