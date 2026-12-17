import cv2
import easyocr
from ultralytics import YOLO

if __package__:
    from . import detect, detect_region, recognize_region, review
else:
    import detect, detect_region, recognize_region, review


class PlateRecognitionSystem:
    # モデルと地名辞書を一度だけ読み込む
    # 模型和地名库只加载一次
    def __init__(self):
        self.device = detect.DEVICE
        self.area_names = review.load_areas()
        self.area_chars = review.area_characters(self.area_names)
        self.plate_model = YOLO(str(detect.MODEL_PATH))
        self.region_model = YOLO(str(detect_region.MODEL_PATH))
        self.reader = easyocr.Reader(["ja", "en"], gpu=self.device == "cuda")

    def detect_plate(self, image):
        return detect.detect_plate(self.plate_model, image, self.device)

    def detect_regions(self, plate_image):
        return detect_region.detect_regions(self.region_model, plate_image, self.device)

    def recognize_text(self, region, image):
        return recognize_region.recognize_text(self.reader, region, image, self.area_chars)

    # プレートごとに検出、文字認識、照合を行い、画像ファイルを介さずに結果を返す
    # 逐张车牌调用检测、识别和核查模块，直接在内存中传递结果
    def run(self, image):
        results = []
        for plate in self.detect_plate(image):
            regions = self.detect_regions(plate["image"])
            ocr = recognize_region.recognize_regions(self.reader, regions, self.area_chars)

            def retry(chars):
                return recognize_region.recognize_text(
                    self.reader, "area", regions["area"]["image"], chars
                )

            report = review.review_results(ocr, self.area_names, retry)
            results.append({**plate, "regions": regions, "ocr": ocr, **report})
        return results


def main():
    _, image = detect.load_input(detect.SAMPLE_DIR)
    print("\n===== システム初期確認 =====")
    print("車牌検出モデル：", detect.MODEL_PATH.is_file())
    print("領域検出モデル：", detect_region.MODEL_PATH.is_file())
    print("地名辞書：", review.AREA_JSON.is_file())
    print("実行デバイス：", detect.DEVICE)
    system = PlateRecognitionSystem()
    print("地名総数：", len(system.area_names))
    results = system.run(image)
    print(f"\n===== ナンバープレート検出結果 =====\n検出数：{len(results)}")
    for i, plate in enumerate(results):
        print(f"座標：{plate['bbox']}")
        print(f"信頼度：{plate['confidence']:.2%}")
        print(f"画像サイズ：{plate['image'].shape}")
        print("\n===== 領域検出結果 =====")
        preview = detect.ROOT_DIR / "results" / "pipeline_preview"
        if len(results) > 1:
            preview /= f"plate_{i}"
        preview.mkdir(parents=True, exist_ok=True)
        for name in review.NAMES:
            info = plate["regions"].get(name)
            if info is None:
                print(f"領域名：{name}（未検出）")
                continue
            print(f"領域名：{name}")
            print(f"信頼度：{info['confidence']:.2%}")
            print(f"画像サイズ：{info['image'].shape}")
            cv2.imwrite(str(preview / f"{name}.png"), recognize_region.enlarge(info["image"]))
            text, score = plate["ocr"][name]
            print(f"認識文字：{text}\nOCR信頼度：{score:.2%}")
        review.print_review(plate)


if __name__ == "__main__":
    main()

