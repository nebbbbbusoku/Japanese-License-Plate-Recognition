import cv2
import easyocr

if __package__:
    from .detect import DEVICE, ROOT_DIR
    from .detect_region import REGION_DIR
    from .review import (CLASS_CHARS, KANA, NAMES, area_characters, load_areas,
                         print_review, review_results)
else:
    from detect import DEVICE, ROOT_DIR
    from detect_region import REGION_DIR
    from review import (CLASS_CHARS, KANA, NAMES, area_characters, load_areas,
                        print_review, review_results)


def enlarge(image):
    return cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)


# 両方式で同じ前処理を使用する。中間画像の保存は任意
# 两种方案共用分区预处理，可选保存中间图片
DEFAULTS = {"area": "binary", "class_num": "gray", "kana": "clahe", "plate_num": "clahe"}


def prepare_region(region, image, output_dir=None, *, method=None):
    gray = cv2.cvtColor(enlarge(image), cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_dir / f"{region}.png"), enhanced)
    if method is None:
        method = DEFAULTS[region]
    if method == "binary":
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed = cv2.copyMakeBorder(binary, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
        if output_dir is not None:
            cv2.imwrite(str(output_dir / "area_binary.png"), processed)
        return processed
    if method == "gray":
        return gray
    if method == "clahe":
        return enhanced
    raise ValueError(f"不明な領域です：{region}")


def recognize_text(reader, region, image, area_chars, *, template=False, output_dir=None, method=None):
    # 項目ごとの文字種を制限する
    # 按区域限制可识别的字符
    allowed = {"area": area_chars, "class_num": CLASS_CHARS,
               "kana": KANA, "plate_num": "0123456789-・"}
    processed = prepare_region(region, image, output_dir, method=method)
    results = reader.recognize(processed, allowlist=allowed[region])
    if not results or (template and len(results) != 1):
        return "", 0.0
    _, text, score = results[0]
    if template:
        import unicodedata
        text = unicodedata.normalize("NFKC", text)
    return text.strip(), float(score)


# 各領域を独立して認識し、未検出の項目は照合時に報告する
# 逐区域识别，缺失的字段交给核查模块报告
def recognize_regions(reader, regions, chars, *, template=False, output_dir=None):
    return {
        key: recognize_text(reader, key, regions[key]["image"], chars,
                            template=template, output_dir=output_dir)
        for key in NAMES if key in regions
    }


def main():
    areas = load_areas()
    reader = easyocr.Reader(["ja", "en"], gpu=DEVICE == "cuda")
    regions = {}
    for key in NAMES:
        path = REGION_DIR / f"{key}.png"
        if path.is_file():
            image = cv2.imread(str(path))
            if image is not None:
                regions[key] = {"image": image}
    ocr = recognize_regions(reader, regions, area_characters(areas),
                            output_dir=ROOT_DIR / "results" / "enhanced_regions")
    for key, (text, score) in ocr.items():
        print(f"\n===== {key} =====\n認識文字：{text}\n信頼度：{score:.2%}")

    def retry(chars):
        return recognize_text(reader, "area", regions["area"]["image"], chars)

    print_review(review_results(ocr, areas, retry))


if __name__ == "__main__":
    main()


def predict(reader, regions, chars):
    return {k: {m: recognize_text(reader, k, region["image"], chars, method=m)
                for m in ("gray", "clahe", "binary")} for k, region in regions.items()}
