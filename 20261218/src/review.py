import json
import re
from pathlib import Path

AREA_JSON = Path(__file__).resolve().parents[1] / "config" / "area_names.json"
NAMES = {"area": "地域名", "class_num": "分類番号", "kana": "ひらがな", "plate_num": "一連指定番号"}
# 暫定的な確認基準。実際の評価データに合わせて調整する
# 暂定的人工核查阈值，后续根据实际评估数据调整
REVIEW_THRESHOLD = 0.50
CLASS_CHARS = "0123456789ACFHKLMPXY"
KANA = "あいうえかきくけこさすせそたちつてとなにぬねのはひふほまみむめもやゆよらりるれろわを"
PATTERNS = {
    "class_num": rf"(?:[0-9]{{2}}|[0-9][{CLASS_CHARS}]{{2}})",
    "kana": rf"[{KANA}]",
    "plate_num": r"(?:[1-9][0-9]-?[0-9]{2}|・[1-9][0-9]{2}|・・[1-9][0-9]|・・・[1-9])",
}


# レーベンシュタイン距離を計算する関数
# 计算编辑距离的函数
def levenshtein_distance(s1, s2):

    m = len(s1)
    n = len(s2)

    # 動的計画法のテーブルを初期化する
    # 初始化动态规划表
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # 初期値を設定する
    # 设置初始值
    for i in range(m + 1):
        dp[i][0] = i

    for j in range(n + 1):
        dp[0][j] = j

    # 編集距離を計算する
    # 计算编辑距离
    for i in range(1, m + 1):
        for j in range(1, n + 1):

            cost = 0 if s1[i - 1] == s2[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[m][n]

# 地名辞書から最も近い候補を検索する関数
# 从地名库中寻找最接近的候选地名
def find_area_candidates(text, area_names):

    # 各地名との編集距離を格納する
    # 存储与各个地名之间的编辑距离
    distances = {}

    for name in area_names:
        distance = levenshtein_distance(text, name)
        distances[name] = distance

    # 最小の編集距離を取得する
    # 获取最小编辑距离
    min_distance = min(distances.values())

    # 最小距離を持つ候補を抽出する
    # 提取所有具有最小编辑距离的候选地名
    candidates = []

    for name, distance in distances.items():
        if distance == min_distance:
            candidates.append(name)

    return candidates, min_distance


def load_areas(path=AREA_JSON):
    with path.open(encoding="utf-8-sig") as f:
        areas = [name for group in json.load(f).values() for name in group]
    if not areas:
        raise ValueError("地名辞書が空です。")
    return areas


def area_characters(names):
    return "".join(sorted(set("".join(names))))


# OCRの結果を照合する。候補が複数でも先頭の地名を自動採用しない
# 核查 OCR 结果，并列候选不按字典顺序自动选取
def review_results(ocr, areas, retry_area=None, *, template=False, raw_results=()):
    fields, review = {}, {}
    candidates, distance, retry = [], None, None
    for key in NAMES:
        if key not in ocr:
            review[key] = "画像が小さすぎます" if template else "領域が見つかりません"
            continue
        text, score = ocr[key]
        if not text.strip():
            review[key] = "文字を認識できませんでした"
            if key == "area":
                for _, raw, _ in raw_results:
                    match = re.search(r"[一-龯々ヶぁ-ん]{1,4}", raw)
                    if match:
                        candidates, distance = find_area_candidates(match.group(), areas)
                        break
            continue

        if key == "area":
            candidates, distance = find_area_candidates(text, areas)
            if retry_area is not None and (not template or distance):
                retry = retry_area(area_characters(candidates))
            if template and distance:
                review[key] = "地名辞書と完全一致しません"
                continue
            if not template and retry is not None:
                if retry[0] not in candidates:
                    review[key] = "地名を特定できませんでした"
                    continue
                text = retry[0]
            elif distance:
                review[key] = "地名を特定できませんでした"
                continue

        # ひらがなと一連指定番号の書式は両方式で確認する
        # 两种方案均校验假名和车牌号码格式
        check_format = key in ("kana", "plate_num") or (template and key == "class_num")
        if check_format and not re.fullmatch(PATTERNS[key], text):
            review[key] = "書式が一致しません"
            continue

        # 50%の閾値と番号の表示変換は固定テンプレート方式に維持する
        # 保留固定模板方案原有的 50% 阈值和号码显示转换
        if template:
            if key == "plate_num" and text.isascii() and text.isdigit():
                text = text[:2] + "-" + text[2:]
            if score < REVIEW_THRESHOLD:
                review[key] = f"信頼度が低い（参考値：{text}）"
                continue
        fields[key] = text
    return {"fields": fields, "review_items": review, "candidates": candidates,
            "distance": distance, "retry": retry}


# 単独実行とパイプラインで同じ確認結果を表示する
# 独立运行和流水线共用同一份核查报告
def print_review(report):
    if report["distance"] is not None:
        print(f"最小編集距離：{report['distance']}")
        print(f"地名候補：{report['candidates']}")
    if report["retry"] is not None:
        text, score = report["retry"]
        print(f"再認識結果：{text or '未認識'}　再認識信頼度：{score:.2%}")
    print("\n===== 最終確認 =====")
    for key, name in NAMES.items():
        print(f"{name}：{report['fields'].get(key, '要確認')}")
    if report["review_items"]:
        print("人による確認が必要です。")
        for key, reason in report["review_items"].items():
            print(f"確認項目：{key}（{reason}）")
    else:
        print("認識が完了しました。")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("area", nargs="?", help="照合する地名")
    query = parser.parse_args().area
    areas = load_areas()
    print(f"地名総数：{len(areas)}")
    if query:
        matches, distance = find_area_candidates(query, areas)
        print(f"最小編集距離：{distance}　地名候補：{matches}")
