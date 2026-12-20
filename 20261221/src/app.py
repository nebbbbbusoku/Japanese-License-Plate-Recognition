import streamlit as st
from pipeline import PlateRecognitionSystem
from batch import process_images
from perspective import preview_stages
import pandas as pd

# ページの基本設定
# 页面基本设置
st.set_page_config(
    page_title="日本ナンバープレート認識システム",
    page_icon="🚗",
    layout="wide"
)

# タイトルを表示する
# 显示标题
st.title("🚗 日本ナンバープレート認識システム")
st.caption("YOLOv8 + EasyOCR によるナンバープレートの自動認識")

# 認識モデルをキャッシュする
# 缓存识别模型
@st.cache_resource
def load_system():
    return PlateRecognitionSystem()

# 画像フォルダをアップロードする
# 上传图片文件夹
uploaded_files = st.file_uploader(
    "画像フォルダを選択してください",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    accept_multiple_files="directory"
)

# アップロードされた画像の総数を表示する
# 显示上传的图片总数
if uploaded_files:
    st.success(f"画像総数：{len(uploaded_files)} 枚")

# 認識開始ボタン
# 开始识别按钮
if uploaded_files:

    rectify = st.checkbox("透視補正後にグレースケールで認識（横縦比 2:1）", value=True)
    weighted = st.checkbox("領域別の重み付き投票", value=True,
                           help="検証用画像での正解率を使い、各領域で3種類のOCR結果を比較します。")
    if st.button("認識開始", type="primary"):

        # モデルを読み込む
        # 加载模型
        with st.spinner("モデルを読み込んでいます..."):
            system = load_system()

        # 進捗と結果の表示領域を作成する
        # 创建进度条和结果展示区域
        progress = st.progress(0)
        status = st.empty()
        table = st.empty()
        rows = []

        # 画像ごとの認識結果を保持する
        # 保存每张图片的识别结果
        details = []

        # アップロードされた画像を順番に処理する
        # 依次处理上传的图片
        for index, (file, results) in enumerate(
            process_images(uploaded_files, system, rectify=rectify, weighted=weighted),
            start=1
        ):
            
            details.append({
                "file": file,
                "results": results
            })
            
            if results is None:
                rows.append({
                    "画像名": file.name,
                    "状態": "読込失敗"
                })
            elif not results:
                rows.append({
                    "画像名": file.name,
                    "状態": "車牌未検出"
                })
            else:
                for number, plate in enumerate(results, start=1):
                    ocr = plate["ocr"]
                    rows.append({
                        "画像名": file.name,
                        "車牌": number,
                        "認識方式": "重み付き投票" if weighted else "通常",
                        "地域名": ocr.get("area", ("", 0))[0],
                        "分類番号": ocr.get("class_num", ("", 0))[0],
                        "ひらがな": ocr.get("kana", ("", 0))[0],
                        "一連指定番号": ocr.get("plate_num", ("", 0))[0],
                        "状態": (
                            "要確認" if plate["review_items"]
                            else "自動照合通過"
                        ),
                        "確認理由": " / ".join(
                            f"{key}：{reason}"
                            for key, reason in plate["review_items"].items()
                        )
                    })

            # 画像ごとに画面を更新する
            # 每处理一张图片就更新页面
            progress.progress(index / len(uploaded_files))
            status.write(f"処理済み：{index} / {len(uploaded_files)}")
            table.dataframe(rows, hide_index=True)

        # 画面の再実行後も結果を保持する
        # 页面重新运行后仍保留结果
        st.session_state["batch_details"] = details
        st.session_state["batch_rows"] = rows

        # 処理中の一覧を消し、保存済みの一覧に表示を引き継ぐ
        # 清除处理时的临时表格，改由下方显示保存的结果
        table.empty()        

        st.success("すべての画像の処理が完了しました。")

# 保存済みの結果から画像を選択する
# 从已保存的结果中选择图片
if st.session_state.get("batch_details"):
    details = st.session_state["batch_details"]

    # 保存した一覧を再表示する
    # 重新显示保存的结果表格
    st.subheader("認識結果一覧")
    st.dataframe(
        st.session_state["batch_rows"],
        hide_index=True
    )

    # Excelで開けるUTF-8 BOM付きCSVを作成する
    # 生成 Excel 可以正常显示日文的 CSV
    result_csv = pd.DataFrame(
        st.session_state["batch_rows"]
    ).to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="結果をCSVでダウンロード",
        data=result_csv,
        file_name="plate_results.csv",
        mime="text/csv"
    )

    st.subheader("画像の詳細")

    selected_index = st.selectbox(
        "確認する画像を選択してください",
        options=range(len(details)),
        format_func=lambda index: details[index]["file"].name
    )

    selected = details[selected_index]

    # アップロードされた元画像を表示する
    # 显示上传的原始图片
    st.image(
        selected["file"].getvalue(),
        caption="元画像"
    )

    # 選択した画像の認識結果を表示する
    # 显示所选图片的识别结果
    results = selected["results"]

    if results is None:
        st.error("画像を読み込めませんでした。")
    elif not results:
        st.warning("ナンバープレートが検出されませんでした。")
    else:
        labels = {
            "area": "地域名",
            "class_num": "分類番号",
            "kana": "ひらがな",
            "plate_num": "一連指定番号"
        }

        for number, plate in enumerate(results, start=1):
            st.subheader(f"ナンバープレート {number}")

            st.caption(f"車牌検出の信頼度：{plate['confidence']:.2%}")
            corrected = plate.get("corrected")
            with st.container(border=True):
                st.markdown("**画像処理の比較**")
                if corrected is not None:
                    method = "直線の交点" if plate.get("correction_method") == "lines" else "輪郭"
                    gray = plate.get("corrected_gray")
                    if gray is None:
                        st.info("再度認識を実行してください。")
                    else:
                        _, enhanced = preview_stages(corrected)
                        views = st.columns(4)
                        views[0].image(plate["image"], channels="BGR", width="stretch", caption="切り出し画像")
                        views[1].image(corrected, channels="BGR", width="stretch", caption=f"透視補正後（{method}）")
                        views[2].image(gray, width="stretch", caption="補正後のグレースケール（領域検出に使用）")
                        views[3].image(enhanced, width="stretch", caption="CLAHE（比較用）")
                else:
                    if "corrected" in plate:
                        st.info("輪郭と直線から四隅を特定できなかったため、元の画像を使用しました。")
                    gray, enhanced = preview_stages(plate["image"])
                    views = st.columns(3)
                    views[0].image(plate["image"], channels="BGR", width="stretch", caption="切り出し画像")
                    views[1].image(gray, width="stretch", caption="グレースケール（比較用）")
                    views[2].image(enhanced, width="stretch", caption="CLAHE（比較用）")

            columns = st.columns(4)

            # 領域画像とOCRの結果を並べて表示する
            # 并排显示区域图片和 OCR 结果
            for column, (key, label) in zip(columns, labels.items()):
                with column:
                    st.write(label)
                    region = plate["regions"].get(key)

                    if region is None:
                        st.warning("領域未検出")
                        continue

                    st.image(region["image"], channels="BGR")

                    text, score = plate["ocr"].get(key, ("", 0.0))
                    st.write(f"認識文字：{text or '未認識'}")
                    vote = plate.get("votes", {}).get(key)
                    if vote:
                        st.caption(f"有効票の重みの割合：{vote['share']:.1%}")
                    else:
                        st.caption(f"OCR信頼度：{score:.2%}")

            if plate.get("votes"):
                with st.expander("重み付き投票の内訳"):
                    st.caption("重みは plate_v5 検証セットの領域別正解率です。空欄は棄権し、同点や支持が1件以下の場合は要確認になります。")
                    methods = {"gray": "グレースケール", "clahe": "CLAHE", "binary": "二値化"}
                    breakdown = []
                    for key, info in plate["votes"].items():
                        for method, (value, conf) in info["branches"].items():
                            breakdown.append({"領域": labels[key], "前処理": methods[method],
                                              "認識文字": value or "未認識",
                                              "重み（正解率）": f"{info['weights'][method]:.2%}",
                                              "OCR信頼度": f"{conf:.2%}"})
                    st.dataframe(pd.DataFrame(breakdown), hide_index=True, width="stretch")

            # 人による確認が必要な項目を表示する
            # 显示需要人工核查的项目
            for key, reason in plate["review_items"].items():
                st.warning(f"{labels.get(key, key)}：{reason}")

            if plate.get("candidates"):
                st.write("地名候補：" + "、".join(plate["candidates"]))