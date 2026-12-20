"""Generate field weights on valid, or evaluate frozen weights on test."""
from pathlib import Path
import argparse
import json
import cv2
import yaml

if __package__:
    from . import voting, recognize_region as rr
else:
    import voting
    import recognize_region as rr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "plate_v5"
KANA = dict(zip("a i u e o ka ki ku ke ko sa si su se so ta ti tu te to na ni nu ne no ha hi hu he ho ma mi mu me mo ya yu yo ra ri ru re ro wa wo".split(),
                "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわを", strict=True))
AREAS = dict(pair.split("=") for pair in """
adati=足立 aidu=会津 akita=秋田 amami=奄美 aomori=青森 asahikawa=旭川 asuka=飛鳥 ehime=愛媛 gihu=岐阜 gunma=群馬
hakodate=函館 hamamatu=浜松 hatinohe=八戸 hatiouzi=八王子 hida=飛騨 himezi=姫路 hiraizumi=平泉 hirosaki=弘前 hiroshima=広島
hukui=福井 hukuoka=福岡 hukushima=福島 hukuyama=福山 hunabashi=船橋 huzisan=富士山 isesima=伊勢志摩 isikawa=石川 itabashi=板橋 itihara=市原 itikawa=市川 itinomiya=一宮 iwaki=いわき iwate=岩手 izu=伊豆 izumi=和泉 izumo=出雲
kagawa=香川 kagosima=鹿児島 kanazawa=金沢 kasiwa=柏 kasugai=春日井 kasukabe=春日部 katusika=葛飾 kawagoe=川越 kawaguti=川口 kawasaki=川崎 kitakyusyu=北九州 kitami=北見 kosigaya=越谷 koube=神戸 kouriyama=郡山 kouti=高知 kouto=江東 kumagaya=熊谷 kumamoto=熊本 kurasiki=倉敷 kurube=久留米 kusiro=釧路 kyoto=京都
maebashi=前橋 matudo=松戸 matumoto=松本 mie=三重 mikawa=三河 mito=水戸 miyagi=宮城 miyazaki=宮崎 morioka=盛岡 muroran=室蘭 nagano=長野 nagaoka=長岡 nagasaki=長崎 nagoya=名古屋 naniwa=なにわ nara=奈良 narasino=習志野 narita=成田 nasu=那須 nerima=練馬 nigata=新潟 noda=野田 numadu=沼津
obihiro=帯広 oita=大分 okayama=岡山 okazaki=岡崎 okinawa=沖縄 omiya=大宮 osaka=大阪 owarikomaki=尾張小牧 saga=佐賀 sagami=相模 saitama=埼玉 sakai=堺 sapporo=札幌 sasebo=佐世保 sendai=仙台 setagaya=世田谷 siga=滋賀 simane=島根 simonoseki=下関 sinagawa=品川 sirakawa=白河 siretoko=知床 sizuoka=静岡 sodegaura=袖ヶ浦 suginami=杉並 suwa=諏訪 suzuka=鈴鹿 syounai=庄内 syounan=湘南
takamatu=高松 takasaki=高崎 tama=多摩 tiba=千葉 tikuho=筑豊 tokorozawa=所沢 tokusima=徳島 tomakomaki=苫小牧 totigi=栃木 tottori=鳥取 toyama=富山 toyohasi=豊橋 toyota=豊田 tukuba=つくば tutiura=土浦 utunomiya=宇都宮 wakayama=和歌山 yamagata=山形 yamaguti=山口 yamanashi=山梨 yokkaiti=四日市 yokohama=横浜 zyoetu=上越
""".split())


def truth(path, names):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        index, *coords = line.split()
        if len(coords) == 4:
            x,y,w,h = coords
        else:
            xs,ys = list(map(float,coords[::2])),list(map(float,coords[1::2]))
            x,y = (min(xs)+max(xs))/2,(min(ys)+max(ys))/2
            w,h = max(xs)-min(xs),max(ys)-min(ys)
        rows.append((names[int(index)], float(x), float(y), float(w), float(h)))
    plates = [r for r in rows if r[0] == "NumberPLATE"]
    if len(plates) != 1:
        return
    _, cx, cy, w, h = plates[0]
    parts = {key: [] for key in rr.DEFAULTS}
    for name, x, y, _, _ in rows:
        if abs(x-cx) > w/2 or abs(y-cy) > h/2 or name == "NumberPLATE":
            continue
        if name in KANA:
            key, value = "kana", KANA[name]
        elif name in AREAS:
            key, value = "area", AREAS[name]
        elif name.isdigit() or name.isupper():
            key, value = ("class_num" if y < cy else "plate_num"), name.rstrip("-")
        else:
            continue
        parts[key].append((x, value))
    labels = {k: "".join(v for _, v in sorted(items)) for k, items in parts.items()
              if items and (k not in ("area", "kana") or len(items) == 1)}
    return (cx-w/2,cy-h/2,cx+w/2,cy+h/2), labels


def iou(a,b):
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    return overlap / (sum((r-l)*(d-t) for l,t,r,d in (a,b))-overlap)


def predictions(split):
    if __package__:
        from .pipeline import PlateRecognitionSystem
    else:
        from pipeline import PlateRecognitionSystem
    system = PlateRecognitionSystem()
    for f in sorted((DATA/split/"images").glob("*.jpg")):
        plates = system.detect_plate(cv2.imread(str(f)))
        yield f.stem, [(p["bbox"], rr.predict(system.reader,system.detect_regions(p["image"]),
                                               system.area_chars)) for p in plates]


def evaluate(split, records, weights_path):
    names = yaml.safe_load((DATA/"data.yaml").read_text(encoding="utf8"))["names"]
    weights = voting.load_weights(weights_path) if split == "test" else None
    methods = list(voting.METHODS) + (["baseline","vote"] if weights else [])
    counts = {k: {"total":0, "correct":dict.fromkeys(methods,0)} for k in rr.DEFAULTS}
    images = 0
    for stem, plates in records:
        images += 1
        label = truth(DATA/split/"labels"/(stem+".txt"), names)
        if not label or not plates:
            continue
        box, expected = label
        height,width = cv2.imread(str(DATA/split/"images"/(stem+".jpg"))).shape[:2]
        target = [v*scale for v,scale in zip(box,(width,height,width,height))]
        bbox, pred = max(plates,key=lambda p:iou(p[0],target))
        if iou(bbox,target)<0.5:
            continue
        for k in expected.keys() & pred.keys():
            row = counts[k]
            row["total"] += 1
            values = dict(pred[k])
            if weights:
                values["baseline"] = values[rr.DEFAULTS[k]]
                values["vote"] = voting.vote(k,pred[k],weights[k],rr.DEFAULTS[k])[0]
            for method,(text,_) in values.items():
                row["correct"][method] += int(voting.normalize(k,text)==expected[k])
    if not all(row["total"] for row in counts.values()):
        raise ValueError("Insufficient labels")
    return {"dataset":"plate_v5","split":split,"images":images,"fields":counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate OCR weights on valid or compare on test")
    parser.add_argument("split", choices=["valid","test"])
    args = parser.parse_args()
    report = evaluate(args.split,predictions(args.split),voting.WEIGHTS)
    print(json.dumps(report,indent=2))
    if args.split == "valid":
        voting.WEIGHTS.write_text(json.dumps(report,indent=2),encoding="utf8")
