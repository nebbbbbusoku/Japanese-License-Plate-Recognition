import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print('Python：', sys.version.split()[0])
    for name in ('torch', 'torchvision', 'ultralytics', 'easyocr', 'streamlit', 'numpy', 'pandas'):
        print(f'{name}：{importlib.metadata.version(name)}')
    subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)

    # 配布するモデルと辞書が同じファイルであることを確認する
    # 校验模型和地名库是否与记录的文件一致
    records = json.loads((root / 'assets_manifest.json').read_text(encoding='utf-8-sig'))
    for record in records:
        path = Path(record['path']).expanduser() if record['path'].startswith('~/') else root / record['path']
        if not path.is_file():
            if record['path'].startswith('~/'):
                print('OCRモデル未取得：', path.name, '初回実行時に取得します。')
                continue
            raise FileNotFoundError(path)
        with path.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != record['sha256']:
            raise ValueError(f'チェックサム不一致：{record["path"]}')
        print('ファイル確認 OK：', record['path'])

    import torch
    print('CUDA：', torch.cuda.is_available(), 'PyTorch CUDA：', torch.version.cuda)
    if args.image:
        import cv2
        from pipeline import PlateRecognitionSystem
        path = args.image if args.image.is_absolute() else root / args.image
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'画像を読み込めません：{path}')
        # 単一画像でシステム全体の実行を確認する
        # 使用单张图片验证完整系统可以运行
        results = PlateRecognitionSystem().run(image)
        print('検出数：', len(results))
        for result in results:
            print('OCR：', result['ocr'])
            print('確認項目：', result['review_items'])
    print('環境確認が完了しました。')


if __name__ == '__main__':
    main()
