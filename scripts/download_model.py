"""Download model weights and warm the Hugging Face cache (run during Render build)."""
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.environ.get('MODEL_PATH') or os.path.join(BASE_DIR, 'segformer_flask.pth')
MODEL_FILE_ID = os.environ.get('MODEL_FILE_ID', '1wL7NXvaK-KR2xO4QV43HkpR0M2aDUikC')


def download_weights():
    if os.path.exists(MODEL_PATH):
        print(f'Model weights already present at {MODEL_PATH}')
        return MODEL_PATH

    print('Downloading model weights (~105 MB)...')
    try:
        import gdown
        url = f'https://drive.google.com/uc?id={MODEL_FILE_ID}'
        gdown.download(url, MODEL_PATH, quiet=False)
    except Exception as exc:
        print(f'gdown failed ({exc}); trying urllib fallback...')
        import urllib.request
        fallback_url = (
            f'https://drive.google.com/uc?export=download&confirm=t&id={MODEL_FILE_ID}'
        )
        urllib.request.urlretrieve(fallback_url, MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f'Model download failed: {MODEL_PATH}')

    print(f'Model saved to {MODEL_PATH}')
    return MODEL_PATH


def warm_hf_cache(model_path):
    """Pre-download the SegFormer backbone so first web request is faster."""
    import torch
    from transformers import SegformerForSemanticSegmentation

    print('Warming Hugging Face model cache...')
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    cfg = checkpoint['model_config']
    SegformerForSemanticSegmentation.from_pretrained(
        cfg['base'],
        num_labels=cfg['num_labels'],
        ignore_mismatched_sizes=True,
    )
    print('Hugging Face cache ready.')


def main():
    os.chdir(BASE_DIR)
    model_path = download_weights()
    warm_hf_cache(model_path)
    print('Deploy preparation complete.')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
