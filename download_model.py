import os
import sys
import argparse
from huggingface_hub import hf_hub_download

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PRESETS = {
    "1": {
        "name": "Qwen 3.8 27B (通常版 - UD-IQ4_XS 13.3GB)",
        "repo": "unsloth/Qwen3.8-27B-GGUF",
        "file": "Qwen3.8-27B-UD-IQ4_XS.gguf"
    },
    "2": {
        "name": "Huihui-Qwen 3.8 27B (非検閲版 abliterated - i1-IQ4_XS 14.3GB)",
        "repo": "mradermacher/Huihui-Qwen3.8-27B-abliterated-i1-GGUF",
        "file": "Huihui-Qwen3.8-27B-abliterated.i1-IQ4_XS.gguf"
    },
    "3": {
        "name": "Huihui-Qwen 3.8 27B (非検閲版 abliterated - Q3_K 12.6GB)",
        "repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        "file": "Huihui-Qwen3.8-27B-abliterated-Q3_K.gguf"
    }
}

def download_file(repo_id: str, filename: str, local_dir: str):
    print("==================================================")
    print(f"リポジトリ: {repo_id}")
    print(f"ファイル:   {filename}")
    print(f"保存先:     {local_dir}")
    print("==================================================")
    print("ダウンロードを開始します（通信環境により数分かかります）...")
    
    file_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=local_dir,
    )
    print(f"\nダウンロード完了: {file_path}")
    return file_path

def main():
    parser = argparse.ArgumentParser(description="Qwen 3.8 27B モデルダウンローダー")
    parser.add_argument("--preset", type=str, choices=["1", "2", "3"], help="プリセット番号 (1:通常版, 2:非検閲版IQ4, 3:非検閲版Q3)")
    parser.add_argument("--repo", type=str, help="Hugging FaceリポジトリID")
    parser.add_argument("--file", type=str, help="ダウンロードするGGUFファイル名")
    parser.add_argument("--with-vision", action="store_true", help="画像認識用のmmprojもダウンロード")
    args = parser.parse_args()

    if args.repo and args.file:
        repo = args.repo
        filename = args.file
    elif args.preset:
        preset = MODEL_PRESETS[args.preset]
        repo = preset["repo"]
        filename = preset["file"]
    else:
        print("==================================================")
        print(" ダウンロードするモデルを選択してください:")
        print("==================================================")
        for k, v in MODEL_PRESETS.items():
            print(f" [{k}] {v['name']}")
        print("==================================================")
        choice = input("選択番号を入力してください [1-3] (デフォルト: 2): ").strip() or "2"
        preset = MODEL_PRESETS.get(choice, MODEL_PRESETS["2"])
        repo = preset["repo"]
        filename = preset["file"]

    download_file(repo, filename, MODELS_DIR)
    
    if args.with_vision:
        # mmproj ダウンロード
        download_file("unsloth/Qwen3.8-27B-GGUF", "mmproj-F16.gguf", MODELS_DIR)

if __name__ == "__main__":
    main()
