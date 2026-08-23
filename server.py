import os
import sys
import subprocess
import argparse
import glob

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BIN_DIR = os.path.join(BASE_DIR, "bin")
MODELS_DIR = os.path.join(BASE_DIR, "models")
SERVER_EXE = os.path.join(BIN_DIR, "llama-server.exe")

def list_models():
    models = glob.glob(os.path.join(MODELS_DIR, "*.gguf"))
    return [m for m in models if "mmproj" not in os.path.basename(m).lower()]

def choose_model():
    models = list_models()
    if not models:
        return None
    if len(models) == 1:
        return models[0]
    
    print("==================================================")
    print(" 起動するモデルを選択してください:")
    print("==================================================")
    for i, m in enumerate(models, 1):
        size_gb = os.path.getsize(m) / (1024**3)
        print(f" [{i}] {os.path.basename(m)} ({size_gb:.2f} GB)")
    print("==================================================")
    choice = input(f"選択番号を入力 [1-{len(models)}] (デフォルト: 1): ").strip() or "1"
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(models):
            return models[idx]
    except ValueError:
        pass
    return models[0]

def start_server(model_path=None, port=8080, ctx_size=8192, ngl=99, flash_attn=True):
    if not os.path.exists(SERVER_EXE):
        print(f"エラー: llama-server.exe が見つかりません: {SERVER_EXE}")
        print("先に 'python setup_backend.py' を実行してください。")
        sys.exit(1)

    if not model_path:
        model_path = choose_model()
        if not model_path:
            print("エラー: models フォルダ内に GGUF モデルが見つかりません。")
            print("先に 'python download_model.py' を実行してモデルをダウンロードしてください。")
            sys.exit(1)
    elif not os.path.isabs(model_path) and not os.path.exists(model_path):
        candidate = os.path.join(MODELS_DIR, model_path)
        if os.path.exists(candidate):
            model_path = candidate

    print("==================================================")
    print(f"Qwen 3.8 27B ローカル推論サーバー (llama-server)")
    print(f"モデル:       {os.path.basename(model_path)}")
    print(f"GPU層数:      {ngl} (全層GPUオフロード)")
    print(f"コンテキスト: {ctx_size} トークン")
    print(f"ポート:       http://127.0.0.1:{port}")
    print("==================================================")

    cmd = [
        SERVER_EXE,
        "-m", model_path,
        "-ngl", str(ngl),
        "-c", str(ctx_size),
        "--port", str(port),
        "--host", "127.0.0.1",
    ]
    if flash_attn:
        cmd.extend(["--flash-attn", "on"])

    mmproj_files = glob.glob(os.path.join(MODELS_DIR, "*mmproj*.gguf"))
    if mmproj_files:
        cmd.extend(["--mmproj", mmproj_files[0]])
        print(f"Vision mmproj: {os.path.basename(mmproj_files[0])} を適用しました。")

    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\nサーバーを停止しました。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen3.8-27B llama-server 起動スクリプト")
    parser.add_argument("--model", type=str, default=None, help="モデル名またはパス")
    parser.add_argument("--port", type=int, default=8080, help="サーバーポート番号 (デフォルト: 8080)")
    parser.add_argument("--ctx", type=int, default=8192, help="コンテキスト長 (デフォルト: 8192)")
    parser.add_argument("--ngl", type=int, default=99, help="GPUオフロード層数 (デフォルト: 99)")
    args = parser.parse_args()

    start_server(model_path=args.model, port=args.port, ctx_size=args.ctx, ngl=args.ngl)
