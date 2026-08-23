import os
import sys
import time
import glob
import json
import re
import subprocess
import datetime
import requests
import gradio as gr
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
BIN_DIR = os.path.join(BASE_DIR, "bin")
CONV_DIR = os.path.join(BASE_DIR, "conversations")
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
SERVER_EXE = os.path.join(BIN_DIR, "llama-server.exe")
API_BASE = "http://127.0.0.1:8080/v1"

NOVELS_DIR = os.path.join(BASE_DIR, "novels")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CONV_DIR, exist_ok=True)
os.makedirs(NOVELS_DIR, exist_ok=True)

server_process = None

# ==========================================
# 設定の永続化 (Config Persistence)
# ==========================================
DEFAULT_CONFIG = {
    "selected_model": "",
    "system_prompt": "You are a helpful, respectful, and honest assistant.",
    "reasoning_effort": "default",
    "temperature": 0.8,
    "max_tokens": 2048,
    "top_p": 0.9,
    "enable_penalty": False,
    "presence_penalty": 0.4,
    "frequency_penalty": 0.4
}

def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                config = DEFAULT_CONFIG.copy()
                config.update(data)
                return config
        except Exception:
            pass
    return DEFAULT_CONFIG.copy()

def save_config(config_dict):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"設定保存エラー: {e}")

# ==========================================
# 会話履歴・小説原稿の保存・復元
# ==========================================
def extract_text(val):
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)):
        return " ".join([extract_text(x) for x in val])
    if isinstance(val, dict):
        return extract_text(val.get("text", val.get("content", str(val))))
    return str(val)

def sanitize_filename(name):
    text = extract_text(name)
    clean = re.sub(r'[\\/*?:"<>|\r\n\t]', "_", text)
    return clean[:30].strip() or "chat"

def normalize_messages(messages):
    normalized = []
    if not messages:
        return normalized
    for m in messages:
        if isinstance(m, dict):
            role = m.get("role", "user")
            content = extract_text(m.get("content", ""))
            normalized.append({"role": role, "content": content})
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            u, b = m
            if u:
                normalized.append({"role": "user", "content": extract_text(u)})
            if b:
                normalized.append({"role": "assistant", "content": extract_text(b)})
        elif hasattr(m, "role") and hasattr(m, "content"):
            normalized.append({"role": str(getattr(m, "role")), "content": extract_text(getattr(m, "content"))})
    return normalized

def is_summary_or_system_msg(content):
    if not content:
        return True
    text = extract_text(content).strip()
    if text.startswith("【これまでのあらすじ") or text.startswith("【要約") or text.startswith("⏳"):
        return True
    if text.startswith("【エラー】") or text.startswith("【推論エラー】"):
        return True
    return False

def extract_story_from_messages(messages):
    """メッセージ履歴からアシスタントが生成した小説本文のみを抽出"""
    norm = normalize_messages(messages)
    chunks = []
    for m in norm:
        if m.get("role") == "assistant":
            content = m.get("content", "").strip()
            if content and not is_summary_or_system_msg(content):
                chunks.append(content)
    return chunks

def build_full_novel(existing_segments, current_messages):
    """退避済みセグメントと現在の未退避本文を結合して小説全文を作成"""
    all_segments = list(existing_segments or [])
    current_chunks = extract_story_from_messages(current_messages)
    for chunk in current_chunks:
        if chunk not in all_segments:
            all_segments.append(chunk)
    
    full_text = "\n\n".join(all_segments).strip()
    return all_segments, full_text

def export_novel_file(session_id, existing_segments, current_messages):
    """小説全文を novels/<session_id>.txt に保存"""
    all_segments, full_text = build_full_novel(existing_segments, current_messages)
    if not session_id:
        now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        session_id = f"{now_str}_novel"
    
    file_path = os.path.join(NOVELS_DIR, f"{session_id}.txt")
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(full_text)
        return all_segments, full_text, file_path
    except Exception as e:
        print(f"小説ファイル保存エラー: {e}")
        return all_segments, full_text, None

def get_conversation_files():
    files = glob.glob(os.path.join(CONV_DIR, "*.json"))
    files.sort(key=os.path.getmtime, reverse=True)
    return files

def get_conversation_choices():
    choices = [("➕ 新規チャット (New Chat)", "")]
    for path in get_conversation_files():
        filename = os.path.basename(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                title = data.get("title", filename)
                updated = data.get("updated_at", "")
                label = f"💬 {title} ({updated})" if updated else f"💬 {title}"
                choices.append((label, filename))
        except Exception:
            choices.append((f"💬 {filename}", filename))
    return choices

def save_conversation(session_id, messages, system_prompt, reasoning_effort, story_segments=None):
    norm_msgs = normalize_messages(messages)
    if not norm_msgs and not story_segments:
        return session_id, story_segments or []

    now = datetime.datetime.now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")

    if not session_id:
        first_user_msg = ""
        for m in norm_msgs:
            if m.get("role") == "user":
                first_user_msg = m.get("content", "")
                break
        short_title = sanitize_filename(first_user_msg) if first_user_msg else "chat"
        session_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{short_title}"

    file_path = os.path.join(CONV_DIR, f"{session_id}.json")
    title = session_id.split("_", 2)[-1] if "_" in session_id else session_id

    # 既存のstory_segmentsがあれば引き継ぐ
    if story_segments is None and os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                old_data = json.load(f)
                story_segments = old_data.get("story_segments", [])
        except Exception:
            story_segments = []

    data = {
        "id": session_id,
        "title": title,
        "updated_at": now_str,
        "system_prompt": system_prompt,
        "reasoning_effort": reasoning_effort,
        "messages": norm_msgs,
        "story_segments": story_segments or []
    }

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"会話履歴保存エラー: {e}")

    return session_id, story_segments or []

def load_conversation_by_file(filename):
    if not filename:
        return "", [], None, None, []
    file_path = os.path.join(CONV_DIR, filename)
    if not os.path.exists(file_path):
        return "", [], None, None, []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            session_id = data.get("id", os.path.splitext(filename)[0])
            messages = data.get("messages", [])
            sys_prompt = data.get("system_prompt")
            reasoning = data.get("reasoning_effort")
            story_segments = data.get("story_segments", [])
            return session_id, messages, sys_prompt, reasoning, story_segments
    except Exception as e:
        print(f"会話読み込みエラー: {e}")
        return "", [], None, None, []

def delete_conversation_by_file(filename):
    if filename:
        file_path = os.path.join(CONV_DIR, filename)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception as e:
                print(f"会話削除エラー: {e}")
        session_id = os.path.splitext(filename)[0]
        novel_path = os.path.join(NOVELS_DIR, f"{session_id}.txt")
        if os.path.exists(novel_path):
            try:
                os.remove(novel_path)
            except Exception:
                pass

# ==========================================
# サーバー管理
# ==========================================
def get_available_models():
    models = glob.glob(os.path.join(MODELS_DIR, "*.gguf"))
    models = [os.path.basename(m) for m in models if "mmproj" not in os.path.basename(m).lower()]
    return sorted(models)

def check_server():
    try:
        r = requests.get("http://127.0.0.1:8080/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False

def get_active_model_name():
    try:
        r = requests.get("http://127.0.0.1:8080/props", timeout=2)
        if r.status_code == 200:
            data = r.json()
            path = data.get("default_generation_settings", {}).get("model", "")
            return os.path.basename(path) if path else "稼働中"
    except Exception:
        pass
    if check_server():
        return "サーバー稼働中"
    return "未起動"

def restart_server_with_model(model_filename):
    global server_process
    model_path = os.path.join(MODELS_DIR, model_filename)
    if not os.path.exists(model_path):
        return f"エラー: モデルファイルが存在しません: {model_filename}"

    try:
        subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
        time.sleep(1.5)
    except Exception:
        pass

    cmd = [
        SERVER_EXE,
        "-m", model_path,
        "-ngl", "99",
        "-c", "8192",
        "--port", "8080",
        "--host", "127.0.0.1",
        "--flash-attn", "on"
    ]
    mmproj_files = glob.glob(os.path.join(MODELS_DIR, "*mmproj*.gguf"))
    if mmproj_files:
        cmd.extend(["--mmproj", mmproj_files[0]])

    server_process = subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)
    
    for _ in range(30):
        time.sleep(1)
        if check_server():
            return f"✅ モデルを '{model_filename}' に切り替えて起動しました！"
            
    return "⚠️ サーバーを起動しましたが、まだ準備中です。少し待ってからチャットをお試しください。"

# ==========================================
# チャット推論
# ==========================================
def chat_stream(message, history, system_prompt, reasoning_effort, temperature, max_tokens, top_p, enable_penalty, presence_penalty, frequency_penalty):
    if not check_server():
        yield "【エラー】推論サーバー (llama-server) がポート 8080 で起動していません。\n右側の「🔄 モデル切り替え」からモデルを選択して起動するか、'run_server.bat' を起動してください。"
        return

    client = OpenAI(base_url=API_BASE, api_key="not-needed")
    messages = [{"role": "system", "content": system_prompt}]

    norm_history = normalize_messages(history)
    for msg in norm_history:
        messages.append(msg)

    messages.append({"role": "user", "content": extract_text(message)})

    extra_body = {}
    if reasoning_effort and reasoning_effort != "default":
        effort_val = "none" if reasoning_effort == "off" else reasoning_effort
        extra_body["chat_template_kwargs"] = {"reasoning_effort": effort_val}

    try:
        kwargs = {
            "model": "qwen3.8-27b",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "stream": True,
        }
        
        # ペナルティが有効な場合のみ追加
        if enable_penalty:
            kwargs["presence_penalty"] = float(presence_penalty)
            kwargs["frequency_penalty"] = float(frequency_penalty)

        if extra_body:
            kwargs["extra_body"] = extra_body

        stream = client.chat.completions.create(**kwargs)

        response_text = ""
        for chunk in stream:
            content = chunk.choices[0].delta.content or ""
            response_text += content
            yield response_text

    except Exception as e:
        yield f"【推論エラー】{str(e)}"

def compress_history_stream(history, sess_id, sys_p, r_effort, story_segments):
    norm_history = normalize_messages(history)
    if not norm_history or len(norm_history) < 2:
        gr.Info("要約に必要な会話履歴がありません（最低1往復以上の会話が必要です）。")
        _, full_text, novel_path = export_novel_file(sess_id, story_segments, history)
        yield history, sess_id, gr.update(), story_segments or [], full_text, novel_path
        return

    if not check_server():
        gr.Warning("推論サーバー (llama-server) が起動していません。")
        _, full_text, novel_path = export_novel_file(sess_id, story_segments, history)
        yield history, sess_id, gr.update(), story_segments or [], full_text, novel_path
        return

    # 1. 現在の会話から小説本文を退避・結合して保存
    updated_segments, full_text, novel_path = export_novel_file(sess_id, story_segments, history)

    # 2. 全会話ログから要約用テキストを準備
    conv_text = ""
    for m in norm_history:
        role_name = "ユーザー" if m.get("role") == "user" else "アシスタント"
        conv_text += f"【{role_name}】\n{m.get('content', '')}\n\n"

    summary_system = (
        "あなたはプロの小説編集者兼アシスタントです。"
        "これまでの会話ログから、小説の執筆をスムーズに継続するために必要な情報を整理し、分かりやすく要約してください。"
    )
    summary_user = (
        "以下の会話ログを分析し、今後の小説執筆を引き継ぐための【あらすじと重要設定】を作成してください。\n\n"
        "【出力形式】\n"
        "### 📖 これまでのあらすじ\n(ストーリーの展開を時系列で整理)\n\n"
        "### 👥 登場人物・関係性\n(登場人物の現状、心情、関係性)\n\n"
        "### 🔑 重要設定・直前の状況\n(アイテム、舞台設定、直前の最後のシーンの状況)\n\n"
        f"=== 会話ログ ===\n{conv_text}"
    )

    client = OpenAI(base_url=API_BASE, api_key="not-needed")
    messages = [
        {"role": "system", "content": summary_system},
        {"role": "user", "content": summary_user}
    ]

    extra_body = {}
    if r_effort and r_effort != "default":
        effort_val = "none" if r_effort == "off" else r_effort
        extra_body["chat_template_kwargs"] = {"reasoning_effort": effort_val}

    compressed_history = [
        {"role": "user", "content": "ここまでのストーリーを要約してあらすじとして引き継いでください。"},
        {"role": "assistant", "content": "⏳ 元の本文を原稿ファイルに保存し、あらすじを要約中..."}
    ]
    yield compressed_history, sess_id, gr.update(), updated_segments, full_text, novel_path

    try:
        kwargs = {
            "model": "qwen3.8-27b",
            "messages": messages,
            "temperature": 0.5,
            "max_tokens": 2048,
            "top_p": 0.9,
            "stream": True,
        }
        if extra_body:
            kwargs["extra_body"] = extra_body

        stream = client.chat.completions.create(**kwargs)
        summary_res = ""
        for chunk in stream:
            content = chunk.choices[0].delta.content or ""
            summary_res += content
            compressed_history[1]["content"] = f"【これまでのあらすじと重要設定（コンテキスト圧縮済み）】\n\n{summary_res}"
            yield compressed_history, sess_id, gr.update(), updated_segments, full_text, novel_path

        file_display_name = os.path.basename(novel_path) if novel_path else "novels/ フォルダ"
        footer = f"\n\n---\n💡 **コンテキストを要約・圧縮しました。**\n元の小説本文は原稿ファイル (`{file_display_name}`) に保存済みです。この状態から続きを指示してください。"
        compressed_history[1]["content"] += footer

        new_sess_id, final_segments = save_conversation(sess_id, compressed_history, sys_p, r_effort, updated_segments)
        new_choices = get_conversation_choices()
        current_file = f"{new_sess_id}.json" if new_sess_id else ""

        final_segments, full_text, novel_path = export_novel_file(new_sess_id, final_segments, [])
        gr.Info(f"✅ 元の文章を原稿ファイルに保存し、要約・圧縮しました！（総文字数: {len(full_text)}文字）")
        yield compressed_history, new_sess_id, gr.update(choices=new_choices, value=current_file), final_segments, full_text, novel_path

    except Exception as e:
        gr.Error(f"要約処理中にエラーが発生しました: {e}")
        yield history, sess_id, gr.update(), updated_segments, full_text, novel_path

# ==========================================
# Gradio UI 構築
# ==========================================
saved_config = load_config()
available_models = get_available_models()
initial_model = saved_config.get("selected_model")
if not initial_model or initial_model not in available_models:
    initial_model = available_models[0] if available_models else None

with gr.Blocks(title="Qwen 3.8 27B Web UI") as demo:
    session_state = gr.State(value="")
    story_state = gr.State(value=[])

    gr.Markdown("# 🤖 Qwen 3.8 27B ローカル推論 Web UI")
    gr.Markdown("設定の自動保存・会話履歴管理・反復抑制・**小説原稿の自動退避＆要約圧縮・全文結合エクスポート**に対応しています。")

    with gr.Row():
        # メインチャットエリア
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(height=540, label="チャット履歴")
            with gr.Row():
                msg = gr.Textbox(placeholder="メッセージを入力して Enter を押してください...", show_label=False, scale=9)
                submit_btn = gr.Button("送信", variant="primary", scale=1)
            with gr.Row():
                compress_btn = gr.Button("📑 会話を要約・圧縮 (本文を原稿に保存してリフレッシュ)", variant="secondary", scale=2)
                clear_btn = gr.Button("🗑️ 表示をクリア", scale=1)

            with gr.Accordion("📖 執筆原稿の結合・エクスポート (要約を除いた小説本文)", open=False):
                with gr.Row():
                    export_btn = gr.Button("🔄 最新の原稿を結合・保存", variant="primary", scale=1)
                    novel_file_output = gr.File(label="保存された原稿ファイル (ダウンロード)", scale=2)
                novel_preview = gr.Textbox(
                    label="結合された小説全文プレビュー",
                    lines=12,
                    placeholder="「最新の原稿を結合・保存」を押すか、会話を要約・圧縮すると、要約を除いた小説本文のみがここに結合されます。"
                )

        # サイドバー設定エリア
        with gr.Column(scale=2):
            gr.Markdown("### 📁 会話履歴・セッション")
            with gr.Row():
                new_chat_btn = gr.Button("➕ 新規チャット", variant="primary", size="sm")
                del_chat_btn = gr.Button("🗑️ この会話を削除", variant="stop", size="sm")

            conv_dropdown = gr.Dropdown(
                choices=get_conversation_choices(),
                value="",
                label="保存された会話",
                interactive=True
            )

            gr.Markdown("---")
            gr.Markdown("### 🔄 モデル切り替え")
            model_dropdown = gr.Dropdown(
                choices=available_models,
                value=initial_model,
                label="利用可能なモデル",
                interactive=True
            )
            switch_btn = gr.Button("このモデルに切り替えて起動", variant="secondary")
            status_text = gr.Markdown(f"**現在の状態**: `{get_active_model_name()}`")

            gr.Markdown("---")
            gr.Markdown("### 🧠 思考設定 (Thinking Effort)")
            reasoning_effort = gr.Dropdown(
                choices=["default", "low", "medium", "high", "xhigh", "off"],
                value=saved_config.get("reasoning_effort", "default"),
                label="Thinking Effort (思考の深さ)",
                info="思考が長すぎる場合は low または off に設定すると即座に回答します。"
            )

            gr.Markdown("---")
            gr.Markdown("### ⚙️ パラメータ設定 (自動保存)")
            system_prompt = gr.Textbox(
                value=saved_config.get("system_prompt", DEFAULT_CONFIG["system_prompt"]),
                label="システムプロンプト",
                lines=2
            )
            temp_slider = gr.Slider(
                minimum=0.0, maximum=1.5, 
                value=saved_config.get("temperature", 0.8), 
                step=0.05, 
                label="Temperature (多様性)"
            )
            top_p_slider = gr.Slider(minimum=0.1, maximum=1.0, value=saved_config.get("top_p", 0.9), step=0.05, label="Top P")
            max_tokens_slider = gr.Slider(minimum=128, maximum=8192, value=saved_config.get("max_tokens", 2048), step=128, label="Max Tokens")

            gr.Markdown("#### 🚫 反復・ループ抑制ペナルティ")
            enable_penalty = gr.Checkbox(
                value=saved_config.get("enable_penalty", False),
                label="反復抑制ペナルティを有効化 (On/Off)",
                info="※有効にすると同じ表現の重複を防ぎますが、思考モデルの推論が長引く場合があります。通常はOFF推奨です。"
            )
            with gr.Column(visible=saved_config.get("enable_penalty", False)) as penalty_container:
                presence_penalty = gr.Slider(
                    minimum=-2.0, maximum=2.0, 
                    value=saved_config.get("presence_penalty", 0.4), 
                    step=0.05, 
                    label="Presence Penalty (新規表現の促進)"
                )
                frequency_penalty = gr.Slider(
                    minimum=-2.0, maximum=2.0, 
                    value=saved_config.get("frequency_penalty", 0.4), 
                    step=0.05, 
                    label="Frequency Penalty (同一単語・セリフ重複の抑制)"
                )

    # ペナルティコンテナの表示/非表示切り替え
    def toggle_penalty_visibility(enabled):
        return gr.update(visible=enabled)

    enable_penalty.change(
        toggle_penalty_visibility,
        inputs=[enable_penalty],
        outputs=[penalty_container]
    )

    # ==========================================
    # イベントハンドラー
    # ==========================================
    def update_and_save_config(model, sys_p, r_effort, temp, max_t, top_p, en_p, pres_p, freq_p):
        cfg = {
            "selected_model": model,
            "system_prompt": sys_p,
            "reasoning_effort": r_effort,
            "temperature": temp,
            "max_tokens": max_t,
            "top_p": top_p,
            "enable_penalty": en_p,
            "presence_penalty": pres_p,
            "frequency_penalty": freq_p
        }
        save_config(cfg)

    all_inputs = [model_dropdown, system_prompt, reasoning_effort, temp_slider, max_tokens_slider, top_p_slider, enable_penalty, presence_penalty, frequency_penalty]

    for comp in all_inputs:
        comp.change(update_and_save_config, inputs=all_inputs)

    def user(user_message, history):
        if not user_message.strip():
            return "", history
        return "", (history or []) + [{"role": "user", "content": user_message}]

    def bot(history, sess_id, sys_p, r_effort, temp, max_t, top_p, en_p, pres_p, freq_p, story_segments):
        if not history:
            yield history, sess_id, gr.update()
            return
        
        last_item = history[-1]
        user_message = last_item.get("content", "") if isinstance(last_item, dict) else extract_text(last_item)
        bot_message_generator = chat_stream(user_message, history[:-1], sys_p, r_effort, temp, max_t, top_p, en_p, pres_p, freq_p)
        
        history.append({"role": "assistant", "content": ""})
        for chunk in bot_message_generator:
            history[-1]["content"] = chunk
            yield history, sess_id, gr.update()

        new_sess_id, _ = save_conversation(sess_id, history, sys_p, r_effort, story_segments)
        new_choices = get_conversation_choices()
        current_file = f"{new_sess_id}.json" if new_sess_id else ""
        yield history, new_sess_id, gr.update(choices=new_choices, value=current_file)

    inputs_list = [chatbot, session_state, system_prompt, reasoning_effort, temp_slider, max_tokens_slider, top_p_slider, enable_penalty, presence_penalty, frequency_penalty, story_state]
    outputs_list = [chatbot, session_state, conv_dropdown]

    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
        bot, inputs_list, outputs_list
    )
    submit_btn.click(user, [msg, chatbot], [msg, chatbot], queue=False).then(
        bot, inputs_list, outputs_list
    )

    clear_btn.click(lambda: ([], ""), None, [chatbot, msg], queue=False)

    # 要約・圧縮ボタン
    compress_inputs = [chatbot, session_state, system_prompt, reasoning_effort, story_state]
    compress_outputs = [chatbot, session_state, conv_dropdown, story_state, novel_preview, novel_file_output]
    compress_btn.click(
        compress_history_stream,
        inputs=compress_inputs,
        outputs=compress_outputs
    )

    # 原稿結合・エクスポートボタン
    def on_export_click(sess_id, history, story_segments):
        if not history and not story_segments:
            gr.Info("保存する原稿データがありません。")
            return story_segments, "", None
        updated_segments, full_text, novel_path = export_novel_file(sess_id, story_segments, history)
        gr.Info(f"✅ 小説本文を結合して保存しました！（全{len(full_text)}文字）")
        return updated_segments, full_text, novel_path

    export_btn.click(
        on_export_click,
        inputs=[session_state, chatbot, story_state],
        outputs=[story_state, novel_preview, novel_file_output]
    )

    def on_new_chat():
        return [], "", "", gr.update(choices=get_conversation_choices(), value=""), [], "", None

    new_chat_btn.click(
        on_new_chat,
        outputs=[chatbot, msg, session_state, conv_dropdown, story_state, novel_preview, novel_file_output]
    )

    def on_select_conv(filename, current_sys_p, current_r_effort):
        if not filename:
            return [], "", current_sys_p, current_r_effort, [], "", None
        sess_id, msgs, saved_sys, saved_reasoning, story_segments = load_conversation_by_file(filename)
        new_sys = saved_sys if saved_sys is not None else current_sys_p
        new_reasoning = saved_reasoning if saved_reasoning is not None else current_r_effort
        _, full_text, novel_path = export_novel_file(sess_id, story_segments, msgs)
        file_out = novel_path if (novel_path and os.path.exists(novel_path) and full_text) else None
        return msgs, sess_id, new_sys, new_reasoning, story_segments, full_text, file_out

    conv_dropdown.change(
        on_select_conv,
        inputs=[conv_dropdown, system_prompt, reasoning_effort],
        outputs=[chatbot, session_state, system_prompt, reasoning_effort, story_state, novel_preview, novel_file_output]
    )

    def on_delete_chat(filename):
        if filename:
            delete_conversation_by_file(filename)
        return [], "", "", gr.update(choices=get_conversation_choices(), value=""), [], "", None

    del_chat_btn.click(
        on_delete_chat,
        inputs=[conv_dropdown],
        outputs=[chatbot, msg, session_state, conv_dropdown, story_state, novel_preview, novel_file_output]
    )

    def on_switch_model(model_name, sys_p, r_effort, temp, max_t, top_p, en_p, pres_p, freq_p):
        res = restart_server_with_model(model_name)
        update_and_save_config(model_name, sys_p, r_effort, temp, max_t, top_p, en_p, pres_p, freq_p)
        return res, get_available_models()

    switch_btn.click(
        on_switch_model,
        inputs=[model_dropdown, system_prompt, reasoning_effort, temp_slider, max_tokens_slider, top_p_slider, enable_penalty, presence_penalty, frequency_penalty],
        outputs=[status_text, model_dropdown]
    )

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, share=False)

