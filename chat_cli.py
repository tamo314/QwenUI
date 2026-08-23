import os
import sys
import time
import requests
from openai import OpenAI
from rich.console import Console
from rich.markdown import Markdown

console = Console()

def check_server(base_url="http://127.0.0.1:8080/v1"):
    try:
        r = requests.get("http://127.0.0.1:8080/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False

def main():
    api_base = "http://127.0.0.1:8080/v1"
    
    if not check_server():
        console.print("[bold red]エラー: llama-server がポート 8080 で稼働していません。[/bold red]")
        console.print("[yellow]別のターミナルで 'python server.py' または 'run_server.bat' を起動してください。[/yellow]")
        sys.exit(1)

    client = OpenAI(base_url=api_base, api_key="not-needed")

    console.print("[bold green]==================================================[/bold green]")
    console.print("[bold cyan]Qwen 3.8 27B CLI チャット[/bold cyan]")
    console.print("[dim]終了するには 'exit' または 'quit' と入力してください。[/dim]")
    console.print("[bold green]==================================================[/bold green]\n")

    history = [
        {"role": "system", "content": "You are a helpful, respectful, and honest assistant."}
    ]

    while True:
        try:
            user_input = console.input("[bold blue]You > [/bold blue]")
            if not user_input.strip():
                continue
            if user_input.strip().lower() in ["exit", "quit", "q"]:
                console.print("[yellow]チャットを終了します。[/yellow]")
                break

            history.append({"role": "user", "content": user_input})
            
            console.print("[bold green]Qwen > [/bold green]", end="")
            
            stream = client.chat.completions.create(
                model="qwen3.8-27b",
                messages=history,
                stream=True,
                temperature=0.7,
                top_p=0.9,
            )

            full_reply = ""
            for chunk in stream:
                content = chunk.choices[0].delta.content or ""
                print(content, end="", flush=True)
                full_reply += content
            print() # 改行

            history.append({"role": "assistant", "content": full_reply})
            console.print()

        except KeyboardInterrupt:
            console.print("\n[yellow]対話を中断しました。[/yellow]")
            break
        except Exception as e:
            console.print(f"\n[bold red]エラーが発生しました: {e}[/bold red]")

if __name__ == "__main__":
    main()
