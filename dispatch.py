# -*- coding: utf-8 -*-
"""
通用派工脚本：调用本地 Ollama 原生 /api/chat（关思考），产出内容落盘。
用法: python dispatch.py <派工单文件> <输出文件> [模型名] [num_predict]
默认模型 qwen3.5-9b，think:false，纯执行。
"""
import sys, json, urllib.request

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

def chat(model, system, user, num_predict):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2, "num_predict": num_predict},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
        return d["message"]["content"]

def main():
    if len(sys.argv) < 3:
        print("用法: python dispatch.py <派工单文件> <输出文件> [模型] [num_predict]")
        sys.exit(1)
    order_file = sys.argv[1]
    out_file = sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "qwen3.5-9b"
    num_predict = int(sys.argv[4]) if len(sys.argv) > 4 else 2048

    with open(order_file, encoding="utf-8") as f:
        user_content = f.read()

    system = "你是纯执行器。直接输出结果正文，不思考、不解释、不客套、不输出与任务无关的任何文字。严格按派工单的产出格式要求输出。"

    content = chat(model, system, user_content, num_predict)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(content)
    print("OK model=%s chars=%d -> %s" % (model, len(content), out_file))

if __name__ == "__main__":
    main()
