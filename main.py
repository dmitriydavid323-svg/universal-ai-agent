
import os

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from openai import OpenAI

app = FastAPI(title="Universal AI Agent")

AI_API_KEY = os.getenv("AI_API_KEY")
AI_BASE_URL = os.getenv("AI_BASE_URL")
MODEL = os.getenv("AI_MODEL", "llama-3.3-70b-versatile")

client = None

if AI_API_KEY:
    client = OpenAI(
        api_key=AI_API_KEY,
        base_url=AI_BASE_URL or None
    )


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Universal AI Agent</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 700px;
                margin: 40px auto;
                padding: 15px;
                background: #f4f4f4;
            }
            h2 { text-align: center; }
            #chat {
                background: white;
                padding: 15px;
                min-height: 350px;
                border-radius: 12px;
                overflow-y: auto;
            }
            .controls {
                display: flex;
                gap: 8px;
                margin-top: 12px;
            }
            input {
                flex: 1;
                min-width: 0;
                padding: 12px;
                box-sizing: border-box;
            }
            button {
                padding: 12px;
                cursor: pointer;
            }
            .message {
                margin: 12px 0;
                white-space: pre-wrap;
                overflow-wrap: anywhere;
            }
            .user { color: #1558a6; }
            .ai { color: #16803c; }
            .model {
                color: #777;
                font-size: 12px;
                margin-top: 5px;
            }
        </style>
    </head>
    <body>
        <h2>Universal AI Agent</h2>
        <div id="chat"></div>

        <div class="controls">
            <input id="message" placeholder="Напиши агенту..." />
            <button id="send" onclick="sendMessage()">Отправить</button>
        </div>

        <script>
        async function sendMessage() {
            const input = document.getElementById("message");
            const button = document.getElementById("send");
            const chat = document.getElementById("chat");
            const text = input.value.trim();

            if (!text || button.disabled) return;

            const userMessage = document.createElement("div");
            userMessage.className = "message user";
            userMessage.textContent = "Ты: " + text;
            chat.appendChild(userMessage);

            input.value = "";
            button.disabled = true;

            const loading = document.createElement("div");
            loading.className = "message ai";
            loading.textContent = "Агент думает...";
            chat.appendChild(loading);

            try {
                const response = await fetch("/chat", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({message: text})
                });

                const data = await response.json();

                loading.textContent = "Агент: " +
                    (data.reply || data.error || "Нет ответа");

                if (data.model) {
                    const modelInfo = document.createElement("div");
                    modelInfo.className = "model";
                    modelInfo.textContent = "Модель: " + data.model;
                    loading.appendChild(modelInfo);
                }

            } catch (error) {
                loading.textContent = "Ошибка соединения с сервером.";
            }

            button.disabled = false;
            chat.scrollTop = chat.scrollHeight;
        }

        document.getElementById("message").addEventListener(
            "keydown",
            function(event) {
                if (event.key === "Enter") sendMessage();
            }
        );
        </script>
    </body>
    </html>
    """


@app.post("/chat")
async def chat(data: dict):
    message = data.get("message", "").strip()

    if not message:
        return {"error": "Пустое сообщение"}

    if client is None:
        return {"error": "API-ключ модели ещё не настроен"}

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Ты универсальный ИИ-агент. "
                        "Отвечай полезно, точно и на русском языке."
                    )
                },
                {"role": "user", "content": message}
            ]
        )

        return {
            "reply": response.choices[0].message.content,
            "model": response.model
        }

    except Exception as e:
        print(
            f"MODEL API ERROR: {type(e).__name__}: {e}",
            flush=True
        )
        return {
            "error": "Ошибка API. Подробности смотри в Render → Logs."
        }


@app.get("/health")
async def health():
    return {"status": "ok"}
