import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from openai import OpenAI

app = FastAPI(title="Universal AI Agent")

client = OpenAI(
    api_key=os.getenv("AI_API_KEY"),
    base_url=os.getenv("AI_BASE_URL")
)

MODEL = os.getenv("AI_MODEL", "llama-3.3-70b-versatile")


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
    <head>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>My AI Agent</title>
        <style>
            body { font-family: Arial; max-width: 700px; margin: 40px auto; padding: 15px; background: #f4f4f4; }
            h2 { text-align: center; }
            #chat { background: white; padding: 15px; min-height: 350px; border-radius: 12px; }
            input { width: 75%; padding: 12px; box-sizing: border-box; }
            button { padding: 12px; cursor: pointer; }
            .message { margin: 12px 0; white-space: pre-wrap; }
            .user { color: #1558a6; }
            .ai { color: #16803c; }
        </style>
    </head>
    <body>
        <h2>Universal AI Agent</h2>
        <div id="chat"></div>
        <br>
        <input id="message" placeholder="Напиши агенту..." />
        <button onclick="sendMessage()">Отправить</button>

        <script>
        async function sendMessage() {
            const input = document.getElementById("message");
            const chat = document.getElementById("chat");
            const text = input.value.trim();
            if (!text) return;

            chat.innerHTML += '<div class="message user"><b>Ты:</b> ' +
                text.replace(/</g, "&lt;").replace(/>/g, "&gt;") + '</div>';
            input.value = "";

            try {
                const response = await fetch("/chat", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({message: text})
                });
                const data = await response.json();
                chat.innerHTML += '<div class="message ai"><b>Агент:</b> ' +
                    (data.reply || data.error || "Нет ответа").replace(/</g, "&lt;").replace(/>/g, "&gt;") +
                    '</div>';
            } catch (error) {
                chat.innerHTML += '<div class="message ai">Ошибка соединения.</div>';
            }
            chat.scrollTop = chat.scrollHeight;
        }
        </script>
    </body>
    </html>
    """


@app.post("/chat")
async def chat(data: dict):
    message = data.get("message", "").strip()

    if not message:
        return {"error": "Пустое сообщение"}

    if not os.getenv("AI_API_KEY"):
        return {"error": "Сначала необходимо настроить API-ключ модели"}

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "Ты универсальный ИИ-агент. Отвечай полезно, точно и на русском языке."},
                {"role": "user", "content": message}
            ]
        )
        return {"reply": response.choices[0].message.content}

    except Exception as e:
        return {"error": str(e)}


@app.get("/health")
async def health():
    return {"status": "ok"}
