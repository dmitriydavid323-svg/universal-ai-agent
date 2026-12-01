
import os
import base64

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

            input[type="text"] {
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

            #preview {
                display: none;
                max-width: 220px;
                max-height: 220px;
                margin-top: 12px;
                border-radius: 10px;
            }

            .attachment {
                margin-top: 12px;
            }

            #file {
                margin-top: 10px;
            }
        </style>
    </head>

    <body>
        <h2>Universal AI Agent</h2>

        <div id="chat"></div>

        <div class="attachment">
            <label for="file">Прикрепить изображение:</label>
            <br>
            <input
                type="file"
                id="file"
                accept="image/jpeg,image/png,image/webp,image/gif"
            >

            <br>
            <img id="preview" alt="Предпросмотр изображения">

            <button id="remove" onclick="removeImage()" hidden>
                Удалить изображение
            </button>
        </div>

        <div class="controls">
            <input
                type="text"
                id="message"
                placeholder="Напиши агенту..."
            >

            <button id="send" onclick="sendMessage()">
                Отправить
            </button>
        </div>

        <script>
        let selectedImage = null;

        const fileInput = document.getElementById("file");
        const preview = document.getElementById("preview");
        const removeButton = document.getElementById("remove");

        fileInput.addEventListener("change", function() {
            const file = fileInput.files[0];

            if (!file) return;

            const allowedTypes = [
                "image/jpeg",
                "image/png",
                "image/webp",
                "image/gif"
            ];

            if (!allowedTypes.includes(file.type)) {
                alert("Выберите JPG, PNG, WEBP или GIF.");
                fileInput.value = "";
                return;
            }

            if (file.size > 5 * 1024 * 1024) {
                alert("Размер изображения не должен превышать 5 МБ.");
                fileInput.value = "";
                return;
            }

            const reader = new FileReader();

            reader.onload = function(event) {
                selectedImage = event.target.result;
                preview.src = selectedImage;
                preview.style.display = "block";
                removeButton.hidden = false;
            };

            reader.readAsDataURL(file);
        });


        function removeImage() {
            selectedImage = null;
            fileInput.value = "";
            preview.src = "";
            preview.style.display = "none";
            removeButton.hidden = true;
        }


        async function sendMessage() {
            const input = document.getElementById("message");
            const button = document.getElementById("send");
            const chat = document.getElementById("chat");

            const text = input.value.trim();

            if ((!text && !selectedImage) || button.disabled) {
                return;
            }

            const userMessage = document.createElement("div");
            userMessage.className = "message user";
            userMessage.textContent = "Ты: " +
                (text || "Проанализируй изображение");

            chat.appendChild(userMessage);

            if (selectedImage) {
                const image = document.createElement("img");
                image.src = selectedImage;
                image.style.maxWidth = "200px";
                image.style.display = "block";
                image.style.borderRadius = "8px";
                chat.appendChild(image);
            }

            input.value = "";
            button.disabled = true;

            const imageToSend = selectedImage;
            removeImage();

            const loading = document.createElement("div");
            loading.className = "message ai";
            loading.textContent = "Агент анализирует...";
            chat.appendChild(loading);

            try {
                const response = await fetch("/chat", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({
                        message: text,
                        image: imageToSend
                    })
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
                loading.textContent =
                    "Ошибка соединения с сервером.";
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
    image_data = data.get("image")

    if not message and not image_data:
        return {"error": "Напиши сообщение или прикрепи изображение"}

    if client is None:
        return {"error": "API-ключ модели ещё не настроен"}

    try:
        if image_data:
            if not isinstance(image_data, str):
                return {"error": "Некорректное изображение"}

            if len(image_data) > 7_000_000:
                return {"error": "Изображение слишком большое"}

            if not image_data.startswith(
                ("data:image/jpeg;base64,",
                 "data:image/png;base64,",
                 "data:image/webp;base64,",
                 "data:image/gif;base64,")
            ):
                return {"error": "Неподдерживаемый формат изображения"}

            header, encoded = image_data.split(",", 1)

            try:
                base64.b64decode(encoded, validate=True)
            except Exception:
                return {"error": "Не удалось прочитать изображение"}

            user_content = [
                {
                    "type": "text",
                    "text": message or "Подробно проанализируй это изображение."
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data
                    }
                }
            ]

        else:
            user_content = message

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Ты универсальный ИИ-агент. "
                        "Отвечай полезно, точно и на русском языке. "
                        "Если получаешь изображение, анализируй "
                        "его содержимое внимательно и подробно."
                    )
                },
                {
                    "role": "user",
                    "content": user_content
                }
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
