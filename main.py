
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

# Временная память сессий
sessions = {}

MAX_HISTORY = 12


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
                max-width: 750px;
                margin: 30px auto;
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

            button:disabled {
                opacity: 0.5;
                cursor: not-allowed;
            }

            .message {
                margin: 14px 0;
                white-space: pre-wrap;
                overflow-wrap: anywhere;
            }

            .user { color: #1558a6; }
            .ai { color: #16803c; }

            .model {
                color: #777;
                font-size: 12px;
                margin-top: 6px;
            }

            #preview {
                display: none;
                max-width: 220px;
                max-height: 220px;
                margin-top: 12px;
                border-radius: 10px;
            }

            .attachment {
                margin-top: 15px;
                padding: 12px;
                background: white;
                border-radius: 10px;
            }

            #remove {
                display: none;
                margin-top: 8px;
            }

            .toolbar {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-top: 12px;
                gap: 10px;
            }

            .hint {
                color: #777;
                font-size: 12px;
                margin-top: 8px;
            }

            .chat-image {
                display: block;
                max-width: 220px;
                max-height: 220px;
                border-radius: 8px;
                margin-top: 8px;
            }
        </style>
    </head>

    <body>

        <h2>Universal AI Agent</h2>

        <div id="chat"></div>

        <div class="attachment">

            <label for="file">
                <b>Прикрепить изображение</b>
            </label>

            <br>

            <input
                type="file"
                id="file"
                accept="image/jpeg,image/png,image/webp,image/gif"
            >

            <br>

            <img id="preview" alt="Предпросмотр">

            <br>

            <button id="remove" onclick="removeImage()">
                Удалить изображение
            </button>

            <div class="hint">
                JPG, PNG, WEBP или GIF. Максимум 5 МБ.
            </div>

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

        <div class="toolbar">
            <span class="hint">История текущей сессии</span>

            <button onclick="clearChat()">
                Очистить чат
            </button>
        </div>

        <script>

        let selectedImage = null;

        const input = document.getElementById("message");
        const button = document.getElementById("send");
        const chat = document.getElementById("chat");
        const fileInput = document.getElementById("file");
        const preview = document.getElementById("preview");
        const removeButton = document.getElementById("remove");

        // Отдельная сессия для этого браузера
        let sessionId = localStorage.getItem("agent_session_id");

        if (!sessionId) {
            sessionId = crypto.randomUUID();
            localStorage.setItem("agent_session_id", sessionId);
        }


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

                removeButton.style.display = "inline-block";
            };

            reader.readAsDataURL(file);

        });


        function removeImage() {

            selectedImage = null;

            fileInput.value = "";
            preview.src = "";

            preview.style.display = "none";
            removeButton.style.display = "none";

        }


        function addMessage(role, text, imageData = null, model = null) {

            const element = document.createElement("div");

            element.className = "message " + role;

            element.textContent =
                (role === "user" ? "Ты: " : "Агент: ") + text;

            chat.appendChild(element);

            if (imageData) {

                const image = document.createElement("img");

                image.src = imageData;
                image.className = "chat-image";

                chat.appendChild(image);

            }

            if (model) {

                const modelInfo = document.createElement("div");

                modelInfo.className = "model";
                modelInfo.textContent = "Модель: " + model;

                element.appendChild(modelInfo);

            }

            chat.scrollTop = chat.scrollHeight;

            return element;

        }


        async function sendMessage() {

            const text = input.value.trim();

            if ((!text && !selectedImage) || button.disabled) {
                return;
            }

            const imageToSend = selectedImage;

            addMessage(
                "user",
                text || "Проанализируй изображение",
                imageToSend
            );

            input.value = "";

            removeImage();

            button.disabled = true;

            const loading = document.createElement("div");

            loading.className = "message ai";
            loading.textContent = "Агент думает...";

            chat.appendChild(loading);

            try {

                const response = await fetch("/chat", {

                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify({

                        message: text,
                        image: imageToSend,
                        session_id: sessionId

                    })

                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.detail || "Ошибка сервера");
                }

                loading.textContent =
                    "Агент: " + (data.reply || data.error || "Нет ответа");

                if (data.model) {

                    const modelInfo = document.createElement("div");

                    modelInfo.className = "model";
                    modelInfo.textContent = "Модель: " + data.model;

                    loading.appendChild(modelInfo);

                }

            } catch (error) {

                loading.textContent =
                    "Ошибка: " + error.message;

            }

            button.disabled = false;

            chat.scrollTop = chat.scrollHeight;

        }


        async function clearChat() {

            if (!confirm("Очистить историю этого чата и забыть изображение?")) {
                return;
            }

            try {

                const response = await fetch("/clear", {

                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify({
                        session_id: sessionId
                    })

                });

                if (!response.ok) {
                    throw new Error("Не удалось очистить историю");
                }

                chat.innerHTML = "";

                removeImage();

                addMessage(
                    "ai",
                    "История очищена. Начнём новый разговор."
                );

            } catch (error) {

                alert(error.message);

            }

        }


        input.addEventListener("keydown", function(event) {

            if (event.key === "Enter") {
                sendMessage();
            }

        });

        </script>

    </body>
    </html>
    """


@app.post("/chat")
async def chat(data: dict):

    message = data.get("message", "").strip()
    image_data = data.get("image")
    session_id = data.get("session_id", "")

    if not isinstance(session_id, str) or not session_id or len(session_id) > 100:
        return {"error": "Некорректная сессия"}

    if not message and not image_data:
        return {"error": "Напиши сообщение или прикрепи изображение"}

    if client is None:
        return {"error": "API-ключ модели ещё не настроен"}

    session = sessions.setdefault(
        session_id,
        {
            "history": [],
            "last_image": None
        }
    )

    try:

        # Проверяем новое изображение
        if image_data:

            if not isinstance(image_data, str):
                return {"error": "Некорректное изображение"}

            if len(image_data) > 8_000_000:
                return {"error": "Изображение слишком большое"}

            allowed_prefixes = (
                "data:image/jpeg;base64,",
                "data:image/png;base64,",
                "data:image/webp;base64,",
                "data:image/gif;base64,"
            )

            if not image_data.startswith(allowed_prefixes):
                return {"error": "Неподдерживаемый формат изображения"}

            try:

                header, encoded = image_data.split(",", 1)

                base64.b64decode(encoded, validate=True)

            except Exception:
                return {"error": "Не удалось прочитать изображение"}

            # Запоминаем последнее изображение
            session["last_image"] = image_data


        # Формируем текущий запрос
        user_text = message or "Подробно проанализируй изображение."

        if session["last_image"]:

            current_content = [
                {
                    "type": "text",
                    "text": user_text
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": session["last_image"]
                    }
                }
            ]

        else:

            current_content = user_text


        # Собираем историю разговора
        messages = [

            {
                "role": "system",
                "content": (
                    "Ты универсальный ИИ-агент. "
                    "Отвечай полезно, точно и подробно на русском языке. "
                    "Учитывай историю разговора. "
                    "Если пользователь задаёт последующие вопросы "
                    "по ранее загруженному изображению, используй "
                    "изображение, переданное в текущем сообщении. "
                    "Не утверждай, что не видишь изображение, "
                    "если оно присутствует в текущем запросе. "
                    "Не выдумывай факты и отделяй предположения от наблюдений."
                )
            }

        ]

        messages.extend(session["history"])

        messages.append({
            "role": "user",
            "content": current_content
        })


        # Запрос к модели
        response = client.chat.completions.create(

            model=MODEL,

            messages=messages

        )

        reply = response.choices[0].message.content or ""

        actual_model = response.model


        # Сохраняем историю без повторного копирования изображения
        session["history"].append({

            "role": "user",
            "content": user_text

        })

        session["history"].append({

            "role": "assistant",
            "content": reply

        })

        # Оставляем последние 12 сообщений
        session["history"] = session["history"][-MAX_HISTORY:]


        return {

            "reply": reply,
            "model": actual_model

        }


    except Exception as e:

        print(
            f"MODEL API ERROR: {type(e).__name__}: {e}",
            flush=True
        )

        return {

            "error": "Ошибка API. Подробности смотри в Render → Logs."

        }


@app.post("/clear")
async def clear_chat(data: dict):

    session_id = data.get("session_id", "")

    if not isinstance(session_id, str) or not session_id or len(session_id) > 100:
        return {"error": "Некорректная сессия"}

    sessions.pop(session_id, None)

    return {"status": "cleared"}


@app.get("/health")
async def health():

    return {
        "status": "ok",
        "model": MODEL,
        "active_sessions": len(sessions)
    }
