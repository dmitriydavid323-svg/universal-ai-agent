
import os
import base64
import uuid
import re

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from openai import OpenAI


app = FastAPI(title="Universal AI Agent")

AI_API_KEY = os.getenv("AI_API_KEY")
AI_BASE_URL = os.getenv("AI_BASE_URL")
MODEL = os.getenv("AI_MODEL", "nvidia/nemotron-3.5-super-vl:free")

client = None

if AI_API_KEY:
    client = OpenAI(
        api_key=AI_API_KEY,
        base_url=AI_BASE_URL or None
    )


# Временная память сессий в оперативной памяти сервера.
# Каждая сессия имеет собственную историю и последнее изображение.
sessions = {}

SYSTEM_PROMPT = """
Ты — универсальный ИИ-агент.
Отвечай на русском языке, если пользователь не попросил другой язык.
Будь точным, объективным и полезным.
Не выдумывай факты. Если чего-то не знаешь — прямо скажи.
Учитывай предыдущие сообщения диалога.
Если пользователь задаёт вопрос о ранее загруженном изображении,
анализируй именно это изображение, которое передано в текущем запросе.
"""


def get_session(session_id):
    try:
        # Проверяем, что идентификатор является корректным UUID.
        session_id = str(uuid.UUID(session_id))
    except (ValueError, TypeError, AttributeError):
        return None

    if session_id not in sessions:
        sessions[session_id] = {
            "history": [],
            "last_image": None
        }

    return sessions[session_id]


def validate_image(image_data):
    if not isinstance(image_data, str):
        return False

    if len(image_data) > 8_000_000:
        return False

    match = re.match(
        r"^data:image/(jpeg|png|webp|gif);base64,(.+)$",
        image_data,
        re.DOTALL
    )

    if not match:
        return False

    try:
        decoded = base64.b64decode(match.group(2), validate=True)
        return len(decoded) <= 5 * 1024 * 1024
    except Exception:
        return False


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Universal AI Agent</title>

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: #101114;
    color: #eeeeee;
    font-family: Arial, sans-serif;
}

.container {
    max-width: 900px;
    margin: 0 auto;
    padding: 20px;
}

h1 {
    text-align: center;
    font-size: 25px;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #999;
    margin-bottom: 20px;
}

#chat {
    height: 65vh;
    min-height: 350px;
    overflow-y: auto;
    background: #191a20;
    border: 1px solid #30313a;
    border-radius: 12px;
    padding: 15px;
}

.message {
    margin: 12px 0;
    padding: 13px;
    border-radius: 10px;
    line-height: 1.5;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
}

.user {
    background: #263b55;
    margin-left: 10%;
}

.assistant {
    background: #292a32;
    margin-right: 5%;
}

.message img {
    display: block;
    max-width: 100%;
    max-height: 350px;
    margin-top: 10px;
    border-radius: 8px;
}

.model {
    color: #999;
    font-size: 12px;
    margin-top: 8px;
}

.controls {
    display: flex;
    gap: 8px;
    margin-top: 12px;
}

textarea {
    flex: 1;
    min-width: 0;
    min-height: 55px;
    max-height: 150px;
    resize: vertical;
    background: #202127;
    color: white;
    border: 1px solid #41424c;
    border-radius: 8px;
    padding: 12px;
    font-size: 15px;
}

button {
    border: none;
    border-radius: 8px;
    padding: 12px 17px;
    cursor: pointer;
    font-size: 14px;
}

#send {
    background: #3478d4;
    color: white;
}

#send:disabled {
    opacity: 0.5;
    cursor: wait;
}

#attach {
    background: #343640;
    color: white;
}

#remove {
    background: #713838;
    color: white;
    margin-top: 8px;
}

#imagePreview {
    display: none;
    margin-top: 12px;
    padding: 10px;
    background: #202127;
    border-radius: 8px;
}

#imagePreview img {
    max-width: 180px;
    max-height: 140px;
    display: block;
    border-radius: 6px;
    margin-bottom: 8px;
}

#status {
    color: #aaa;
    font-size: 13px;
    margin-top: 10px;
    min-height: 18px;
}

#imageStatus {
    color: #8fc5a0;
    font-size: 13px;
    margin-top: 8px;
}

.welcome {
    color: #aaa;
    text-align: center;
    padding: 35px 10px;
}
</style>
</head>

<body>
<div class="container">

<h1>Universal AI Agent</h1>
<div class="subtitle">Твой универсальный ИИ-помощник</div>

<div id="chat">
    <div class="welcome">
        Привет! Чем могу помочь?
        <br><br>
        Можно отправлять текст и изображения.
    </div>
</div>

<div id="imagePreview">
    <img id="preview" alt="Предпросмотр изображения">
    <div>Изображение выбрано</div>
    <button id="remove" onclick="removeImage()">Удалить изображение</button>
</div>

<div id="imageStatus"></div>

<div class="controls">
    <textarea id="message" placeholder="Напиши сообщение..."></textarea>
    <button id="send" onclick="sendMessage()">Отправить</button>
</div>

<div class="controls">
    <button id="attach" onclick="document.getElementById('file').click()">
        Прикрепить изображение
    </button>
    <input
        id="file"
        type="file"
        accept="image/jpeg,image/png,image/webp,image/gif"
        style="display:none"
        onchange="selectImage(event)"
    >
</div>

<div id="status"></div>

</div>

<script>
let sessionId = null;
let selectedImage = null;
let busy = false;

function getSessionId() {
    try {
        let id = localStorage.getItem("universal_agent_session");

        if (!id || !/^[0-9a-f-]{36}$/i.test(id)) {
            id = crypto.randomUUID();
            localStorage.setItem("universal_agent_session", id);
        }

        return id;
    } catch (error) {
        return crypto.randomUUID();
    }
}

sessionId = getSessionId();


function scrollChat() {
    const chat = document.getElementById("chat");
    chat.scrollTop = chat.scrollHeight;
}


function addMessage(role, text, model = null, image = null, hasImage = false) {
    const chat = document.getElementById("chat");

    const welcome = chat.querySelector(".welcome");
    if (welcome) {
        welcome.remove();
    }

    const message = document.createElement("div");
    message.className = "message " + role;

    const content = document.createElement("div");
    content.textContent = text || "";
    message.appendChild(content);

    if (image) {
        const img = document.createElement("img");
        img.src = image;
        img.alt = "Загруженное изображение";
        message.appendChild(img);
    } else if (hasImage && role === "user") {
        const label = document.createElement("div");
        label.textContent = "📷 Изображение было прикреплено";
        label.style.color = "#a9c8ee";
        message.appendChild(label);
    }

    if (model) {
        const modelInfo = document.createElement("div");
        modelInfo.className = "model";
        modelInfo.textContent = "Модель: " + model;
        message.appendChild(modelInfo);
    }

    chat.appendChild(message);
    scrollChat();
}


async function loadHistory() {
    try {
        const response = await fetch(
            "/history?session_id=" + encodeURIComponent(sessionId)
        );

        const data = await response.json();

        if (!response.ok || data.error) {
            document.getElementById("status").textContent =
                data.error || "Не удалось загрузить историю";
            return;
        }

        const chat = document.getElementById("chat");
        chat.innerHTML = "";

        if (!data.history || data.history.length === 0) {
            chat.innerHTML =
                '<div class="welcome">Привет! Чем могу помочь?</div>';
        } else {
            for (const item of data.history) {
                addMessage(
                    item.role,
                    item.content,
                    item.model || null,
                    null,
                    item.has_image || false
                );
            }
        }

        if (data.image_attached) {
            document.getElementById("imageStatus").textContent =
                "📷 Последнее изображение сохранено для следующих вопросов";
        }

    } catch (error) {
        document.getElementById("status").textContent =
            "Не удалось восстановить историю диалога";
    }
}


function selectImage(event) {
    const file = event.target.files[0];

    if (!file) return;

    const allowed = [
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/gif"
    ];

    if (!allowed.includes(file.type)) {
        alert("Поддерживаются JPG, PNG, WEBP и GIF.");
        event.target.value = "";
        return;
    }

    if (file.size > 5 * 1024 * 1024) {
        alert("Максимальный размер изображения — 5 МБ.");
        event.target.value = "";
        return;
    }

    const reader = new FileReader();

    reader.onload = function(e) {
        selectedImage = e.target.result;

        document.getElementById("preview").src = selectedImage;
        document.getElementById("imagePreview").style.display = "block";
        document.getElementById("imageStatus").textContent =
            "📷 Изображение готово. Оно останется доступным для следующих вопросов.";
    };

    reader.readAsDataURL(file);
}


async function removeImage() {
    selectedImage = null;

    document.getElementById("file").value = "";
    document.getElementById("imagePreview").style.display = "none";
    document.getElementById("imageStatus").textContent =
        "Изображение удаляется из текущей сессии...";

    try {
        const response = await fetch("/clear-image", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({session_id: sessionId})
        });

        const data = await response.json();

        if (data.success) {
            document.getElementById("imageStatus").textContent =
                "Изображение удалено. Можно прикрепить другое.";
        } else {
            document.getElementById("imageStatus").textContent =
                data.error || "Не удалось удалить изображение";
        }

    } catch (error) {
        document.getElementById("imageStatus").textContent =
            "Ошибка удаления изображения";
    }
}


async function sendMessage() {
    if (busy) return;

    const input = document.getElementById("message");
    const text = input.value.trim();

    if (!text && !selectedImage) return;

    busy = true;

    const sendButton = document.getElementById("send");
    const status = document.getElementById("status");

    sendButton.disabled = true;
    status.textContent = "Агент думает...";

    const imageToSend = selectedImage;

    addMessage("user", text || "Проанализируй изображение.", null, imageToSend);

    input.value = "";

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
                session_id: sessionId,
                message: text,
                image: imageToSend
            })
        });

        const data = await response.json();

        if (!response.ok || data.error) {
            addMessage("assistant", data.error || "Ошибка сервера");
        } else {
            addMessage("assistant", data.reply, data.model || null);

            document.getElementById("imageStatus").textContent =
                data.image_attached
                ? "📷 Изображение сохранено. Можешь задавать вопросы о нём."
                : "";
        }

    } catch (error) {
        addMessage("assistant", "Не удалось связаться с сервером: " + error.message);
    }

    status.textContent = "";
    sendButton.disabled = false;
    busy = false;
    input.focus();
}


document.getElementById("message").addEventListener("keydown", function(event) {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
});


loadHistory();
</script>

</body>
</html>
"""


@app.get("/history")
async def history(session_id: str):
    session = get_session(session_id)

    if session is None:
        return {"error": "Некорректная сессия"}

    return {
        "history": session["history"],
        "image_attached": session["last_image"] is not None
    }


@app.post("/clear-image")
async def clear_image(data: dict):
    session = get_session(data.get("session_id"))

    if session is None:
        return {"error": "Некорректная сессия"}

    session["last_image"] = None

    return {"success": True}


@app.post("/chat")
async def chat(data: dict):
    if client is None:
        return {
            "error": "Не настроен API-ключ. Проверь переменные окружения Render."
        }

    session = get_session(data.get("session_id"))

    if session is None:
        return {"error": "Некорректная сессия. Обнови страницу приложения."}

    message = data.get("message", "")
    if not isinstance(message, str):
        message = ""

    message = message.strip()

    image_data = data.get("image")

    if image_data:
        if not validate_image(image_data):
            return {
                "error": "Изображение некорректно или превышает допустимый размер 5 МБ."
            }

        session["last_image"] = image_data

    if not message and not session["last_image"]:
        return {"error": "Напиши сообщение или прикрепи изображение."}

    if not message:
        message = "Подробно проанализируй прикреплённое изображение."

    try:
        # Берём предыдущие сообщения текущей сессии.
        api_messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        for item in session["history"]:
            api_messages.append({
                "role": item["role"],
                "content": item["content"]
            })

        # При каждом вопросе снова передаём последнее изображение,
        # если пользователь его ещё не удалил или не заменил.
        if session["last_image"]:
            user_content = [
                {"type": "text", "text": message},
                {
                    "type": "image_url",
                    "image_url": {"url": session["last_image"]}
                }
            ]
        else:
            user_content = message

        api_messages.append({
            "role": "user",
            "content": user_content
        })

        response = client.chat.completions.create(
            model=MODEL,
            messages=api_messages
        )

        reply = response.choices[0].message.content

        if not reply:
            reply = "Модель вернула пустой ответ."

        actual_model = response.model

        # Сохраняем историю только после успешного ответа.
        session["history"].append({
            "role": "user",
            "content": message,
            "has_image": session["last_image"] is not None
        })

        session["history"].append({
            "role": "assistant",
            "content": reply,
            "model": actual_model
        })

        # Оставляем последние 20 сообщений — примерно 10 обменов.
        session["history"] = session["history"][-20:]

        return {
            "reply": reply,
            "model": actual_model,
            "image_attached": session["last_image"] is not None
        }

    except Exception as e:
        print("MODEL API ERROR:", repr(e))

        return {
            "error": "Ошибка обращения к модели. Подробности смотри в Render → Logs."
        }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": MODEL,
        "api_configured": client is not None
    }
