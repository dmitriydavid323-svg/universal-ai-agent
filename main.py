
import os
import base64
import uuid
import re
import json
import asyncio

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from openai import OpenAI


app = FastAPI(title="Universal AI Agent")

AI_API_KEY = os.getenv("AI_API_KEY")
AI_BASE_URL = os.getenv("AI_BASE_URL")
MODEL = os.getenv("AI_MODEL", "nvidia/nemotron-3.5-super-vl:free")
LOCAL_AGENT_TOKEN = os.getenv("LOCAL_AGENT_TOKEN")

client = None

if AI_API_KEY:
    client = OpenAI(
        api_key=AI_API_KEY,
        base_url=AI_BASE_URL or None
    )

sessions = {}

# Подключённый локальный помощник
local_agent = None
local_agent_lock = asyncio.Lock()
pending_requests = {}


SYSTEM_PROMPT = """
Ты — Universal AI Agent, универсальный ИИ-агент.

Отвечай на русском языке, если пользователь не попросил другой язык.
Будь точным, объективным и полезным.
Не выдумывай факты.

У тебя есть возможность управлять локальным помощником Windows.
Если пользователь просит изучить компьютер, искать файлы или анализировать
диски, используй доступные инструменты.

Не утверждай, что выполнил действие, если инструмент не вернул результат.

На первом этапе разрешены только чтение, поиск и анализ.
Не пытайся перемещать, переименовывать или удалять файлы.
Не проси пользователя выполнять команды вручную, если можешь
воспользоваться локальным помощником.

Если компьютер не подключён, прямо сообщи об этом.
"""


# Инструменты, которые ИИ может вызывать самостоятельно.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_drives",
            "description": "Получить список дисков компьютера Windows.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_scan_overview",
            "description": (
                "Получить общую информацию о ранее созданном отчёте "
                "сканирования компьютера: количество файлов, папок, "
                "общий размер и другие показатели."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "Найти файлы на компьютере по имени или части имени. "
                "Поиск выполняется локальным помощником."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Имя файла или часть имени."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Максимальное число результатов."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_file_info",
            "description": (
                "Получить подробную информацию о конкретном файле "
                "по его полному пути."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Полный путь к файлу Windows."
                    }
                },
                "required": ["path"]
            }
        }
    }
]


def get_session(session_id):
    try:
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


async def call_local_agent(tool_name, arguments):
    global local_agent

    if local_agent is None:
        return {
            "error": "Компьютер не подключён к локальному помощнику."
        }

    request_id = str(uuid.uuid4())
    future = asyncio.get_running_loop().create_future()

    pending_requests[request_id] = future

    try:
        async with local_agent_lock:
            if local_agent is None:
                return {"error": "Локальный помощник отключён."}

            await local_agent.send_json({
                "type": "tool_call",
                "request_id": request_id,
                "tool": tool_name,
                "arguments": arguments
            })

        result = await asyncio.wait_for(future, timeout=120)

        return result

    except asyncio.TimeoutError:
        return {"error": "Локальный помощник не ответил за 120 секунд."}

    except Exception as e:
        print("LOCAL AGENT ERROR:", repr(e))
        return {"error": "Ошибка связи с локальным помощником."}

    finally:
        pending_requests.pop(request_id, None)


@app.websocket("/agent/connect")
async def agent_connect(websocket: WebSocket):
    global local_agent

    token = websocket.query_params.get("token")

    if (
        not LOCAL_AGENT_TOKEN
        or not token
        or token != LOCAL_AGENT_TOKEN
    ):
        await websocket.close(code=1008)
        return

    await websocket.accept()

    async with local_agent_lock:
        if local_agent is not None:
            try:
                await local_agent.close()
            except Exception:
                pass

        local_agent = websocket

    print("LOCAL AGENT CONNECTED")

    try:
        await websocket.send_json({
            "type": "connected",
            "message": "Локальный помощник подключён."
        })

        while True:
            data = await websocket.receive_json()

            if data.get("type") == "tool_result":
                request_id = data.get("request_id")
                future = pending_requests.get(request_id)

                if future and not future.done():
                    future.set_result(data.get("result", {}))

    except WebSocketDisconnect:
        print("LOCAL AGENT DISCONNECTED")

    except Exception as e:
        print("WEBSOCKET ERROR:", repr(e))

    finally:
        async with local_agent_lock:
            if local_agent is websocket:
                local_agent = None

        for future in list(pending_requests.values()):
            if not future.done():
                future.set_result({
                    "error": "Локальный помощник отключился."
                })


async def run_agent(api_messages):
    for _ in range(8):
        response = client.chat.completions.create(
            model=MODEL,
            messages=api_messages,
            tools=TOOLS,
            tool_choice="auto"
        )

        assistant_message = response.choices[0].message

        if not assistant_message.tool_calls:
            return assistant_message.content or "Модель вернула пустой ответ."

        api_messages.append(
            assistant_message.model_dump(exclude_none=True)
        )

        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name

            try:
                arguments = json.loads(
                    tool_call.function.arguments or "{}"
                )
            except Exception:
                arguments = {}

            if tool_name in {
                "list_drives",
                "get_scan_overview",
                "search_files",
                "get_file_info"
            }:
                result = await call_local_agent(
                    tool_name,
                    arguments
                )
            else:
                result = {"error": "Неизвестный инструмент."}

            api_messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    result,
                    ensure_ascii=False,
                    default=str
                )
            })

    return "Превышено максимальное количество последовательных вызовов инструментов."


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
* { box-sizing: border-box; }
body {
    margin: 0;
    background: #101114;
    color: #eee;
    font-family: Arial, sans-serif;
}
.container {
    max-width: 900px;
    margin: auto;
    padding: 20px;
}
h1 { text-align: center; font-size: 25px; }
.subtitle {
    text-align: center;
    color: #999;
    margin-bottom: 12px;
}
#connection {
    text-align: center;
    color: #aaa;
    font-size: 13px;
    margin-bottom: 15px;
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
.user { background: #263b55; margin-left: 10%; }
.assistant { background: #292a32; margin-right: 5%; }
.message img {
    display: block;
    max-width: 100%;
    max-height: 350px;
    margin-top: 10px;
    border-radius: 8px;
}
.model { color: #999; font-size: 12px; margin-top: 8px; }
.controls { display: flex; gap: 8px; margin-top: 12px; }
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
#send { background: #3478d4; color: white; }
#send:disabled { opacity: .5; cursor: wait; }
#attach { background: #343640; color: white; }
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
    margin-bottom: 8px;
}
#status, #imageStatus {
    font-size: 13px;
    margin-top: 10px;
    min-height: 18px;
    color: #aaa;
}
.welcome { color: #aaa; text-align: center; padding: 35px 10px; }
</style>
</head>
<body>
<div class="container">
<h1>Universal AI Agent</h1>
<div class="subtitle">Твой универсальный ИИ-помощник</div>
<div id="connection">Проверка подключения компьютера...</div>

<div id="chat">
<div class="welcome">Привет! Чем могу помочь?</div>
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
<input id="file" type="file"
accept="image/jpeg,image/png,image/webp,image/gif"
style="display:none" onchange="selectImage(event)">
</div>

<div id="status"></div>
</div>

<script>
let sessionId;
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
    } catch (e) {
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
    if (welcome) welcome.remove();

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
        message.appendChild(label);
    }

    if (model) {
        const info = document.createElement("div");
        info.className = "model";
        info.textContent = "Модель: " + model;
        message.appendChild(info);
    }

    chat.appendChild(message);
    scrollChat();
}

async function checkConnection() {
    try {
        const response = await fetch("/agent/status");
        const data = await response.json();
        document.getElementById("connection").textContent =
            data.connected
            ? "🟢 Компьютер подключён"
            : "⚪ Компьютер пока не подключён";
    } catch (e) {
        document.getElementById("connection").textContent =
            "Не удалось проверить подключение компьютера";
    }
}

async function loadHistory() {
    try {
        const response = await fetch(
            "/history?session_id=" + encodeURIComponent(sessionId)
        );
        const data = await response.json();

        if (!response.ok || data.error) return;

        const chat = document.getElementById("chat");
        chat.innerHTML = "";

        if (!data.history || data.history.length === 0) {
            chat.innerHTML = '<div class="welcome">Привет! Чем могу помочь?</div>';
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
                "📷 Последнее изображение сохранено";
        }
    } catch (e) {
        document.getElementById("status").textContent =
            "Не удалось восстановить историю диалога";
    }
}

function selectImage(event) {
    const file = event.target.files[0];
    if (!file) return;

    const allowed = [
        "image/jpeg", "image/png", "image/webp", "image/gif"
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
            "📷 Изображение готово";
    };
    reader.readAsDataURL(file);
}

async function removeImage() {
    selectedImage = null;
    document.getElementById("file").value = "";
    document.getElementById("imagePreview").style.display = "none";

    try {
        const response = await fetch("/clear-image", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({session_id: sessionId})
        });
        const data = await response.json();

        document.getElementById("imageStatus").textContent =
            data.success ? "Изображение удалено" : "Не удалось удалить изображение";
    } catch (e) {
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
    const button = document.getElementById("send");
    button.disabled = true;
    document.getElementById("status").textContent = "Агент думает...";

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
                data.image_attached ? "📷 Изображение сохранено" : "";
        }
    } catch (e) {
        addMessage("assistant", "Не удалось связаться с сервером: " + e.message);
    }

    document.getElementById("status").textContent = "";
    button.disabled = false;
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
checkConnection();
setInterval(checkConnection, 10000);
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


@app.get("/agent/status")
async def agent_status():
    return {"connected": local_agent is not None}


@app.post("/chat")
async def chat(data: dict):
    if client is None:
        return {"error": "Не настроен API-ключ."}

    session = get_session(data.get("session_id"))

    if session is None:
        return {"error": "Некорректная сессия."}

    message = data.get("message", "")

    if not isinstance(message, str):
        message = ""

    message = message.strip()
    image_data = data.get("image")

    if image_data:
        if not validate_image(image_data):
            return {"error": "Некорректное изображение или превышен лимит 5 МБ."}
        session["last_image"] = image_data

    if not message and not session["last_image"]:
        return {"error": "Напиши сообщение или прикрепи изображение."}

    if not message:
        message = "Подробно проанализируй прикреплённое изображение."

    try:
        api_messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        for item in session["history"]:
            api_messages.append({
                "role": item["role"],
                "content": item["content"]
            })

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

        reply = await run_agent(api_messages)

        actual_model = MODEL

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

        session["history"] = session["history"][-20:]

        return {
            "reply": reply,
            "model": actual_model,
            "image_attached": session["last_image"] is not None
        }

    except Exception as e:
        print("MODEL API ERROR:", repr(e))

        return {
            "error": (
                "Ошибка обращения к модели или инструментам. "
                "Подробности смотри в Render → Logs."
            )
        }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": MODEL,
        "api_configured": client is not None,
        "local_agent_connected": local_agent is not None
    }
