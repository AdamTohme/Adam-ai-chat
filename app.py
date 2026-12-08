import os
from flask import Flask, request, jsonify
from openai import OpenAI

app = Flask(__name__, static_folder="static", static_url_path="")
client = OpenAI(
    api_key=os.environ.get("LLM_API_KEY", "missing"),
    base_url=os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
)

MODEL = os.environ.get("MODEL", "llama-3.3-70b-versatile")
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
SYSTEM = os.environ.get(
    "SYSTEM_PROMPT",
    "أنت مساعد ذكي ودود. أجب بلغة المستخدم، وبالعربية افتراضياً، بإيجاز ووضوح.",
)
MAX_TURNS = 20


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    if APP_PASSWORD and data.get("password") != APP_PASSWORD:
        return jsonify(error="كلمة المرور غير صحيحة."), 401
    msgs = [
        {"role": m["role"], "content": str(m["content"])[:4000]}
        for m in data.get("messages", [])
        if m.get("role") in ("user", "assistant") and m.get("content")
    ][-MAX_TURNS:]
    if not msgs or msgs[-1]["role"] != "user":
        return jsonify(error="رسالة غير صالحة."), 400
    try:
        r = client.chat.completions.create(
            model=MODEL,
            max_tokens=1000,
            messages=[{"role": "system", "content": SYSTEM}] + msgs,
        )
        return jsonify(reply=r.choices[0].message.content)
    except Exception as e:
        app.logger.exception("LLM error")
        return jsonify(error="خطأ: " + str(e)[:300]), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
