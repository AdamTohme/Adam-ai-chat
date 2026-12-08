import os, re, json, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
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

ARAB = {"DZ","SA","AE","EG","IQ","SY","LB","JO","PS","KW","QA","BH","OM","YE","LY","TN","MA","SD","MR","SO","DJ","KM"}
CUR = {"DZ":"DZD","SA":"SAR","AE":"AED","EG":"EGP","IQ":"IQD","SY":"SYP","LB":"LBP","JO":"JOD","PS":"ILS",
       "KW":"KWD","QA":"QAR","BH":"BHD","OM":"OMR","YE":"YER","LY":"LYD","TN":"TND","MA":"MAD","SD":"SDG",
       "MR":"MRU","SO":"SOS","DJ":"DJF","KM":"KMF","TR":"TRY","US":"USD","GB":"GBP","CA":"CAD",
       "FR":"EUR","DE":"EUR","ES":"EUR","IT":"EUR","NL":"EUR","BE":"EUR"}
SHOW = ["USD","EUR","GBP","SAR","AED","EGP","TRY","KWD","QAR","JOD","MAD","TND","DZD"]


def http(url, timeout=8):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def local_currency(cc):
    if cc in CUR:
        return CUR[cc]
    try:
        d = json.loads(http("https://restcountries.com/v3.1/alpha/" + cc + "?fields=currencies"))
        d = d[0] if isinstance(d, list) else d
        return next(iter(d["currencies"]))
    except Exception:
        return None


def get_rates():
    return json.loads(http("https://open.er-api.com/v6/latest/USD"))["rates"]


def get_gold():
    return float(json.loads(http("https://api.gold-api.com/price/XAU"))["price"])


def get_news(cc):
    hl = "ar" if cc in ARAB else "en"
    root = ET.fromstring(http("https://news.google.com/rss?hl=" + hl + "&gl=" + cc + "&ceid=" + cc + ":" + hl))
    out = []
    for it in root.iter("item"):
        t = it.findtext("title")
        if t:
            out.append(t)
        if len(out) == 8:
            break
    return out


def safe(f):
    try:
        return f.result() if f else None
    except Exception:
        return None


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/market")
def market():
    cc = request.args.get("cc", "").upper()
    want = request.args.get("want", "")
    if not re.fullmatch(r"[A-Z]{2}", cc):
        return jsonify(error="bad country"), 400
    cur = local_currency(cc)
    out = {"country": cc, "currency": cur}
    with ThreadPoolExecutor(3) as ex:
        f_rates = ex.submit(get_rates) if ("c" in want or "g" in want) else None
        f_gold = ex.submit(get_gold) if "g" in want else None
        f_news = ex.submit(get_news, cc) if "n" in want else None
        rates, gold, news = safe(f_rates), safe(f_gold), safe(f_news)
    if rates and cur in rates:
        local = rates[cur]
        if "c" in want:
            out["rates"] = {k: round(local / rates[k], 4) for k in SHOW if k in rates and k != cur}
        if gold:
            g24 = gold / 31.1035 * local
            out["gold"] = {
                "usd_per_ounce": round(gold, 2),
                "g24": round(g24, 2),
                "g21": round(g24 * 21 / 24, 2),
                "g18": round(g24 * 18 / 24, 2),
            }
    if news:
        out["news"] = news
    return jsonify(out)


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    if APP_PASSWORD and data.get("password") != APP_PASSWORD:
        return jsonify(error="كلمة المرور غير صحيحة."), 401
    msgs = [
        {"role": m["role"], "content": str(m["content"])[:6000]}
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
    @app.post("/api/transcribe")
def transcribe():
    data = request.get_json(silent=True) or {}
    if APP_PASSWORD and data.get("password") != APP_PASSWORD:
        return jsonify(error="كلمة المرور غير صحيحة."), 401
    audio = data.get("audio", "")
    if not audio or len(audio) > 4000000:
        return jsonify(error="التسجيل فارغ أو طويل جداً."), 400
    lang = "Arabic" if data.get("lang") == "ar" else "English"
    prompt = (
        "Transcribe the speech in this audio exactly as spoken. The speaker most likely uses "
        + lang
        + " but may mix languages. Reply with the transcript text only, with no quotes, notes or translation. "
        "If there is no intelligible speech, reply with an empty string."
    )
    try:
        r = client.chat.completions.create(
            model=os.environ.get("STT_MODEL", MODEL),
            max_tokens=500,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}},
                ],
            }],
        )
        return jsonify(text=(r.choices[0].message.content or "").strip())
    except Exception as e:
        app.logger.exception("STT error")
        return jsonify(error="تعذّر تحويل الصوت: " + str(e)[:200]), 500
