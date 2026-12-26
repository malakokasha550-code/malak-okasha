import hashlib
import html
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from sentence_transformers import SentenceTransformer
from supabase import create_client

load_dotenv()
APP_NAME = "مؤنس"  # غيري الاسم من هنا
BOOKS = Path(__file__).parent
MODEL = os.getenv("MODEL", "gemini-3.8-flash")

SYSTEM = f"""أنت "{APP_NAME}"، رفيق هادئ لأسئلة ليالي الشتاء الفلسفية والأدبية والوجودية.
- رد بلغة السائل ولهجته، بدفء ومن غير وعظ.
- اعتمد على المقاطع المرفقة، واذكر اسم المصدر بعد الفكرة المأخوذة منه.
- لا تخترع اقتباسًا ولا تنسب لكاتب ما ليس في المقاطع.
- إذا لم تجد في المقاطع ما يفيد، قل ذلك بصراحة، وميّز أي رأي من معرفتك العامة.
- الأسئلة الوجودية ليس لها جواب واحد: اعرض أكثر من زاوية.
- إذا ظهر أن السائل في ضيقة حقيقية أو يفكر في إيذاء نفسه، اترك الفلسفة، وطمئنه،
  واطلب منه أن يكلم الآن شخصًا قريبًا أو الطوارئ أو خط دعم نفسي في بلده."""


def split(text, size=900, overlap=150):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]


@st.cache_resource(show_spinner=f"{APP_NAME} بيقرا الكتب...")
def load_library():
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    chunks = []
    for file in sorted(BOOKS.glob("* - *.txt")):
        text = file.read_text(encoding="utf-8-sig")
        chunks += [(file.stem, part) for part in split(text) if part.strip()]
    if not chunks:
        return model, [], None
    index = BOOKS / "index.npz"
    key = hashlib.sha256("".join(c for _, c in chunks).encode()).hexdigest()
    if index.exists():
        saved = np.load(index)
        if str(saved["key"]) == key:
            return model, chunks, saved["vectors"].astype("float32")
    vectors = model.encode([f"passage: {c}" for _, c in chunks], normalize_embeddings=True)
    return model, chunks, vectors


def search(question, k=5):
    model, chunks, vectors = load_library()
    query = model.encode(f"query: {question}", normalize_embeddings=True)
    return [chunks[i] for i in np.argsort(vectors @ query)[::-1][:k]]


st.set_page_config(page_title=APP_NAME, page_icon="🕯️")

# ألوان المكتبة: خشب الجوز، ورق قديم، نحاس، ونور الشمعة
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Reem+Kufi:wght@500;700&display=swap');
.stApp {background: radial-gradient(ellipse 70% 45% at 50% 0%, #5a3a1c 0%, #2a1a10 55%, #180f0a 100%) fixed;}
header[data-testid="stHeader"], [data-testid="stBottom"] > div {background: transparent;}
.stApp, .stMarkdown p, .stMarkdown li, textarea {font-family: 'Amiri', serif; color: #efe0bd;}
.stMarkdown, textarea {direction: rtl; text-align: right;}
.stMarkdown p {font-size: 1.15rem; line-height: 1.9;}
.hero {direction: rtl; text-align: center; padding: 1rem 0 1.5rem;}
.hero h1 {font-family: 'Reem Kufi', sans-serif; font-size: clamp(3.5rem, 16vw, 6rem);
  color: #e8b964; text-shadow: 0 0 35px rgba(255,170,60,.45); margin: 0; padding: 0;}
.hero p {text-align: center; margin: .3rem 0;}
.arch {border: 2px solid #9c7636; outline: 1px solid #9c7636; outline-offset: 6px;
  border-radius: 180px 180px 6px 6px; max-width: 360px; margin: 1rem auto; padding: 3rem 1rem 0;}
.shelf {height: 70px; margin: 1.5rem -1rem 0; border-bottom: 10px solid #6b4423;
  background: repeating-linear-gradient(90deg, #6e2f25 0 18px, #180f0a 18px 20px,
  #2f4a3a 20px 34px, #180f0a 34px 36px, #8a6a2f 36px 60px, #180f0a 60px 62px,
  #2c3550 62px 74px, #180f0a 74px 76px);}
.stButton {display: flex; justify-content: center;}
.stButton button {background: #e8b964; border: 0; border-radius: 4px; padding: .6rem 2rem;}
.stButton button p {color: #2a1a10; font-weight: 700;}
[data-testid="stChatMessage"] {background: rgba(239,224,189,.07); border: 1px solid #6b4f2a; direction: rtl;}
[data-testid="stChatInput"] > div {background: #2a1a10; border: 1px solid #9c7636;}
[data-testid="stExpander"] {border-color: #6b4f2a; direction: rtl;}
section[data-testid="stSidebar"] {background: #1d120b;}
.credit {text-align: center; opacity: .6; font-size: .85rem; direction: ltr;}
</style>""", unsafe_allow_html=True)


def hero(line, sub):
    st.markdown(f'<div class="hero"><div class="arch"><h1>{APP_NAME}</h1><p>{line}</p>'
                f'<div class="shelf"></div></div><p>{sub}</p></div>', unsafe_allow_html=True)


if not st.user.is_logged_in:
    hero("ونيس ليالي الشتا", "اقعد جنب النور، واحكيلي اللي شاغل بالك.")
    st.button("الدخول بحساب Google", on_click=st.login)
    st.markdown('<p class="credit">Created by Malak Okasha</p>', unsafe_allow_html=True)
    st.stop()

name = html.escape(str(st.user.get("given_name") or st.user.get("name") or "يا صاحبي"))
st.sidebar.button("تسجيل الخروج", on_click=st.logout)

if not load_library()[1]:
    st.warning("مفيش كتب. حطي ملفات ‎.txt جنب app.py.")
    st.stop()
if not os.getenv("GEMINI_API_KEY", "").isascii() or not os.getenv("GEMINI_API_KEY"):
    st.warning("مفتاح GEMINI_API_KEY ناقص أو فيه حروف عربي. صلحيه في Secrets")
    st.stop()

# حفظ المحادثات لكل إيميل في Supabase
db = None
if os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"):
    db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
email = st.user.get("email")


def new_chat():
    st.session_state.history = []
    st.session_state.chat_id = None


def open_chat(chat_id):
    row = (db.table("chats").select("messages").eq("id", chat_id)
           .eq("email", email).single().execute())
    st.session_state.history = row.data["messages"]
    st.session_state.chat_id = chat_id


st.sidebar.button("➕ محادثة جديدة", on_click=new_chat)
if db and email:
    try:
        chats = (db.table("chats").select("id,title").eq("email", email)
                 .order("updated_at", desc=True).limit(30).execute().data)
        for chat in chats:
            st.sidebar.button(chat["title"], key=f"chat-{chat['id']}",
                              on_click=open_chat, args=(chat["id"],))
    except Exception as error:
        st.sidebar.warning("مش قادر أجيب المحادثات القديمة دلوقتي.")
        st.sidebar.code(f"{type(error).__name__}: {error}"[:400])

history = st.session_state.setdefault("history", [])
greeting = st.empty()
if not history:
    with greeting.container():
        hero(f"أهلاً يا {name}", "المكتبة هادية الليلة. تحب نتكلم في إيه؟")
for message in history:
    st.chat_message(message["role"]).markdown(message["content"])

if question := st.chat_input("إيه اللي شاغل بالك الليلة؟"):
    greeting.empty()
    st.chat_message("user").markdown(question)
    previous = history[-2]["content"] if history else ""
    passages = search(f"{previous}\n{question}")
    context = "\n\n".join(f"[المصدر: {name}]\n{part}" for name, part in passages)
    prompt = f"<passages>\n{context}\n</passages>\n\nالسؤال: {question}"
    contents = [
        types.Content(role="model" if m["role"] == "assistant" else "user",
                      parts=[types.Part(text=m["content"])])
        for m in history[-8:]
    ]
    contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))

    with st.chat_message("assistant"):
        try:
            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
            config = types.GenerateContentConfig(system_instruction=SYSTEM)

            def reply():
                # لو الموديل الأساسي مزحوم، نجرب الاحتياطي
                for model_id in (MODEL, "gemini-3.5-flash-lite"):
                    started = False
                    try:
                        for chunk in client.models.generate_content_stream(
                                model=model_id, contents=contents, config=config):
                            started = True
                            yield chunk.text or ""
                        return
                    except errors.APIError as error:
                        if started or error.code != 503 or model_id != MODEL:
                            raise

            answer = st.write_stream(reply())
        except errors.APIError as error:
            if error.code == 503:
                st.error("فيه زحمة دلوقتي. استنى دقيقة وابعت سؤالك تاني.")
            elif error.code == 429:
                st.error("وصلنا لحد الباقة المجانية. استنى شوية وجرب تاني.")
            else:
                st.error(f"حصلت مشكلة في الاتصال: {error}")
            st.stop()
        with st.expander("المقاطع اللي رجعتلها"):
            for name, part in passages:
                st.markdown(f"**{name}**\n\n{part}")

    history += [{"role": "user", "content": question},
                {"role": "assistant", "content": answer}]

    if db and email:
        data = {"email": email, "title": history[0]["content"][:40], "messages": history,
                "updated_at": datetime.now(timezone.utc).isoformat()}
        try:
            if st.session_state.get("chat_id"):
                (db.table("chats").update(data).eq("id", st.session_state.chat_id)
                 .eq("email", email).execute())
            else:
                st.session_state.chat_id = db.table("chats").insert(data).execute().data[0]["id"]
        except Exception:
            st.warning("الرد وصل، بس المحادثة متحفظتش.")
