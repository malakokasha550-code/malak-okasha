import os
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from sentence_transformers import SentenceTransformer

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
    vectors = model.encode([f"passage: {c}" for _, c in chunks], normalize_embeddings=True)
    return model, chunks, vectors


def search(question, k=5):
    model, chunks, vectors = load_library()
    query = model.encode(f"query: {question}", normalize_embeddings=True)
    return [chunks[i] for i in np.argsort(vectors @ query)[::-1][:k]]


st.set_page_config(page_title=APP_NAME, page_icon="🕯️")
st.markdown("<style>.stMarkdown, textarea {direction: rtl; text-align: right;}</style>",
            unsafe_allow_html=True)
st.caption("Created by Malak Okasha")
st.title(f"🕯️ {APP_NAME}")
st.caption("لأسئلة ليالي الشتا")

if not st.user.is_logged_in:
    st.write("سجلي دخولك علشان تبدأي الكلام.")
    st.button("الدخول بحساب Google", on_click=st.login)
    st.stop()
st.sidebar.write(f"أهلاً {st.user.get('name', '')}")
st.sidebar.button("تسجيل الخروج", on_click=st.logout)

if not load_library()[1]:
    st.warning("حطي كتاب واحد على الأقل بصيغة ‎.txt في فولدر books وبعدين أعيدي التشغيل.")
    st.stop()
if not os.getenv("GEMINI_API_KEY", "").isascii() or not os.getenv("GEMINI_API_KEY"):
    st.warning("مفتاح GEMINI_API_KEY ناقص أو فيه حروف عربي. صلحيه في Secrets")
    st.stop()

history = st.session_state.setdefault("history", [])
for message in history:
    st.chat_message(message["role"]).markdown(message["content"])

if question := st.chat_input("إيه اللي شاغل بالك الليلة؟"):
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
            stream = client.models.generate_content_stream(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=SYSTEM),
            )
            answer = st.write_stream(chunk.text or "" for chunk in stream)
        except errors.APIError as error:
            if error.code == 429:
                st.error("وصلنا لحد الباقة المجانية. استنى شوية وجرب تاني.")
            else:
                st.error(f"حصلت مشكلة في الاتصال: {error}")
            st.stop()
        with st.expander("المقاطع اللي رجعتلها"):
            for name, part in passages:
                st.markdown(f"**{name}**\n\n{part}")

    history += [{"role": "user", "content": question},
                {"role": "assistant", "content": answer}]
