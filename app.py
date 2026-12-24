import os
from pathlib import Path

import anthropic
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
BOOKS = Path(__file__).parent / "books"
MODEL = os.getenv("MODEL", "claude-sonnet-5-6")

SYSTEM = """أنت "ونيس"، رفيق هادئ لأسئلة ليالي الشتاء الفلسفية والأدبية والوجودية.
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


@st.cache_resource(show_spinner="ونيس بيقرا الكتب...")
def load_library():
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    chunks = []
    for file in sorted(BOOKS.glob("*.txt")):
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


st.set_page_config(page_title="ونيس", page_icon="🕯️")
st.markdown("<style>.stMarkdown, textarea {direction: rtl; text-align: right;}</style>",
            unsafe_allow_html=True)
st.caption("Created by Malak Okasha")
st.title("🕯️ ونيس")
st.caption("لأسئلة ليالي الشتا")

if not load_library()[1]:
    st.warning("حطي كتاب واحد على الأقل بصيغة ‎.txt في فولدر books وبعدين أعيدي التشغيل.")
    st.stop()
if not os.getenv("ANTHROPIC_API_KEY"):
    st.warning("ضيفي ANTHROPIC_API_KEY في ملف ‎.env")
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
    messages = history[-8:] + [{"role": "user", "content": prompt}]

    with st.chat_message("assistant"):
        try:
            with anthropic.Anthropic().messages.stream(
                model=MODEL, max_tokens=4000, system=SYSTEM, messages=messages
            ) as stream:
                answer = st.write_stream(stream.text_stream)
        except anthropic.APIError as error:
            st.error(f"حصلت مشكلة في الاتصال: {error}")
            st.stop()
        with st.expander("المقاطع اللي رجعتلها"):
            for name, part in passages:
                st.markdown(f"**{name}**\n\n{part}")

    history += [{"role": "user", "content": question},
                {"role": "assistant", "content": answer}]
