import os
from pathlib import Path

import requests
import streamlit as st

from transcript_docx import build_transcript_docx

API_URL = os.environ.get("ASR_API_URL", "http://127.0.0.1:8000").rstrip("/")
MAX_UPLOAD_MIB = 100
LANGUAGES = {
    "auto": "Определить автоматически",
    "ru": "Русский",
    "ky": "Кыргызский",
    "kk": "Казахский",
    "uz": "Узбекский",
    "en": "Английский",
    "az": "Азербайджанский",
    "hy": "Армянский",
    "ba": "Башкирский",
    "be": "Белорусский",
    "ka": "Грузинский",
    "es": "Испанский",
    "it": "Итальянский",
    "de": "Немецкий",
    "nl": "Нидерландский",
    "pl": "Польский",
    "pt": "Португальский",
    "ro": "Румынский",
    "tg": "Таджикский",
    "tt": "Татарский",
    "tk": "Туркменский",
    "fr": "Французский",
}


def clear_result():
    st.session_state.pop("transcript", None)


def request_transcript(audio, language):
    audio.seek(0)
    response = requests.post(
        f"{API_URL}/transcribe",
        files={"file": (audio.name, audio, audio.type or "application/octet-stream")},
        data={"language": language, "diarization": "true"},
        timeout=(5, 900),
    )
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="Транскрибация аудио")
st.title("Транскрибация аудио")

audio = st.file_uploader("Аудиофайл", max_upload_size=MAX_UPLOAD_MIB, on_change=clear_result)
language = st.selectbox(
    "Язык записи", LANGUAGES, format_func=LANGUAGES.__getitem__, on_change=clear_result
)
valid_audio = audio is not None and 0 < audio.size <= MAX_UPLOAD_MIB * 1024 * 1024
if audio is not None and not valid_audio:
    st.error("Файл пустой или превышает 100 МиБ.")

if st.button("Распознать", type="primary", disabled=not valid_audio):
    clear_result()
    try:
        with st.spinner("Распознаём речь и определяем говорящих…"):
            st.session_state.transcript = request_transcript(audio, language)
    except requests.Timeout:
        st.error("Сервис слишком долго обрабатывал запись.")
    except requests.ConnectionError:
        st.error(f"Не удалось подключиться к сервису. Проверьте, что FastAPI запущен по адресу {API_URL}.")
    except requests.HTTPError as error:
        messages = {
            413: "Файл превышает лимит сервиса.",
            422: "Сервис не смог прочитать файл или принять параметры запроса.",
            503: "Сервис уже обрабатывает запись. Попробуйте немного позже.",
        }
        status = error.response.status_code
        st.error(messages.get(status, f"Ошибка сервиса (HTTP {status})."))
    except (requests.RequestException, ValueError):
        st.error("Не удалось получить результат от сервиса.")

if transcript := st.session_state.get("transcript"):
    document = transcript.get("document")
    if document and document["turns"]:
        data = build_transcript_docx(
            audio.name, LANGUAGES[language], document["turns"], document["status"],
        )
        st.download_button(
            "Скачать DOCX",
            data=data,
            file_name=f"{Path(audio.name).stem}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    elif transcript["segments"] and document is None:
        st.info("Распознайте запись снова, чтобы скачать DOCX.")
    else:
        st.info("Модель не нашла речь в записи.")
