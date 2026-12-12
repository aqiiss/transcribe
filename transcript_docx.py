from io import BytesIO

from docx import Document


def format_timestamp(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def docx_turn_lines(turns):
    for number, turn in enumerate(turns, 1):
        prefix = f"[#{number:04d}] [{format_timestamp(turn['start'])}] {turn['speaker']}: "
        yield prefix, turn["text"]


def build_transcript_docx(source_name, language, turns, status):
    document = Document()
    document.add_heading("Стенограмма", 0)
    document.add_paragraph(f"Запись: {source_name}")
    document.add_paragraph(f"Язык распознавания: {language}")
    if status == "unavailable":
        speaker_note = "Говорящие не определены. Текст разделён по сегментам распознавания."
    elif status == "partial":
        speaker_note = "Метки голосов определены автоматически для части реплик."
    else:
        speaker_note = "Метки голосов определены автоматически по аудиозаписи."
    if any(not turn["speaker"].startswith("Говорящий ") for turn in turns):
        speaker_note += " Имена подставлены по представлениям в записи."
    document.add_paragraph(speaker_note)

    for prefix, text in docx_turn_lines(turns):
        paragraph = document.add_paragraph()
        paragraph.add_run(prefix).bold = True
        paragraph.add_run(text)

    output = BytesIO()
    document.save(output)
    return output.getvalue()
