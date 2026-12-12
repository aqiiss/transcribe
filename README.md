# Транскрибация аудио

## Запуск в Windows

Нужны Python 3.12 и FFmpeg в `PATH`. Все команды выполняйте в PowerShell из папки проекта.

Если папки `.venv` ещё нет, создайте окружение. Затем установите зависимости.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

1. В первом окне запустите API и дождитесь сообщения `Application startup complete`.

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```

2. Во втором окне запустите интерфейс.

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run frontend.py
   ```

3. Откройте [интерфейс](http://localhost:8501), загрузите аудио, выберите язык и нажмите **Распознать**. Когда обработка завершится, нажмите **Скачать DOCX**.

При первом запуске API и первой обработке записи может понадобиться интернет для загрузки весов моделей.
