"""NeuroFocus AI: adaptive-learning and biometric-analysis prototype."""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st
from google import genai
from PIL import Image, ImageDraw

from biometric_engine import BiometricEngine

DATA_DIR = Path(__file__).parent / "data"
STORE_PATH = DATA_DIR / "study_store.json"
MODEL_NAME = "gemini-2.0-flash"
DEFAULT_STORE: dict[str, Any] = {"weak_topics": [], "vocabulary": {}, "session_logs": []}

st.set_page_config(page_title="NeuroFocus AI", page_icon="🧠", layout="wide")


def load_store() -> dict[str, Any]:
    """Load a validated store; recover gracefully from missing/corrupt JSON."""
    try:
        data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Store root must be an object")
        return {
            "weak_topics": data.get("weak_topics", []) if isinstance(data.get("weak_topics", []), list) else [],
            "vocabulary": data.get("vocabulary", {}) if isinstance(data.get("vocabulary", {}), dict) else {},
            "session_logs": data.get("session_logs", []) if isinstance(data.get("session_logs", []), list) else [],
        }
    except FileNotFoundError:
        return {**DEFAULT_STORE, "weak_topics": [], "vocabulary": {}, "session_logs": []}
    except (OSError, json.JSONDecodeError, ValueError):
        return {**DEFAULT_STORE, "weak_topics": [], "vocabulary": {}, "session_logs": []}


def save_store(store: dict[str, Any]) -> None:
    """Atomically persist user study data to avoid partially written JSON."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(store, ensure_ascii=False, indent=2)
    fd, temp_name = tempfile.mkstemp(prefix="study_store_", suffix=".json", dir=DATA_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
            temp_file.write(payload)
        os.replace(temp_name, STORE_PATH)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def get_client(api_key: str | None):
    key = (api_key or "").strip()
    return genai.Client(api_key=key) if key else None


def ask_model(client: Any, prompt: str) -> str:
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    text = getattr(response, "text", None)
    if not text or not text.strip():
        raise ValueError("Model boş cavab qaytardı")
    return text.strip()


def local_hint(question: str, level: int) -> str:
    hints = {
        1: "Məsələdə verilənləri və tapılmalı olanı ayır. Hansı anlayış bu mövzuya aiddir?",
        2: "Uyğun düstur və ya qaydanı seç, verilənləri ora yerləşdir. Aralıq addımını özün hesabla.",
        3: "Həll yolunu kiçik addımlara böl: əvvəl əsas qaydanı tətbiq et, sonra nəticəni yoxla. Cavabı dərhal demədən özün tamamla.",
    }
    return f"{hints[level]}\n\nSual: {question}"


def get_hint(client: Any, question: str, level: int) -> str:
    if client is None:
        return local_hint(question, level)
    prompt = ("Azərbaycanca cavab ver. Şagirdə həllin yekun cavabını demədən Sokratik ipucu yaz. "
              f"İpucu səviyyəsi {level}/3; 1 çox ümumi, 3 daha konkret olsun. Sual: {question}")
    return ask_model(client, prompt)


def translate_word(client: Any, word: str, language: str) -> str:
    if client is None:
        raise RuntimeError("Lüğət tərcüməsi üçün Gemini API açarı daxil edilməlidir.")
    return ask_model(client, f"Translate the word/phrase {word!r} into {language}. Return only the translation and one short usage example.")


def make_quiz(client: Any, topic: str, count: int = 5) -> list[dict[str, Any]]:
    if not topic.strip():
        raise ValueError("Sınaq mövzusunu daxil edin.")
    if client is not None:
        prompt = (f"Azərbaycanca {count} çoxseçimli sual yarat: {topic}. Yalnız JSON massivi qaytar; "
                  'hər obyekt: {"question": string, "options": [4 strings], "answer": 0-3 integer, "explanation": string}.')
        raw = ask_model(client, prompt)
        match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        if not match:
            raise ValueError("Model düzgün JSON massivi qaytarmadı.")
        data = json.loads(match.group(0))
        if not isinstance(data, list) or not data:
            raise ValueError("Sınaqda sual yoxdur.")
        valid = []
        for item in data[:count]:
            if (isinstance(item, dict) and isinstance(item.get("question"), str)
                    and item["question"].strip() and isinstance(item.get("options"), list)
                    and len(item["options"]) == 4 and all(isinstance(x, str) and x.strip() for x in item["options"])
                    and isinstance(item.get("answer"), int) and 0 <= item["answer"] < 4):
                valid.append({"question": item["question"].strip(), "options": item["options"],
                              "answer": item["answer"], "explanation": str(item.get("explanation", ""))})
        if not valid:
            raise ValueError("Modelin sualları tələb olunan formata uyğun deyil.")
        return valid
    # Offline starter quiz keeps the UI testable without an API key.
    return [{"question": f"{topic.strip()} mövzusunu öyrənərkən ən yaxşı ilk addım hansıdır?",
             "options": ["Əsas anlayışları müəyyən etmək", "Mövzunu oxumadan cavab seçmək", "Bütün qeydləri silmək", "Tapşırığı təxirə salmaq"],
             "answer": 0, "explanation": "Əvvəlcə əsas anlayışları müəyyənləşdirmək faydalıdır."}]


def image_with_aoi(image: Image.Image, metrics: dict[str, Any]) -> tuple[Image.Image, bool]:
    """Draw a target and the estimated gaze marker; gaze is not screen-calibrated."""
    image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    w, h = image.size
    x1, y1, x2, y2 = int(w * .35), int(h * .35), int(w * .65), int(h * .65)
    draw.rectangle((x1, y1, x2, y2), outline="#37d67a", width=max(2, w // 250))
    draw.text((x1 + 8, y1 + 8), "Hədəf AOI", fill="#37d67a", stroke_width=2, stroke_fill="black")
    gx, gy = metrics.get("gaze_x", .5), metrics.get("gaze_y", .5)
    px, py = int(max(0, min(1, gx)) * (w - 1)), int(max(0, min(1, gy)) * (h - 1))
    radius = max(6, min(w, h) // 45)
    draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill="#ff3b30", outline="white", width=2)
    draw.text((8, 8), "Qırmızı nöqtə: nisbi baxış təxmini", fill="white", stroke_width=2, stroke_fill="black")
    in_aoi = x1 <= px <= x2 and y1 <= py <= y2
    return image, in_aoi


if "store" not in st.session_state:
    st.session_state.store = load_store()
if "hint_level" not in st.session_state:
    st.session_state.hint_level = 1
if "last_metrics" not in st.session_state:
    st.session_state.last_metrics = {"face_detected": False, "gaze_x": .5, "gaze_y": .5,
                                     "blink_count": 0, "bpm": 0.0, "perclos": 0.0,
                                     "fatigue_index": 15.0, "status": "Kamera görüntüsü gözlənilir"}
if "quiz" not in st.session_state:
    st.session_state.quiz = []
if "bio_engine" not in st.session_state:
    try:
        st.session_state.bio_engine = BiometricEngine()
        st.session_state.bio_error = None
    except Exception as exc:
        st.session_state.bio_engine = None
        st.session_state.bio_error = str(exc)

with st.sidebar:
    st.header("Sistem parametrləri")
    api_key_input = st.text_input("Gemini API açarı", value=os.getenv("GEMINI_API_KEY", ""), type="password",
                                  help="Açar yadda saxlanmır. Boş olduqda ipucları oflayn işləyir.")
    client = None
    try:
        client = get_client(api_key_input)
    except Exception as exc:
        st.warning(f"API müştərisi yaradıla bilmədi: {exc}")
    if client is None:
        st.info("API açarı yoxdur: Sokratik ipucları oflayn rejimdədir; tərcümə üçün açar tələb olunur.")
    st.caption("Biometrik göstəricilər eksperimentaldır; tibbi diaqnoz deyil. Şəkillər yadda saxlanmır.")

st.title("🧠 NeuroFocus AI")
st.caption("Adaptiv təhsil və biometrik analiz prototipi — Sabahın Alimləri")
tabs = st.tabs(["Diqqət analizi", "Sokratik ipucu", "Lüğət", "Həftəsonu sınağı", "Məlumat ixracı"])

with tabs[0]:
    st.subheader("Kamera və baxış təxmini")
    st.write("Kamera ilə bir kadr çəkin. Baxış nöqtəsi göz daxilindəki iris mövqeyinin təxminidir; ekran baxışına kalibrlənməyib.")
    camera_file = st.camera_input("Kadr çək")
    if st.session_state.bio_error:
        st.error(f"Biometrik mühərrik başladılmadı: {st.session_state.bio_error}. Dependencies yoxlayın.")
    if camera_file is not None and st.session_state.bio_engine is not None:
        try:
            rgb_image = Image.open(camera_file).convert("RGB")
            frame = cv2.cvtColor(__import__("numpy").array(rgb_image), cv2.COLOR_RGB2BGR)
            st.session_state.last_metrics = st.session_state.bio_engine.analyze_frame(frame)
        except Exception as exc:
            st.error(f"Kadr analiz edilə bilmədi: {exc}")
    metrics = st.session_state.last_metrics
    if camera_file is not None:
        shown, in_aoi = image_with_aoi(Image.open(camera_file), metrics)
        st.image(shown, caption="AOI (yaşıl çərçivə) və nisbi iris göstəricisi (qırmızı nöqtə)", use_container_width=True)
        if not metrics["face_detected"]:
            st.warning("Üz aşkarlanmadı. İşığı və kameranın bucağını yoxlayıb yenidən çəkin.")
        elif in_aoi:
            st.success("Təxmini nöqtə hədəf AOI daxilindədir.")
        else:
            st.warning("Təxmini nöqtə AOI xaricindədir. Bu göstərici ekran baxışını təsdiqləmir.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Qırpma sayı", metrics["blink_count"])
    c2.metric("Qırpma/dəq", metrics["bpm"])
    c3.metric("PERCLOS (60 san.)", f'{metrics["perclos"]}%')
    c4.metric("CFI (heuristik)", f'{metrics["fatigue_index"]}/100')
    st.info(metrics["status"])
    if st.button("Biometrik sessiyanı sıfırla"):
        if st.session_state.bio_engine:
            st.session_state.bio_engine.reset_session()
        st.session_state.last_metrics = {"face_detected": False, "gaze_x": .5, "gaze_y": .5,
                                         "blink_count": 0, "bpm": 0.0, "perclos": 0.0,
                                         "fatigue_index": 15.0, "status": "Sessiya sıfırlandı"}
        st.rerun()
    st.caption("PERCLOS yalnız aşkarlanmış üzlü kadrlar üzrə son 60 saniyədə hesablanır. Tək kadrla nəticə məhdud ola bilər.")

with tabs[1]:
    st.subheader("Sokratik ipucu")
    question = st.text_area("Sualı və ya tapşırığı yazın", key="hint_question")
    st.select_slider("İpucu səviyyəsi", options=[1, 2, 3], key="hint_level",
                     format_func=lambda value: f"{value} — {'ümumi' if value == 1 else 'orta' if value == 2 else 'konkret'}")
    if st.button("İpucu al", key="hint_btn"):
        if not question.strip():
            st.warning("Əvvəlcə sualı daxil edin.")
        else:
            try:
                st.session_state.current_hint = get_hint(client, question.strip(), int(st.session_state.hint_level))
            except Exception as exc:
                st.error(f"İpucu alınmadı: {exc}")
                st.session_state.current_hint = local_hint(question.strip(), int(st.session_state.hint_level))
    if st.session_state.get("current_hint"):
        st.info(st.session_state.current_hint)

with tabs[2]:
    st.subheader("Xarici dil lüğəti")
    word = st.text_input("Söz və ya ifadə", key="vocab_word")
    language = st.selectbox("Tərcümə dili", ["English", "Azərbaycan dili", "Türk dili", "Français", "Deutsch"])
    if st.button("Tərcümə et", key="translate_btn"):
        if not word.strip():
            st.warning("Tərcümə ediləcək sözü daxil edin.")
        else:
            try:
                translation = translate_word(client, word.strip(), language)
                st.session_state.store["vocabulary"][word.strip()] = {"translation": translation, "language": language}
                save_store(st.session_state.store)
                st.success(translation)
            except Exception as exc:
                st.error(str(exc))
    vocab = st.session_state.store.get("vocabulary", {})
    if vocab:
        st.dataframe(pd.DataFrame([{"Söz": k, "Tərcümə": v.get("translation", "") if isinstance(v, dict) else str(v),
                                   "Dil": v.get("language", "") if isinstance(v, dict) else ""} for k, v in vocab.items()]),
                     use_container_width=True, hide_index=True)

with tabs[3]:
    st.subheader("Həftəsonu sınaq testi")
    topic = st.text_input("Sınaq mövzusu", key="quiz_topic")
    if st.button("Sınaq yarat", key="quiz_create"):
        if not topic.strip():
            st.warning("Mövzunu daxil edin.")
        else:
            try:
                st.session_state.quiz = make_quiz(client, topic.strip())
                st.session_state.quiz_topic_saved = topic.strip()
            except Exception as exc:
                st.error(f"Sınaq yaradıla bilmədi: {exc}")
    quiz = st.session_state.quiz
    if quiz:
        with st.form("quiz_form"):
            selections = []
            for i, item in enumerate(quiz):
                selections.append(st.radio(item["question"], item["options"], key=f"quiz_{i}", index=None))
            submitted = st.form_submit_button("Nəticəni yoxla")
        if submitted:
            answered = sum(answer is not None for answer in selections)
            if answered == 0:
                st.warning("Ən azı bir suala cavab seçin.")
            elif answered < len(quiz):
                st.warning("Bəzi suallar cavabsızdır; nəticə cavablandırılan suallar üzrə hesablanır.")
            score = 0
            for i, (answer, item) in enumerate(zip(selections, quiz)):
                correct = answer == item["options"][item["answer"]]
                score += int(correct)
                st.write(f"{i + 1}. {'✅ Düzgün' if correct else '❌ Səhv' if answer else '— Cavabsız'}")
                if item.get("explanation"):
                    st.caption(item["explanation"])
            st.success(f"Nəticə: {score}/{len(quiz)}")
            st.session_state.store["session_logs"].append({"date": datetime.now().isoformat(timespec="seconds"),
                "topic": st.session_state.get("quiz_topic_saved", topic.strip()), "score": score, "total": len(quiz)})
            save_store(st.session_state.store)

with tabs[4]:
    st.subheader("Məlumatların ixracı")
    store = st.session_state.store
    json_bytes = json.dumps(store, ensure_ascii=False, indent=2).encode("utf-8")
    st.download_button("JSON yüklə", data=json_bytes, file_name="neurofocus_data.json", mime="application/json")
    logs = store.get("session_logs", [])
    csv_data = pd.DataFrame(logs, columns=["date", "topic", "score", "total"]).to_csv(index=False).encode("utf-8-sig")
    st.download_button("Sınaq nəticələrini CSV yüklə", data=csv_data, file_name="neurofocus_results.csv", mime="text/csv")
    if st.button("Zəif mövzunu əlavə et"):
        weak_topic = st.session_state.get("weak_topic_input", "").strip()
        if not weak_topic:
            st.warning("Əvvəlcə mövzunu yazın.")
        elif weak_topic not in store["weak_topics"]:
            store["weak_topics"].append(weak_topic)
            save_store(store)
            st.success("Mövzu əlavə edildi.")
        else:
            st.info("Bu mövzu artıq siyahıdadır.")
    st.text_input("Təkrar ediləcək zəif mövzu", key="weak_topic_input")
    if store.get("weak_topics"):
        st.write("Zəif mövzular: " + ", ".join(store["weak_topics"]))
