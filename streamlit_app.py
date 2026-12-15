"""AbilityBridge AI — a Streamlit front end for the three AbilityBridge modules.

Tabs: static Arabic sign recognition, and object detection with an Arabic
description. Each model is loaded the first time its tab runs and can be released again from the sidebar, because the
free Streamlit Community Cloud instance has about 1 GB of memory.

Run locally:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import gc
import sys
import threading
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.arabic_labels import ARABIC_OBJECT_NAMES, describe_objects  # noqa: E402
from app.weights import WeightsError, model_path  # noqa: E402

IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]
MAX_PIXELS = 24_000_000
WORK_SIZE = 1600

RTL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');
html, body, [data-testid="stAppViewContainer"] { font-family: 'Cairo', 'Segoe UI', sans-serif; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, h1, h2, h3, h4,
[data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] { direction: rtl; text-align: right; }
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
  direction: rtl; text-align: right; font-size: 1.05rem; line-height: 1.9;
}
.sign-letter { font-size: 5.5rem; font-weight: 700; text-align: center; line-height: 1.1; margin: 0; }
.credit { direction: rtl; text-align: center; color: #475569; font-size: 0.95rem; line-height: 1.9; }
.credit b { color: #0f766e; }
</style>
"""

CREDIT_HTML = """
<div class="credit">
<b>AbilityBridge AI</b> — مشروع فريق AbilityBridge في برنامج رواد مصر الرقمية (DEPI)،
الدفعة الخامسة، مسار الذكاء الاصطناعي.<br>
هذه نسخة تجريبية على Streamlit من التطبيق الأصلي.
</div>
"""

_MODELS: dict[str, object] = {}
_LOAD_LOCK = threading.Lock()


def rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def get_service(name: str):
    """Load a model on first use and keep it for later runs of the same process."""
    service = _MODELS.get(name)
    if service is not None:
        return service
    with _LOAD_LOCK:
        service = _MODELS.get(name)
        if service is not None:
            return service
        if name == "sign":
            from app.services.sign_service import SignLanguageService
            service = SignLanguageService(model_path=model_path("arabic_sign_best.pt"))
            if getattr(service, "yolo_model", None) is None:
                raise RuntimeError(service.load_error or "تعذّر تحميل موديل الإشارات.")
        elif name == "vision":
            from app.services.vision_service import VisionService
            service = VisionService(weights_path=model_path("yolo11n.pt"))
            if getattr(service, "model", None) is None:
                raise RuntimeError(service.error or "تعذّر تحميل موديل الأشياء.")
        _MODELS[name] = service
        return service


def free_models(names: list[str] | None = None) -> None:
    for name in list(_MODELS) if names is None else names:
        _MODELS.pop(name, None)
    gc.collect()


def prepare_image(uploaded) -> Image.Image:
    try:
        with Image.open(uploaded) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("الصورة كبيرة جدًا. اختاري صورة أقل من 24 ميجابكسل.")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"تعذّر قراءة الصورة. استخدمي صورة JPG أو PNG أو WebP. ({error})") from error
    image.thumbnail((WORK_SIZE, WORK_SIZE), Image.Resampling.LANCZOS)
    return image


def to_bgr(image: Image.Image) -> np.ndarray:
    """The services expect the OpenCV BGR order, exactly as in the original app."""
    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


def draw_boxes(image: Image.Image, detections, key: str, arabic: bool = False) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for detection in detections:
        x1, y1, x2, y2 = detection[key]
        draw.rectangle([x1, y1, x2, y2], outline="#0f766e", width=4)
        label = str(detection["label"])
        if arabic:
            label = ARABIC_OBJECT_NAMES.get(label.lower(), label)
        text = f"{label} {detection['confidence']:.0%}"
        draw.text((x1 + 6, max(0, y1 - 14)), text, fill="#0f766e")
    return canvas


def header() -> None:
    st.markdown(
        "<h1 style='text-align:center;margin-bottom:0'>AbilityBridge AI</h1>"
        "<p style='text-align:center;color:#475569;margin-top:0'>"
        "إشارات عربية، وأشياء، وقراءة نص — في نسخة تجريبية واحدة</p>",
        unsafe_allow_html=True,
    )
    st.markdown(CREDIT_HTML, unsafe_allow_html=True)
    st.divider()


def sidebar() -> None:
    with st.sidebar:
        st.markdown("### عن هذه النسخة")
        st.markdown(
            "نسخة تجريبية من تطبيق AbilityBridge الأصلي، تعمل على Streamlit "
            "بثلاثة تبويبات بدل الواجهة الكاملة."
        )
        st.markdown(
            "- كل موديل يُحمَّل عند أول استخدام لتبويبه فقط.\n"
            "- زر التحرير بالأسفل يفرّغ الذاكرة التي يشغلها الموديل."
        )
        loaded = "، ".join(sorted(_MODELS)) or "لا شيء"
        st.caption(f"الموديلات المحمّلة الآن: {loaded}")
        used = rss_mb()
        if used is not None:
            st.caption(f"الذاكرة المستخدمة الآن: {used:.0f} م.ب")
        if _MODELS and st.button("تحرير الذاكرة", use_container_width=True):
            free_models()
            st.rerun()
        st.divider()
        st.caption("لا يعمل هنا: الفيديو، والكاميرا المباشرة، والصوت عبر الإنترنت، وقارئ النص.")


def sign_tab() -> None:
    st.subheader("التعرّف على إشارات الحروف العربية")
    st.caption(
        "ارفعي صورة ثابتة ليد واحدة داخل الإطار. النموذج يعرف 32 حرفًا ورمزًا "
        "من مجموعة ArSL 2022، وليس الجُمل أو الإشارات المتحركة."
    )
    uploaded = st.file_uploader("صورة الإشارة", type=IMAGE_TYPES, key="sign_upload")
    threshold = st.slider("حد الثقة", 0.30, 0.80, 0.40, 0.05, key="sign_threshold")

    if uploaded is not None:
        try:
            image = prepare_image(uploaded)
        except ValueError as error:
            st.error(str(error))
            return
        if st.button("تعرّف على الإشارة", type="primary", key="sign_run"):
            st.session_state.pop("sign_result", None)
            st.session_state.pop("sign_error", None)
            with st.spinner("جارٍ تحميل الموديل وتشغيله… أول مرة قد تأخذ دقيقة."):
                try:
                    detections = get_service("sign").detect(to_bgr(image), confidence=threshold)[:3]
                except WeightsError as error:
                    st.session_state["sign_error"] = str(error)
                except Exception as error:  # noqa: BLE001 - surfaced to the page
                    st.session_state["sign_error"] = f"تعذّر تشغيل نموذج الإشارات: {error}"
                else:
                    st.session_state["sign_result"] = detections

        if st.session_state.get("sign_error"):
            st.error(st.session_state["sign_error"])
        elif "sign_result" in st.session_state:
            detections = st.session_state["sign_result"]
            left, right = st.columns([3, 2])
            with left:
                st.image(draw_boxes(image, detections, "bbox"), caption="الإشارة داخل الصورة", width="stretch")
            with right:
                if detections:
                    best = detections[0]
                    st.markdown(
                        "<p style='font-size:4.5rem;font-weight:700;text-align:center;"
                        f"line-height:1.1;margin:0'>{best['label']}</p>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<p style='text-align:center;color:#475569'>الثقة {best['confidence']:.0%} "
                        f"({best['class_name']})</p>",
                        unsafe_allow_html=True,
                    )
                    if st.button("أضف الحرف إلى النص", key="sign_add"):
                        current = st.session_state.get("sign_text", "")
                        st.session_state["sign_text"] = current + best["label"]
                    if len(detections) > 1:
                        st.caption("احتمالات أخرى: " + "، ".join(
                            f"{item['label']} ({item['confidence']:.0%})" for item in detections[1:]
                        ))
                else:
                    st.warning("لم يتعرّف النموذج على إشارة واضحة. جرّبي صورة أوضح أو خفّضي حد الثقة.")
        else:
            st.image(image, caption="الصورة المرفوعة", width="stretch")

    st.text_area("النص المُجمَّع", key="sign_text", height=110, placeholder="اجمعي الحروف هنا…")


def objects_tab() -> None:
    st.subheader("التعرّف على الأشياء ووصفها بالعربية")
    st.caption("ارفعي صورة، والنموذج يتعرّف على 80 فئة من فئات COCO ويكتب وصفًا عربيًا لما يراه.")
    uploaded = st.file_uploader("صورة المشهد", type=IMAGE_TYPES, key="objects_upload")

    if uploaded is not None:
        try:
            image = prepare_image(uploaded)
        except ValueError as error:
            st.error(str(error))
            return
        if st.button("حلّلي الصورة", type="primary", key="objects_run"):
            st.session_state.pop("objects_result", None)
            st.session_state.pop("objects_error", None)
            with st.spinner("جارٍ تحميل الموديل وتشغيله…"):
                try:
                    detections = get_service("vision").detect(to_bgr(image))
                except WeightsError as error:
                    st.session_state["objects_error"] = str(error)
                except Exception as error:  # noqa: BLE001 - surfaced to the page
                    st.session_state["objects_error"] = f"تعذّر تشغيل نموذج الأشياء: {error}"
                else:
                    st.session_state["objects_result"] = detections

        if st.session_state.get("objects_error"):
            st.error(st.session_state["objects_error"])
        elif "objects_result" in st.session_state:
            detections = st.session_state["objects_result"]
            st.image(draw_boxes(image, detections, "box", arabic=True), caption="الأشياء المكتشفة", width="stretch")
            st.markdown(f"### {describe_objects(detections)}")
            if detections:
                with st.expander("تفاصيل الكشف", expanded=False):
                    for item in detections:
                        name = ARABIC_OBJECT_NAMES.get(item["label"].lower(), item["label"])
                        st.write(f"- **{name}** ({item['label']}) — {item['confidence']:.0%}")
        else:
            st.image(image, caption="الصورة المرفوعة", width="stretch")


def main() -> None:
    st.set_page_config(page_title="AbilityBridge AI", page_icon="🌉", layout="wide")
    st.markdown(RTL_CSS, unsafe_allow_html=True)
    header()
    sign_section, objects_section = st.tabs(["🔤 إشارات الحروف", "🧭 الأشياء"])
    with sign_section:
        sign_tab()
    with objects_section:
        objects_tab()
    sidebar()


main()
