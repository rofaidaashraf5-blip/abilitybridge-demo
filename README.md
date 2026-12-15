# AbilityBridge AI — نسخة Streamlit التجريبية

<div dir="rtl">

**نسخة تجريبية من مشروع AbilityBridge AI** — تبويبان على Streamlit يشغّلان موديلات المشروع
الأصلي، عشان يبقى للمشروع لينك عام دائم من غير سيرفر ولا حساب سحابي مدفوع.

## إيه اللي شغال هنا

| التبويب | بيعمل إيه | الموديل |
| --- | --- | --- |
| 🔤 إشارات الحروف | ترفعي صورة إشارة يد، يطلع الحرف العربي ونسبة الثقة | YOLO11n مدرَّب على 32 حرف من ArSL 2022 |
| 🧭 الأشياء | ترفعي صورة مشهد، يطلع الأشياء المكتشفة ووصف عربي ليها | YOLO11n على فئات COCO الـ80 |

## الفريق والمشروع

المشروع من إعداد **فريق AbilityBridge AI** — مشروع **رواد مصر الرقمية (DEPI)**،
الدفعة الخامسة، مسار الذكاء الاصطناعي.
الكود الأصلي: [AbilityBridge-AI](https://github.com/rofaidaashraf5-blip/AbilityBridge-AI).

## ليه تبويبين بس من تلاتة

التطبيق الأصلي فيه تلات وحدات: الإشارات، والأشياء، وقراءة النص.
**النسخة المنشورة هنا فيها اتنين بس**، لأن قارئ النص (EasyOCR) لوحده بيوصل بالعملية
لحوالي **1 جيجا رام**، والنسخة المجانية على Streamlit Community Cloud بتدّي حوالي 1 جيجا
للعملية كلها. يعني قارئ النص كان هيقفل التطبيق كله.

**قراءة النص شغالة عادي في التطبيق الأصلي على الجهاز** (main.py)، وكذلك في نسخة كاملة
من نفس الواجهة لو شغّلتيها محليًا مع easyocr.

## حدود الذاكرة (مهم)

القياسات الفعلية (أقصى ذاكرة للعملية، صور حقيقية):

| الحالة | أقصى ذاكرة |
| --- | --- |
| تبويب الإشارات لوحده | 338 م.ب |
| تبويب الأشياء لوحده | 363 م.ب |
| الاتنين مع بعض (اللي منشور هنا) | 364 م.ب |
| قارئ النص لوحده (EasyOCR) | 1010 م.ب |

التبويبين اللي هنا بيتشاركوا نفس بيئة PyTorch، فتكلفتهم مع بعض حوالي 0.4 جيجا، وده بيسيب
مكان لـ Streamlit نفسه.

## إزاي تشغّليها

محليًا:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

أوزان الموديلات مش موجودة في الريبو. أول ما تفتحي أي تبويب، الملف بيتحمّل من ريبو
AbilityBridge-AI ويتخزّن في `~/.cache/abilitybridge`. لو التحميل فشل، بتظهر رسالة عربية
واضحة بدل traceback.

للنشر على Streamlit Community Cloud: الريبو ده، الفرع `main`، والملف الرئيسي
`streamlit_app.py`. مفيش أي إعداد تاني مطلوب.

الإصدارات المثبّتة في `requirements.txt` اتجرّبت على **بايثون 3.10**. لو الاستضافة رفضت
تثبيت `torch` لأن نسخة بايثون أحدث، شيل الـ `==` من سطري `torch` و`torchvision` وسيب سطر
`--extra-index-url` زي ما هو.

</div>

---

## English

### What this is

A Streamlit front end for the AbilityBridge AI modules. The original project is
a plain Python HTTP server (`main.py`) with an HTML dashboard, which Streamlit
Community Cloud cannot run. This repository contains only what Streamlit Cloud
needs: one page, two of the three services, and a weights downloader.

**Team credit:** AbilityBridge AI team, Digital Egypt Pioneers Initiative
(DEPI) — round 5, AI track. Original code:
[rofaidaashraf5-blip/AbilityBridge-AI](https://github.com/rofaidaashraf5-blip/AbilityBridge-AI).

### Two of three modules, on purpose

The hosted demo carries **sign recognition and object detection**. The third
module, the Arabic/English text reader, is **not deployed**: EasyOCR on its own
brings the process to about 1 GB, which is the whole memory allowance of a free
Streamlit Community Cloud instance, so opening it would take the app down. The
text reader works in the original app (`main.py`) and in a local run of this
same page with `easyocr` installed and the third tab restored.

### How it maps to the original app

| Original | Here |
| --- | --- |
| `app/services/sign_service.py` | copied unchanged; the 32 ArSL 2022 classes and their Arabic letters are the same |
| `app/services/vision_service.py` | same detect + de-duplicate logic, OWL-ViT path removed, `imgsz` 640 instead of 960 |
| `frontend/app.js` (`arabicObjectNames`, `describeObjects`) | ported to `app/arabic_labels.py`, so the Arabic sentence is worded exactly as in the dashboard |
| `main.py` image decoding | `prepare_image()` in `streamlit_app.py`: EXIF rotation, RGB, 24 MP cap, resize to 1600 px |
| `app/services/ocr_service.py` | not deployed (see above); the file is not included here |
| camera, video, `tts_service.py` | not included |

### Weights

Not stored here. `app/weights.py` downloads `arabic_sign_best.pt` and
`yolo11n.pt` from the source repository's raw URLs on first use, into
`~/.cache/abilitybridge` (override with `ABILITYBRIDGE_CACHE`). A failed
download shows an Arabic message with the URL and the reason, not a traceback.

### Memory

Measured peaks with real images (single process, `/proc/self/status` VmRSS):

| Loaded | Peak RSS |
| --- | --- |
| sign model only | 338 MB |
| object model only | 363 MB |
| sign + object (what is deployed) | 364 MB |
| EasyOCR only, for comparison | 1010 MB |

The two deployed tabs share one PyTorch runtime and cost about 0.4 GB together,
which leaves room for Streamlit itself. EasyOCR is the expensive one: the CRAFT
detector plus the Arabic recognizer bring the process to about 1 GB on their
own. Dynamic quantization saved only ~70 MB and split Arabic lines into
fragments, so it is not used.

Every model loads lazily, only when its tab is first used. The sidebar has a
**تحرير الذاكرة** (free memory) button that drops the loaded models and runs
garbage collection.

### What does not work here

- The Arabic/English text reader: needs about 1 GB on its own, so it is not
  deployed. It works in the original app.
- Live camera and video: Streamlit only receives uploaded images.
- Online speech (`edge-tts`): dropped to keep the image small.
- Custom open-vocabulary object search (OWL-ViT): needs a `transformers`
  install and a ~600 MB download.
- Continuous signing and sentence translation: the model recognises single
  static letter signs.

### Files

```
streamlit_app.py          the two tabs
app/weights.py            weights download + cache
app/arabic_labels.py      COCO class names in Arabic, narration sentence
app/services/             sign and vision services
requirements.txt          CPU-only, pinned
.streamlit/config.toml    upload size, theme
```
