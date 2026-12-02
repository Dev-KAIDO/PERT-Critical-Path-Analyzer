<div align="center">

<a href="#-محرك-الجدولة-cpm-و-pert">
  <img src="docs/assets/hero-banner.jpg" alt="محلل PERT والمسار الحرج — رؤية حاسوبية، بوابة مراجعة، ومسار حرج" width="100%" />
</a>

<br /><br />

<img src="docs/assets/pipeline-blueprint-ar.svg" alt="مسار العمل الخماسي: الرؤية و OCR ← إعادة البناء ← بوابة المراجعة ← التحقق ← CPM و PERT" width="900" />

<br /><br />

<!-- محوّل اللغة -->
<p>
  <a href="README.ar.md"><img src="https://img.shields.io/badge/اللغة-🇸🇦_العربية-f59e0b?style=for-the-badge&labelColor=0b0f17" alt="النسخة العربية" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-🇺🇸_English-3b82f6?style=for-the-badge" alt="English README" /></a>
</p>

<!-- شارات الحالة -->
<p>
  <a href="https://github.com/Dev-KAIDO/PERT-Critical-Path-Analyzer/actions"><img src="https://img.shields.io/github/actions/workflow/status/Dev-KAIDO/PERT-Critical-Path-Analyzer/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI%20Pipeline" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/الإصدار-0.1.0--alpha-3b82f6?style=flat-square" alt="Version 0.1.0" />
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/الواجهة-PySide6_Qt6-41CD52?style=flat-square&logo=qt&logoColor=white" alt="PySide6" />
  <img src="https://img.shields.io/badge/الرؤية-OpenCV_%2B_Tesseract_%28AR%2FEN%29-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV + Tesseract" />
  <img src="https://img.shields.io/badge/اختبارات_الوحدة-1%2C231_ناجح-10b981?style=flat-square&logo=pytest&logoColor=white" alt="1231 Unit Tests Passing" />
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/الرخصة-MIT-f59e0b?style=flat-square" alt="MIT License" /></a>
</p>

<!-- شريط التنقل -->
<p>
  <a href="#-بوابة-المراجعة-الأمينة"><b>🛡️ بوابة المراجعة</b></a> •
  <a href="#-محرك-الجدولة-cpm-و-pert"><b>📐 CPM و PERT</b></a> •
  <a href="#-جولة-داخل-الواجهة-الفعلية"><b>🖥️ صور الواجهة</b></a> •
  <a href="#-طرق-الإدخال-والتصدير"><b>⚡ المسارات</b></a> •
  <a href="#-المعمارية-الطبقية"><b>🏗️ المعمارية</b></a> •
  <a href="#-التشغيل-السريع"><b>🚀 التشغيل</b></a>
</p>

</div>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

<div dir="rtl">

> [!IMPORTANT]
> **اقرأ الدليل. احترم عدم اليقين. ثق بالشبكة المُتحقق منها فقط.**
> على عكس المحوّلات التقليدية التي تخمّن الأسهم الغامضة أو المدد المشوشة بصمت، يتوقف **محلل PERT والمسار الحرج** عند **بوابة مراجعة بشرية صريحة** — فلا تُحسب الجداول الزمنية إلا من شبكة موثّقة (`TRUST: AUTHORITATIVE`).

**PERT & Critical Path Analyzer** هو استوديو هندسي ثنائي اللغة (**العربية / الإنجليزية** مع دعم كامل لاتجاه **RTL / LTR**) وواجهة سطر أوامر مبني بـ **PySide6** و **OpenCV** و **Tesseract OCR** و **NetworkX**. يحوّل صور المخططات الشبكية للمشاريع (بنوعيها **AON** و **AOA**) — أو يبنيها يدوياً من الصفر — إلى نموذج بياني مُتحقق منه، ثم يحسب المسارات الحرجة **CPM** وتقديرات **PERT** الاحتمالية ويصدر تقارير متعددة الصيغ.

---

## 🛡️ بوابة المراجعة الأمينة

</div>

<div align="center">
  <img src="docs/assets/review-gate-flow.jpg" alt="مسح الرؤية و OCR ← بوابة المراجعة ← جدول معتمد أو تحقق بشري" width="100%" />
</div>

<br />

<div dir="rtl">

<table>
  <tr>
    <th width="50%">⚠️ الأدوات التقليدية المتسرعة</th>
    <th width="50%">✅ بوابة المراجعة في PERT Analyzer</th>
  </tr>
  <tr>
    <td valign="top">
      <ul>
        <li>تُسقط الأسهم الباهتة أو الأنشطة المعزولة بصمت دون أي تنبيه.</li>
        <li>تخمّن أسماء الأنشطة أو المدد غير الواضحة لتبدو النتيجة "جاهزة".</li>
        <li>تنتج مسارات حرجة مضللة مبنية على علاقات اعتماد مكسورة.</li>
      </ul>
    </td>
    <td valign="top">
      <ul>
        <li>تكشف الأنشطة المعزولة والحلقات والمدد منخفضة الثقة داخل <b>مركز المراجعة</b>.</li>
        <li>تتيح معاينة الأدلة ومؤشرات الثقة والتعديل البشري مع إمكانية التراجع.</li>
        <li>لا تعتمد نتائج CPM/PERT النهائية إلا بعد اجتياز التحقق الكامل.</li>
      </ul>
    </td>
  </tr>
</table>

</div>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

<div dir="rtl">

## 📐 محرك الجدولة CPM و PERT

</div>

<div align="center">
  <img src="docs/assets/cpm-dag-animated.svg" alt="مخطط حي للمسار الحرج ومعادلات CPM و PERT" width="100%" />
</div>

<br />

<div dir="rtl">

تفصل طبقة التحليل (`pert_analyzer/analysis/`) بين جدولة **CPM** الحتمية (`cpm_engine.py`) ونمذجة **PERT** الاحتمالية (`pert_engine.py`) فوق نموذج الشبكة الموحد `GraphModel`:

| المحرك | الحسابات الأساسية | المخرجات والضوابط |
| :---: | :--- | :--- |
| **محرك CPM** (`cpm_engine.py`) | المسح الأمامي (`ES`, `EF`)، المسح الخلفي (`LS`, `LF`)، الفائض الكلي والحر | مدة المشروع، استخراج **جميع** المسارات الحرجة، وتحديد كل الأنشطة الحرجة |
| **محرك PERT** (`pert_engine.py`) | الزمن المتوقع $T_E = \frac{O + 4M + P}{6}$، التباين $\sigma^2 = (\frac{P - O}{6})^2$، واحتمالية الإنجاز (`Z` عبر `math.erf`) | التقديرات الثلاثية الناقصة ترفع حالة `PERT_REVIEW_REQUIRED` دون اختلاق قيم |
| **التحقق** (`validation/`) | الفرز الطوبولوجي، كشف الحلقات (Cycles)، فحص العقد المعزولة وقواعد AON/AOA | حالة صريحة (`VALID` / `REVIEW`) قبل اعتماد الجدول النهائي |

</div>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

<div dir="rtl">

## 🖥️ جولة داخل الواجهة الفعلية

لقطات شاشة حقيقية من تطبيق سطح المكتب PySide6 (`docs/ui_review/final/`) مع شريط مراحل العمل الخماسي والتبديل الفوري للغة العربية:

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/01_analyze.png">
        <img src="docs/ui_review/final/01_analyze.png" alt="شاشة التحليل — رفع وقراءة المخططات الشبكية بالعربية والإنجليزية" width="100%" />
      </a>
      <p align="center"><b>1 · شاشة التحليل (CV + OCR)</b><br /><sub>تستقبل صور المخططات (بما فيها شبكات AON العربية والإنجليزية) مع التكبير ومعاينة البيانات.</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/03_review.png">
        <img src="docs/ui_review/final/03_review.png" alt="مركز المراجعة — اكتمال مراجعة 22 نشاط و51 علاقة و22 مدة" width="100%" />
      </a>
      <p align="center"><b>2 · مركز المراجعة (بوابة الثقة)</b><br /><sub>يتابع مراجعة الأنشطة والعلاقات والمدد (<code>22/22</code> · <code>51/51</code> · <code>22/22</code>) قبل السماح بالتحقق.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/05_results_overview.png">
        <img src="docs/ui_review/final/05_results_overview.png" alt="لوحة النتائج المعتمدة — 54 يوماً و16 مساراً حرجاً" width="100%" />
      </a>
      <p align="center"><b>3 · لوحة النتائج المعتمدة</b><br /><sub>تعرض شارة <code>TRUST: AUTHORITATIVE</code>، مدة المشروع (<code>54 يوماً</code>)، وعدد المسارات الحرجة (<code>16</code>).</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/13_network_builder_populated.png">
        <img src="docs/ui_review/final/13_network_builder_populated.png" alt="منشئ الشبكات اليدوي التفاعلي ومفتش قيم CPM" width="100%" />
      </a>
      <p align="center"><b>4 · منشئ الشبكات التفاعلي</b><br /><sub>بناء شبكات AON يدوياً مع رسم بياني مباشر وفحص لحظي لقيم <code>ES/EF/LS/LF</code> والفائض.</sub></p>
    </td>
  </tr>
</table>

<details>
<summary><b>🔍 شاشات إضافية: الرسم البياني التفاعلي للمسار الحرج وجدول تقديرات PERT</b></summary>

<br />

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/07_results_network.png">
        <img src="docs/ui_review/final/07_results_network.png" alt="شبكة النتائج وإبراز المسار الحرج" width="100%" />
      </a>
      <p align="center"><b>الشبكة التفاعلية للمسار الحرج</b><br /><sub>تكبير وتصغير الشبكة مع خيار <i>Focus critical path</i> وعرض الفائض داخل كل عقدة.</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/10_results_pert.png">
        <img src="docs/ui_review/final/10_results_pert.png" alt="جدول تقديرات PERT الثلاثية" width="100%" />
      </a>
      <p align="center"><b>جدول تقديرات PERT الثلاثية</b><br /><sub>إدخال القيم المتفائلة والأرجح والمتشائمة <code>O / M / P</code> لحساب الزمن المتوقع والتباين بدقة.</sub></p>
    </td>
  </tr>
</table>

</details>

</div>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

<div dir="rtl">

## ⚡ طرق الإدخال والتصدير

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>🖼️ تحليل الصور (AON / AOA)</h3>
      <ul>
        <li>معالجة بصرية متقدمة، اكتشاف الأشكال وحل اتجاهات الأسهم.</li>
        <li>قراءة نصوص ومعرّفات ومدد الأنشطة عبر Tesseract (<code>eng</code> + <code>ara</code>).</li>
        <li>تصنيف تلقائي بين مخططات <b>AON</b> و <b>AOA</b> وإعادة بناء الشبكة.</li>
      </ul>
    </td>
    <td width="33%" valign="top">
      <h3>🧱 منشئ الشبكات اليدوي</h3>
      <ul>
        <li>بناء وتعديل الشبكة مباشرة داخل الواجهة دون الحاجة لصور أو OCR.</li>
        <li>إضافة الأنشطة والمدد والسوابق مع كشف فوري للحلقات والأخطاء.</li>
        <li>معاينة فورية لقيم <code>ES</code> و<code>EF</code> و<code>LS</code> و<code>LF</code> والفائض عند اختيار أي عقدة.</li>
      </ul>
    </td>
    <td width="33%" valign="top">
      <h3>📤 سطر الأوامر والتصدير</h3>
      <ul>
        <li>تشغيل آلي عبر CLI بالأمر <code>pert-analyzer --cli --image ...</code>.</li>
        <li>تصدير آمن عبر <code>ExportManager</code> إلى <b>JSON</b> و<b>CSV</b> و<b>Excel</b> (<code>xlsxwriter</code>) و<b>PDF</b> (<code>fpdf2</code>).</li>
        <li>دعم الحفظ في SQLite وتصدير تقارير التفسير والتتبع.</li>
      </ul>
    </td>
  </tr>
</table>

</div>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

<div dir="rtl">

## 🏗️ المعمارية الطبقية

صُمم النظام بأربع طبقات متدرجة ذات اعتماد أحادي الاتجاه (راجع [`ARCHITECTURE.md`](ARCHITECTURE.md)):

</div>

<div dir="ltr">

```mermaid
flowchart TB
  subgraph PRES["Presentation Layer · PySide6 (pert_analyzer/gui/)"]
    ANALYZE["Analyze &amp; Upload"]
    REVIEW["Review Center Gate"]
    BUILD["Manual Network Builder"]
    RES["Results Dashboard &amp; Graph"]
  end

  subgraph APP["Application &amp; Pipeline Layer (pert_analyzer/pipeline/)"]
    ORCH["EndToEndAnalyzer &amp; AnalysisOrchestrator"]
    REVAPI["HumanReview &amp; Review API"]
  end

  subgraph DOM["Domain Layer — Zero GUI Dependencies"]
    GRAPH["GraphBuilder &amp; Validation Engine"]
    CPM["CPMEngine (ES/EF/LS/LF, Float)"]
    PERT["PERTEngine (O/M/P, Variance, Z)"]
  end

  subgraph INFRA["Vision, OCR &amp; Reporting Infrastructure"]
    CV["OpenCV Preprocessing, Shapes &amp; Arrows (cv/)"]
    OCR["Tesseract EN/AR &amp; Zone OCR (ocr/)"]
    EXP["ExportManager: JSON · CSV · Excel · PDF (reporting/)"]
  end

  ANALYZE --> ORCH
  BUILD --> GRAPH
  ORCH --> CV & OCR --> GRAPH --> REVAPI
  REVAPI --> REVIEW
  REVIEW --> CPM & PERT --> RES
  RES --> EXP
```

</div>

<div dir="rtl">

<details>
<summary><b>📂 خريطة حزم المشروع</b></summary>

<div dir="ltr">

```text
pert_analyzer/
├── analysis/       # محركا CPMEngine و PERTEngine المستقلان
├── benchmark/      # أداة مقارنة الدقة والنتائج المرجعية (Ground Truth)
├── config/         # إدارة الإعدادات والتسجيل (Logging)
├── core/           # نماذج البيانات النقية (Activity, GraphModel, DiagramType)
├── cv/             # المعالجة البصرية، كشف الأشكال والأسهم وإعادة بناء AON/AOA
├── graph/          # بناء الشبكات ومحولات NetworkX
├── gui/            # واجهة PySide6 الداكنة ودعم العربية RTL وخيوط العمل
├── ocr/            # محرك Tesseract ثنائي اللغة (EN/AR) واقتصاص مناطق النص
├── persistence/    # الحفظ والتعامل مع ملفات CSV
├── pipeline/       # منسق خط الأنابيب EndToEndAnalyzer وبوابة المراجعة البشرية
├── reporting/      # التصدير المنسق إلى JSON و CSV و Excel و PDF
├── validation/     # التحقق من سلامة الشبكة ومنع الحلقات
└── visualization/  # أدوات رسم الشبكات
```

</div>

</details>

</div>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

<div dir="rtl">

## 🚀 التشغيل السريع

### 1. تثبيت محرك OCR للصور *(اختياري عند استخدام منشئ الشبكات اليدوي)*
- **Windows:** تثبيت [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) مع تفعيل حزمتي اللغة الإنجليزية والعربية.
- **Debian / Ubuntu:**

</div>

<div dir="ltr">

```bash
sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-ara
```

</div>

<div dir="rtl">

### 2. التثبيت والتشغيل

</div>

<div dir="ltr">

```bash
# استنساخ المستودع
git clone https://github.com/Dev-KAIDO/PERT-Critical-Path-Analyzer.git
cd PERT-Critical-Path-Analyzer

# إنشاء بيئة افتراضية وتثبيت جميع الحزم (GUI, OCR, Reports, Dev)
python -m venv .venv
.venv\Scripts\activate         # Windows
# source .venv/bin/activate    # Linux / macOS

python -m pip install -e ".[all]"

# تشغيل تطبيق سطح المكتب
pert-analyzer

# أو تحليل صورة مباشرة عبر سطر الأوامر
pert-analyzer --cli --image path/to/diagram.png --log-level INFO
```

</div>

<div dir="rtl">

<details>
<summary><b>⚙️ خيارات سطر الأوامر وأوامر التحقق والاختبارات</b></summary>

- **خيارات CLI (`pert_analyzer/main.py`):** `--cli`، `--image <path>`، `--config <path>`، `--log-level {DEBUG,INFO,WARNING,ERROR}`، `--log-file <path>`، `--version`
- **تشغيل اختبارات الوحدة (`1,231` اختباراً):**

<div dir="ltr">

```bash
python -m pytest tests/unit
```

</div>

- **تشغيل الاختبارات الشاملة بدون شاشة (مطابق لـ [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):**

<div dir="ltr">

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=. python -m pytest
ruff check pert_analyzer tests
```

</div>

</details>

---

</div>

<div align="center">

<p>
  <b>صُنع بدقة هندسية 📐 بواسطة <a href="https://github.com/Dev-KAIDO">Dev-KAIDO</a></b> • مرخّص برخصة <a href="pyproject.toml"><b>MIT</b></a> • <a href="ARCHITECTURE.md"><b>دليل المعمارية</b></a>
</p>

<sub>اقرأ الدليل. احترم عدم اليقين. ثق بالشبكة المُتحقق منها فقط. ⭐</sub>

</div>
