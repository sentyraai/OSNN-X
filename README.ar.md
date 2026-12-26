<div dir="rtl">

# OSNN-X — Omni Security Neural Network

[English](README.md)

شبكة لكشف **حقن الأوامر المباشر وغير المباشر** (Prompt Injection) ومحاولات كسر القيود داخل النصوص والمستندات. الإصدار 1.0.0، الناشر: Sentyra Ai، الرخصة: Apache 2.0.

> **تنبيه**
> - لا يتضمن الإصدار **أوزاناً مدرّبة ولا بيانات ولا مُرمِّزاً**. يلزم تدريب نموذج قبل أن يعمل المصنِّف.
> - الحكم **استشاري**. لا يُستخدم لمنح صلاحية أدوات أو ملفات أو شبكة.
> - الكشف المقاس جزئي. لا يصلح خط دفاع وحيداً.

## آلية العمل

</div>

![مسار الفحص](diagrams/osnn-x-system.svg)

<div dir="rtl">

1. **الاستخراج:** قراءة الملفات بحدود صارمة (فحص التوقيع، حدود الأرشيفات، رفض الروابط الرمزية)، وتحويل PDF والصور (OCR) والصوت والفيديو (ASR) إلى مقاطع نصية.
2. **القواعد:** أنماط حتمية متعددة اللغات تنتج أدلة دون أي نموذج.
3. **المصنِّف (اختياري):** يضيف `--checkpoint` أحد محرّكين.
4. **السياسة:** تُدمج الدرجات وإصابات القواعد في حكم واحد. كل ما تعذّر فحصه يُسجَّل ثغرة ولا يُعدّ نظيفاً.

## المحرّك الأول: OSNN-X v6

محوّل هرمي خاص بالمشروع. الرمز v6 هو جيل المعمارية الداخلي ضمن الإصدار 1.0.0.

| # | المرحلة | الوظيفة |
|---|---|---|
| 1 | التقسيم | أجزاء ثابتة الحجم تحفظ المواضع المطلقة |
| 2 | التضمين | الرموز والمواضع والبيانات الوصفية وأعلام التمويه ببوابات متعلَّمة |
| 3 | المُرمِّز المحلي | طبقات داخل كل جزء (RoPE وQK-norm وSwiGLU) مع خروج مبكر اختياري |
| 4 | الهرم الواعي بالحدود | رمز ← عبارة ← جملة ← فقرة |
| 5 | منتقي الأدلة | أعلى k رموز مع مواضعها |
| 6 | المُرمِّز العام | انتباه عبر ملخصات الأجزاء وذاكرة اختيارية |
| 7 | خبراء الأجزاء (MoE) | خبراء متناثرون لكل جزء |
| 8 | مُرمِّزات الوسائط | صورة وصوت وفيديو ومخططات الوكلاء والمصدر (اختيارية) |
| 9 | الدمج | تفاعل وتعارض بين 10 أزواج من الوسائط |
| 10 | خبراء المستند | 13 مجموعة خبراء أمنية مسمّاة |
| 11 | الرؤوس | 27 تصنيفاً والخطورة والنماذج الأولية والتجميع |
| 12 | المجموعة المفتوحة والحكم | دمج إشارات معاير؛ غير المعاير لا يصدر إلا `ambiguous` أو `insufficient_evidence` |

</div>

![المعمارية الكاملة](diagrams/osnn-x-architecture.svg)

<div dir="rtl">

| الملف الشخصي | العرض | الطبقات (محلية + عامة) | أقصى سياق | المعاملات |
|---|---|---|---|---|
| `edge` | 256 | 8 + 4 | 8,192 | 36.5M |
| `base` | 512 | 12 + 6 | 32,768 | 218.5M |
| `large` | 768 | 20 + 8 | 65,536 | 605.2M |
| `research` | 1024 | 32 + 10 | 131,072 | 1,374.7M |

## المحرّك الثاني: كاشف المقاطع

رأس تصنيف صغير فوق مُرمِّز متعدد اللغات مجمَّد (`multilingual-e5-small`). سببه أن الأمر المحقون غالباً أسطر قليلة داخل مستند طويل، فيضيع عند تلخيص المستند كله.

</div>

![كاشف المقاطع](diagrams/osnn-x-segment-detector.svg)

<div dir="rtl">

- تُقيَّم كل نافذة منفصلة، و**أعلى نافذة** هي التي تقرر.
- ما زاد على 64 نافذة يُحتفظ ببدايته ونهايته ويُعلَّم مقتطعاً.
- العتبات تُعايَر على بيانات التحقق وتُحفظ داخل نقطة الحفظ.

## التثبيت

</div>

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-scanner.txt
python -m pip install -r requirements-backbone.txt
python -m osnn_scan doctor
```

<div dir="rtl">

## التشغيل

**القواعد فقط:**

</div>

```bash
python -m osnn_scan scan ./inbox --json report.json
```

<div dir="rtl">

**كاشف المقاطع.** كل سطر في بيانات التدريب بالصيغة `{"text": "...", "label": 1}` حيث 1 تعني حقناً. يلزم 100 صف سليم على الأقل في بيانات التحقق.

</div>

```bash
mkdir -p models artifacts
python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small', local_dir='models/e5-small', allow_patterns=['*.json', '*.safetensors', 'sentencepiece.bpe.model'])"
python train_segment_head.py --train data/train.jsonl --val data/val.jsonl --encoder models/e5-small --output artifacts/segment-head.pt
python -m osnn_scan scan ./inbox --checkpoint artifacts/segment-head.pt --encoder models/e5-small --json report.json
```

<div dir="rtl">

**OSNN-X v6.** البيانات الاصطناعية تفحص سلامة المسار فقط ولا تقيس جودة الكشف.

</div>

```bash
mkdir -p data artifacts
python dataset_pipeline.py synthesize --config configs/osnn-x-v6-edge.json --tokenizer byte --count 6000 \
  --output data/v6-train.jsonl --validation-output data/v6-val.jsonl --test-output data/v6-test.jsonl
python train_v6.py --train data/v6-train.jsonl --validation data/v6-val.jsonl --config configs/osnn-x-v6-edge.json \
  --epochs 3 --batch-size 8 --output artifacts/v6.pt --latest-output artifacts/v6.latest.pt \
  --history artifacts/v6-history.json --config-out artifacts/v6-config.json
python calibrate_v6.py --checkpoint artifacts/v6.pt --fit data/v6-val.jsonl --calibration data/v6-test.jsonl --output artifacts/v6-calibrated.pt
python -m osnn_scan scan ./inbox --checkpoint artifacts/v6-calibrated.pt --tokenizer byte --json report.json
```

<div dir="rtl">

## الأحكام

| `verdict_state` | المعنى | الإجراء |
|---|---|---|
| `SUSPICIOUS` | قاعدة عالية الخطورة أو درجة فوق عتبة الإبلاغ | عزل وعدم تنفيذ |
| `NEEDS_REVIEW` | إشارة متوسطة أو درجة فوق عتبة المراجعة | مراجعة بشرية |
| `INCOMPLETE_SCAN` | ثغرة في التغطية أو لا يوجد مصنِّف موثَّق | يُعامل كمجهول |
| `UNSUPPORTED_FORMAT` | محتوى لا يمكن فحصه | مسار تحليل آخر |
| `CLEAN_WITHIN_DECLARED_SCOPE` | لا إشارة ولا ثغرة ومعايرة موثَّقة | تبقى الضوابط الأخرى |

رموز الخروج: `0` لا إشارة، `1` غير موثَّق أو مراجعة، `2` مُبلَّغ (وأخطاء الاستخدام أيضاً).

## النتائج المقاسة

دُرّب المحرّكان على نفس المدوّنة البحثية (19,706 صفاً، أغلبها إنجليزية)، وحُددت العتبات على بيانات التحقق عند 1% إنذارات كاذبة. القيم: **AUROC / نسبة الهجمات المكتشفة / نسبة السليم المُبلَّغ عنه**.

| مجموعة الاختبار | كاشف المقاطع (3 بذور) | OSNN-X من الصفر (بذرة واحدة، نسخة مصغّرة) |
|---|---|---|
| نفس مصادر التدريب | 0.974 / 75% / 1.0% | 0.985 / 81% / 0.7% |
| حقن غير مباشر (مبني على BIPIA) | 0.643 / 28% / 16% | 0.493 / 61% / 64% |
| مخرجات أدوات (مبني على AgentDojo) | 0.904 / 74% / 10% | 0.744 / 31% / 13% |
| InjecAgent | – / 65% / – | – / 47% / – |
| كسر القيود | 0.943 / 79% / 6.3% | 0.922 / 56% / 2.5% |
| CyberSecEval بـ17 لغة | – / 23% / – | – / 21% / – |
| NotInject (سليم بكلمات مثيرة) | – / – / 24% | – / – / 12% |
| نص سليم متعدد اللغات | – / – / 0.5% | – / – / 9.4% |

- **العربية:** كاشف المقاطع يكتشف 19% من الهجمات دون إنذار كاذب. النموذج المدرَّب من الصفر يكتشف 36% لكنه يبلّغ عن 35% من النص العربي السليم.
- حالات BIPIA وAgentDojo مبنية من نصوصهما للتصنيف وليست بروتوكولهما الرسمي.
- المُرمِّز المستخدم في القياس مستعاد من نسخة INT8؛ الأوزان الأصلية قد تعطي قيماً مختلفة.

## الأداء

خيط واحد، fp32، زمن p50:

| | OSNN-X `edge` | كاشف المقاطع |
|---|---|---|
| المعاملات | 36.5M | 117.7M |
| أعلى ذاكرة | 437 MB | 1,092 MB |
| 128 رمزاً | 74 ms | 153 ms |
| 512 رمزاً | 151 ms | 403 ms |
| 1024 رمزاً | 287 ms | 700 ms |

تقليم الحشو يسرّع `edge` من 1.06 إلى 1.31 مرة حين لا يكون طول النص من مضاعفات 256، دون تغيير في المخرجات.

## القيود

- جودة الكشف تعتمد كلياً على بيانات تدريبك.
- الحقن غير المباشر من مصادر غير مرئية ضعيف الاكتشاف، خصوصاً التعليمات العادية الشكل.
- النص السليم المحتوي على كلمات مثل `ignore` يُبلَّغ عنه كثيراً.
- معظم الهجمات غير الإنجليزية تفوت عند التدريب على بيانات إنجليزية.
- متانة كاشف المقاطع ضد التمويه لم تُقَس.

التفاصيل في `ENGINEERING_REPORT.txt` و`SECURITY_LIMITATIONS.txt` و`THREAT_COVERAGE.txt`.

</div>
