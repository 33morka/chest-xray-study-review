# موديل تلخيص تقارير الأشعة

المدخل هو وصف الأشعة بالإنجليزي `findings_target`، والهدف هو الخلاصة المكتوبة في `impression_target`. النموذج الأول يسترجع خلاصة أقرب وصف في بيانات التدريب باستخدام TF-IDF. ناتجه مسودة تجريبية وقد يغيّر معنى الوصف.

## تجربة النسخة المدرّبة

من مجلد المشروع شغّل الأمر التالي باستخدام Python 3. النسخة الأولى تعمل محليًا بمكتبة بايثون القياسية.

```powershell
python report_model/baseline.py predict --findings "The lungs are clear. No pleural effusion or pneumothorax. Heart size is normal."
```

الناتج لهذا المثال هو `Clear lungs.` ويظهر معه `source_uid` لتتبّع دراسة التدريب التي أُخذت منها الخلاصة. رقم `cosine_similarity` يقيس تشابه نصّي الوصف.

## إعادة التجربة

```powershell
python report_model/prepare.py
python report_model/baseline.py train
python report_model/baseline.py evaluate --split val
```

يقرأ التجهيز الملف `radiology_ready_dataset.csv` ويربطه بتقسيم `reports_curated.csv` عن طريق `uid`. إذا تغيّر مكان الأرشيف، مرّر مساره إلى `prepare.py` باستخدام `--archive`. ستجد الملفات الثلاثة في `outputs/report_model/data/`، والموديل وتوقّعاته في `outputs/report_model/baseline/`.

## نتيجة النسخة الأولى

تدرّب النموذج على 2,235 دراسة. في التحقق بلغت درجة ROUGE-L F1 نحو 0.634 على 479 دراسة، و0.546 على الـ358 دراسة التي لم يظهر نص وصفها في التدريب. بلغت نسبة التطابق النصّي للخلاصة بعد توحيد المسافات وحالة الحروف 47.0% و35.2% على الترتيب. تُحفظ كل مقارنة في `val_predictions.csv`.

في دراسة التحقق رقم 105، ذكرت الخلاصة الأصلية وجود انصباب على الجانبين، بينما نفت الخلاصة المسترجعة وجود انصباب. يوضّح هذا المثال أهمية مراجعة المعنى الطبي إلى جانب درجات التشابه النصّي.

## تشغيل T5 على الجهاز

استُخدم Python 3.13 وPyTorch 2.8.0 (CPU) وTransformers 4.57.6. تحت `outputs/report_model/seq2seq/` يحتوي `base/` على نسخة `google-t5/t5-small` الأصلية بالإصدار `df1b051c49625cf57a3d0d8d3863ed4d13564fe4`، ويحتوي `checkpoint/` بعد التدريب على الأوزان الخاصة بتلخيص تقارير المشروع. يستخدم التدريب دورة واحدة، ودفعات من 8 دراسات، ومعدل تعلّم 0.0001.

الأمر التالي يولّد خلاصة من النسخة المدرّبة داخل بيئة المشروع.

```powershell
.\.venv-report\Scripts\python.exe report_model/seq2seq.py predict --findings "The lungs are clear. No pleural effusion or pneumothorax. Heart size is normal."
```

الأمران التاليان يعيدان التدريب ومقارنة الموديلين على مجموعة التحقق.

```powershell
.\.venv-report\Scripts\python.exe report_model/seq2seq.py --device cpu --threads 6 --batch-size 8 --timing train --base-model outputs/report_model/seq2seq/base --epochs 1
python report_model/compare.py --split val
```

## نتيجة المقارنة

تقدّم نموذج الاسترجاع على T5 في التحقق. وعلى مجموعة الاختبار ذات الـ479 دراسة، بلغ متوسط ROUGE-L F1 للاسترجاع 0.651 مقابل 0.535 لـT5. وعند حصر الاختبار في الـ354 وصفًا التي لم تظهر في التدريب، بلغت الدرجتان 0.572 و0.447 على الترتيب. يقيس ROUGE-L تشابه النص المتوقّع بالخلاصة الأصلية.

يميل T5 بعد دورة التدريب الأولى إلى تكرار الخلاصة «No acute cardiopulmonary abnormality.»، فقد كتبها في 280 من 479 حالة تحقق، بينما وردت بنفس الصياغة في 53 خلاصة أصلية فقط بعد توحيد المسافات وحالة الحروف. في حالة التحقق 1353، أشار الوصف إلى تكثّف واضح في قاعدة الرئة اليمنى لكن الموديل كتب هذه الخلاصة العامة.

للمراجعة، افتح `outputs/report_model/test_review.csv` أو `val_review.csv` في نفس المجلد. كل صف يعرض الوصف، والخلاصة الأصلية، وناتج الاسترجاع في `baseline`، وناتج T5 في `seq2seq`. يبيّن `seen_findings_in_train` إن كان نفس الوصف قد ظهر في التدريب. تفاصيل المقاييس موجودة في `test_comparison.json` و`val_comparison.json`.
