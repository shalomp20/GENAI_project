# BeachGuard · ניסויי איתור אנשים וזיהוי מצוקה בים

**הממצא העיקרי** — בסט הסינתטי החיצוני YOLO11s איתר 39 מתוך 40 אנשים שסומנו במצוקה. מודל הבריכה זיהה מצוקה בשבעה מקרים בלבד. [סיכום ניסוי 06](notebooks/06_yolo_pool_external_kaggle_summary_HE.md) מפריד בין פספוסי האיתור, שגיאות הסיווג ומקרים ללא הכרעה.

| מספר | מחברת | ממצאים |
|---|---|---|
| 01 | [האם מודל הבריכה מזהה מצוקה בים?](notebooks/01_pool_model_baseline_kaggle.ipynb) | [סיכום ותוצאות](notebooks/01_pool_model_baseline_kaggle_summary_HE.md) |
| 02 | [איתור אנשים בים סינתטי באמצעות YOLO-SR](notebooks/02_yolosr_sea_baseline_kaggle.ipynb) | [סיכום ותוצאות](notebooks/02_yolosr_sea_baseline_kaggle_summary_HE.md) |
| 03 | [בדיקת YOLO-SR בעשרה צילומי חוף](notebooks/03_yolosr_real_beach_preview_kaggle.ipynb) | [סיכום ותוצאות](notebooks/03_yolosr_real_beach_preview_kaggle_summary_HE.md) |
| 04 | [השוואת YOLO11s COCO מול YOLO-SR](notebooks/04_coco_real_beach_comparison_kaggle.ipynb) | [סיכום ותוצאות](notebooks/04_coco_real_beach_comparison_kaggle_summary_HE.md) |
| 05 | [השפעת האימון הסינתטי של Run B על איתור אנשים](notebooks/05_runb_real_beach_comparison_kaggle.ipynb) | [סיכום ותוצאות](notebooks/05_runb_real_beach_comparison_kaggle_summary_HE.md) |
| 06 | [YOLO11s ואחריו מודל הבריכה על חיתוכי אנשים](notebooks/06_yolo_pool_external_kaggle.ipynb) | [סיכום ותוצאות](notebooks/06_yolo_pool_external_kaggle_summary_HE.md) |
| 12 | [השוואת A1 ו־Run B על Gemini ו־GPT](reference/12_external_test_ai_generators.ipynb) | [סיכום נתוני הייחוס](reference/12_external_test_ai_generators_summary_HE.md) |

## איך לקרוא את ההשוואות

- במחברות 01–02 נבדקו 21 תמונות סינתטיות ובהן 116 אנשים.
- במחברות 03–05 נבדקו עשרה צילומי חוף עם 146 אנשים, מתוכם 116 במים. נמדד איתור בלבד. לא סומנה מצוקה אמיתית.
- במחברות 06 ו־12 נבדקו 20 תמונות Gemini ו־14 תמונות GPT. הסט שימש להשוואת שיטות ולכן נדרש סט חדש להערכה סופית.
- קובצי הסיכום מלווים את המחברות. הנתונים הגולמיים והארכיונים המקוריים נשמרו כדי לאפשר בדיקה חוזרת. בגרסת הפרסום הוסרו נתוני GPS מתמונה Beach-130.jpg.

## הפעלת הניסוי הדו־שלבי

יבאו את מחברת 06 ל־Kaggle וחברו את [ארכיון הקלט](external_test_gemini_gpt.zip) כ־Dataset. הפעילו Internet להורדת המשקולות, בחרו GPU והריצו את התאים לפי הסדר. [הגדרות ההרצה](results/pool_two_stage/config.json) כוללות גרסאות וחתימות של המשקולות. בחרו את ההגדרות מראש לפני הערכה על סט חדש.

## מחברות הכנת הנתונים

[גרסה 1](01_beach_people_kaggle_v1_summary_HE.md) · [גרסה 1.1](01_beach_people_kaggle_v1_1_summary_HE.md). אין פלט הרצה מאומת לשתי הגרסאות בתיקייה זו.
