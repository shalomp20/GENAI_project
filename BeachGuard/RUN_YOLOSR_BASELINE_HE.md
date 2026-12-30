# בדיקת YOLO-SR על הים בקאגל

מחברת: notebooks/02_yolosr_sea_baseline_kaggle.ipynb

1. ייבא לקאגל, הפעל Internet ו-GPU T4.
2. Add Input: חבר את אותו dataset-b1 ששימש בבדיקת הבריכה. ברירת המחדל val, 21 תמונות ו-116 אנשים.
3. הרץ את התאים בהתחלה במצב עריכה כדי ש-kagglehub יוכל לחבר את המודל. המודל יורד באמצעות handle:
   rameezakther/enhanced-yolov8-l-on-seadronessee/pytorch/v1/6
   הקובץ: last.pt. זו גרסת מחברת ה-inference של היוצר. אין החלפה אוטומטית לגרסה אחרת.
4. אם ההורדה דורשת חיבור: Add Input → Models → Enhanced YoloV8-l on SeaDronesSee, גרסה 6 של pytorch/v1. ניתן להגדיר LOCAL_WEIGHTS לנתיב המדויק. אין צורך לשתף מפתח API בצ'אט.
5. אופציונלי חבר pool_baseline_v1_results.zip. המחברת תבדוק שזהות התמונות והתוויות והספים תואמות ואז תפיק comparison_with_pool.csv.
6. Run All. הפלט ב-/kaggle/working/yolosr_baseline_v1_results.zip.

המדדים הם איתור אנשים. המודל אינו מכיל מחלקת מצוקה. recall_of_distress_people מתאר כמה מדמויות המצוקה נמצאו כאנשים — לא כמה סווגו במצוקה. סירות אינן נכנסות למדדי האדם.

בדיקות מקומיות: תחביר, בחירת checkpoint חד-משמעי, NMS בין שתי מחלקות אנשים, מדדי איתור בלי המצאת סיווג מצוקה, כפילויות, אפס תחזיות, AP וזהות דאטה להשוואה. המשקולות וה-inference ב-GPU עדיין לא הורצו כאן. ההורדה בפועל תלויה בזמינות והרשאות המודל בקאגל.

מקור:
https://github.com/RameezAkther/SeaDronesSee-YOLO-SR-Maritime-Search-Rescue-with-Small-Object-Refinement/blob/main/notebooks/enhanced_yolov8-l_on_seadronessee_inferencing.ipynb
https://www.kaggle.com/models/rameezakther/enhanced-yolov8-l-on-seadronessee
