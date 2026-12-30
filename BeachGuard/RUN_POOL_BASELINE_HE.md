# הרצת מודל הבריכה בקאגל

מחברת: `notebooks/01_pool_model_baseline_kaggle.ipynb`.

1. Kaggle → New Notebook → File → Import Notebook → העלה את המחברת.
2. Internet On; Accelerator GPU T4 מומלץ. אין צורך ב-Roboflow או API key.
3. Add Input → חבר את dataset-b1 / beachguard_synth_ds_b1 עם תמונות ותוויות.
4. אם יש כמה קובצי data.yaml, הגדר SEA_YAML. הנתיב הקודם שלכם היה:
   `/kaggle/input/datasets/shalompriav/dataset-b1/beachguard_synth_ds_b1/data.yaml`
5. ברירת המחדל מריצה את val בשני גדלי קלט, 640 ו-1344, ומורידה checkpoint מ-tonett/drowningv1.
6. לתמונות בריכה משלך חבר תיקיית pool_images או ציין POOL_IMAGES_DIR. לתוויות בריכה ציין POOL_YAML. ללא אלה המחברת מנסה שתי דוגמאות מ-GitHub של פרויקט אחר — לבדיקה חזותית בלבד; לא מדגם בלתי תלוי ולא הוכחה לביצועים בבריכה.
7. Run All. בדוק את שמות המחלקות בפועל, הדוגמאות והטבלה. מיפוי לא מוכר עוצר, ולא מנחש את סדר המחלקות.
8. הורד `/kaggle/working/pool_baseline_v1_results.zip` ואת model_manifest.json. המשקולות נשמרות תחת weights אך לא נכללות ב-ZIP כברירת מחדל.

הסיכום יציין אם הבריכה לא נבדקה. על תמונות ללא תוויות יש תחזיות, אך אין מדדי Recall/Precision. ים סינתטי אינו מבחן על אנשים אמיתיים בחוף. המודל שבחרנו כולל שתי מחלקות; out_of_water לא ממופה אוטומטית לשחיין אם קיים בדאטה.

שינוי checkpoint, קלט או פרמטרים מחייב RUN_TAG חדש. ה-test נשמר להערכה לאחר קביעת תצורה. אין במחברת אימון.

נבדקו מקומית: תקינות תחביר כל התאים, מיפוי מחלקות, התאמה חד-חד-ערכית, כפילויות, טעות מחלקה, פספוסים, AP, נתיבי YAML שהועברו למחשב אחר, תוויות חסרות וחילוץ ZIP. לא בוצעה מקומית טעינת המשקולות או הרצת GPU; תלויות הרשת וה-checkpoint ייבדקו בקאגל.
