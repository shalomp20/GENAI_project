import json,ast,textwrap
from pathlib import Path
source=Path(r'C:\Users\yairk\OneDrive\Рабочий стол\BeachGuard\notebooks\02_yolosr_sea_baseline_kaggle.ipynb')
b=json.loads(source.read_text(encoding='utf-8'))
cs=[]
def md(t):cs.append(dict(cell_type='markdown',metadata={},source=textwrap.dedent(t).strip()+'\n'))
def code(t):cs.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=textwrap.dedent(t).strip()+'\n'))
md('''# BeachGuard — 03: YOLO-SR על תמונות חוף אמיתיות, ללא תיוג
1. העלה את `real_beach_people_images.zip` כ-Kaggle Dataset וחבר Add Input. Kaggle בדרך כלל פותח ZIP לתיקייה; ודא שרואים JPG ב-Input.
2. הפעל Internet ו-GPU T4. המודל יורד אוטומטית; אפשר לחבר אותו כ-Model Input כמו בהרצה הקודמת.
3. Run All. אין צורך לחבר ds_b1 או תוויות. ברירת המחדל מריצה 640 ו-1344.
4. הורד את `yolosr_real_beach_v1_results.zip`. שמור גם Save Version.

המודל מאתר שחיינים/אנשים בלבד. הצגת מסגרת אינה קביעה של מצוקה. אין Recall/Precision ללא תיבות אמת; ספירת התחזיות וציון הביטחון אינם אחוזי הצלחה. המטרה כאן בדיקה חזותית מהירה.
''')
code('''from pathlib import Path
INPUT_ROOT=Path('/kaggle/input')
WORK=Path('/kaggle/working')
RUN_TAG='yolosr_real_beach_v1'
MODEL_HANDLE='rameezakther/enhanced-yolov8-l-on-seadronessee/pytorch/v1/6'
CHECKPOINT_FILE='last.pt'
LOCAL_WEIGHTS=''  # אפשר הנתיב שחובר בהרצה הקודמת
IMAGES_DIR=''     # ריק: חיפוש קובצי pexels*.jpg בתיקיות ה-Input. אחרת נתיב לתיקיית התמונות הרצויה
IMAGE_SIZES=[640,1344]
CONF=0.25
SAVE_MIN_CONF=0.01
NMS_IOU=0.60
MAX_DETECTIONS=300
PREVIEW_COUNT=12
DEVICE=None
PERSON_CLASS_IDS=None
''')
setup=b['cells'][2]['source']
# Drop unused mapping function; retain the shared installation/runtime helpers.
setup=setup[:setup.index('def class_map')]
code(setup)
md('''## הורדת אותו checkpoint שנבדק על הים הסינתטי
הגרסה והחתימה מתועדות. לא עוברים ל-COCO או למשקולות אקראיות במקרה של כשל. אם ההורדה אינה זמינה חבר את מודל Kaggle כ-Input והגדר LOCAL_WEIGHTS.
''')
code(b['cells'][4]['source'])
md('''## איתור התמונות והצגת מקור
נכללות גם התמונות שהוספת בעצמך לתיקיית images. וודא שהתצוגה היא של התמונות הרצויות. המחברת עוצרת אם אין תמונות ולא רצה על נתוני דוגמה אחרים.
''')
code('''EXT={'.jpg','.jpeg','.png','.webp','.bmp'}
if IMAGES_DIR:
 paths=sorted(p for p in Path(IMAGES_DIR).rglob('*') if p.is_file() and p.suffix.lower() in EXT)
else:
 paths=sorted(p for p in INPUT_ROOT.rglob('*') if p.is_file() and p.suffix.lower() in EXT and p.name.lower().startswith('pexels'))
if not paths:raise FileNotFoundError('לא נמצאו צילומי החוף. חבר את Dataset התמונות דרך Add Input או הגדר IMAGES_DIR. יש לחלץ ZIP אם הוא עדיין מוצג כקובץ.')
if len({p.name for p in paths})!=len(paths):raise ValueError('שמות תמונות כפולים בכמה Inputs; הגדר IMAGES_DIR לתיקייה יחידה')
items=[]
for p in paths:
 with Image.open(p) as im:
  im=ImageOps.exif_transpose(im);w,h=im.size
 items.append(dict(id=p.stem,path=str(p),filename=p.name,sha256=sha256(p),width=w,height=h))
save_json(OUT/'image_manifest.json',items)
print('Images:',len(items));display(pd.DataFrame(items)[['filename','width','height']])
for item in items[:2]:
 with Image.open(item['path']) as src:
  im=ImageOps.exif_transpose(src).convert('RGB');im.thumbnail((1000,600));print(item['filename']);display(im)
''')
md('''## inference ותצוגה
ירוק=מחלקת אדם. שמות המחלקות המקוריים נשמרים ב-CSV. סירות נשמרות בקובץ התחזיות הגולמיות, אבל אינן מוצגות כאנשים. תיבות חופפות משתי מחלקות האדם עוברות NMS משותף. תמונות לאורך נשארות ביחס המקורי; אין מתיחה לרוחב.
''')
# Shared tested IoU and NMS functions.
tree=ast.parse(b['cells'][8]['source'])
helpers='\n\n'.join(ast.get_source_segment(b['cells'][8]['source'],n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['iou','nms_people'])
code(helpers+'''
settings=dict(model_sha=model_record['sha256'],images=[(i['filename'],i['sha256']) for i in items],
 sizes=IMAGE_SIZES,conf=CONF,min_conf=SAVE_MIN_CONF,nms_iou=NMS_IOU,max_det=MAX_DETECTIONS,person_ids=person_ids)
signature=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
manifest=OUT/'run_manifest.json'
if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature:raise ValueError('התצורה השתנתה. בחר RUN_TAG חדש כדי לשמור ריצות נפרדות')
save_json(manifest,dict(signature=signature,settings=settings,scope='unlabeled real-image qualitative check',
 packages={p:metadata.version(p) for p in ['ultralytics','torch','torchvision','kagglehub']},device=str(DEVICE)))
cols=['image_id','filename','imgsz','raw_class','class_name','confidence','x1','y1','x2','y2']
raw=[];people=[];counts=[]
for size in IMAGE_SIZES:
 folder=OUT/'vis'/str(size);folder.mkdir(parents=True,exist_ok=True)
 for j,item in enumerate(items):
  with Image.open(item['path']) as src:im=ImageOps.exif_transpose(src).convert('RGB')
  start=time.perf_counter()
  r=model.predict(im,imgsz=size,conf=SAVE_MIN_CONF,iou=NMS_IOU,max_det=MAX_DETECTIONS,device=DEVICE,verbose=False,save=False)[0]
  candidates=[]
  for box,confidence,cl in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist()):
   row=dict(image_id=item['id'],filename=item['filename'],imgsz=size,raw_class=int(cl),class_name=names[int(cl)],confidence=float(confidence),x1=box[0],y1=box[1],x2=box[2],y2=box[3]);raw.append(row)
   if int(cl) in person_ids:candidates.append(row)
  kept=nms_people(candidates,NMS_IOU);people.extend(kept)
  shown=[p for p in kept if p['confidence']>=CONF]
  counts.append(dict(filename=item['filename'],imgsz=size,predicted_people=len(shown),wall_seconds=time.perf_counter()-start))
  annotated=im.copy();d=ImageDraw.Draw(annotated);lw=max(2,im.width//600)
  for k,p in enumerate(shown,1):
   d.rectangle((p['x1'],p['y1'],p['x2'],p['y2']),outline=(20,190,95),width=lw)
   d.text((p['x1'],max(0,p['y1']-16)),f"{k} person {p['confidence']:.2f}",fill=(20,190,95),stroke_width=1,stroke_fill='black')
  annotated.save(folder/(item['id']+'.jpg'),quality=94)
  if j<PREVIEW_COUNT:
   print(item['filename'],'input',size,'predicted people:',len(shown));annotated.thumbnail((1200,750));display(annotated)
 pd.DataFrame(raw,columns=cols).to_csv(OUT/'raw_predictions.csv',index=False)
 pd.DataFrame(people,columns=cols).to_csv(OUT/'person_predictions.csv',index=False)
counts=pd.DataFrame(counts);counts.to_csv(OUT/'prediction_counts.csv',index=False)
display(counts)
print('אלה ספירות תחזיות, לא מספר האנשים האמיתי ולא מדדי הצלחה.')
''')
code('''summary=dict(model=model_record,images=len(items),sizes=IMAGE_SIZES,conf=CONF,
 evaluation='qualitative only; no ground-truth annotations; no accuracy or recall calculated',signature=signature)
save_json(OUT/'summary.json',summary)
archive=WORK/(RUN_TAG+'_results.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in OUT.rglob('*'):
  if p.is_file() and p.suffix!='.pt':z.write(p,p.relative_to(OUT))
print('Saved:',archive);display(FileLink(str(archive)))
''')
n={'cells':cs,'metadata':b['metadata'],'nbformat':4,'nbformat_minor':5}
for i,c in enumerate(cs):
 c['id']=f'realbeach-{i:02d}'
 if c['cell_type']=='code':ast.parse(c['source'])
p=Path('notebooks/03_yolosr_real_beach_preview_kaggle.ipynb');p.write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf-8');print(p,len(cs),'cells')
