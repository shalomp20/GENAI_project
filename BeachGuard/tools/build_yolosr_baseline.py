import json,textwrap,ast
from pathlib import Path
base=json.loads(Path('notebooks/01_pool_model_baseline_kaggle.ipynb').read_text(encoding='utf-8'))
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=textwrap.dedent(s).strip()+'\n'))
def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=textwrap.dedent(s).strip()+'\n'))
def funcs(source,names):
 tree=ast.parse(source)
 return '\n\n'.join(ast.get_source_segment(source,x) for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names)
md('''# BeachGuard — 02: בדיקת YOLO-SR על דאטה הים
**מטרה:** הורדת checkpoint מהמודל הציבורי של RameezAkther בקאגל, טעינתו ללא החלפה למודל אחר, ובדיקת איתור אנשים על **אותו ds_b1 / val: 21 תמונות, 116 אנשים** שנבדק במודל הבריכה.

## הכנה
1. העלה מחברת זו לקאגל. Internet On, מומלץ GPU T4.
2. Add Input → אותו `dataset-b1` מהבדיקה הקודמת.
3. אופציונלי: חבר גם `pool_baseline_v1_results.zip` או את פלט מחברת הבריכה כדי לקבל טבלת השוואה אוטומטית.
4. Run All. המשקולות יורדות דרך `kagglehub`; אם אין גישה, Add Input → Models → `rameezakther/enhanced-yolov8-l-on-seadronessee`, או הגדר `LOCAL_WEIGHTS` לקובץ המדויק.

**המודל מזהה שחיינים, שחיינים עם אפוד וסירות. הוא אינו מסווג מצוקה.** נמדוד Recall/Precision של איתור אנשים, ובנפרד כמה מאנשי כל מחלקת אמת נמצאו. `recall_of_distress_people` הוא איתור הדמויות האלה בלבד, ואינו distress recall של סיווג.

מקור: https://github.com/RameezAkther/SeaDronesSee-YOLO-SR-Maritime-Search-Rescue-with-Small-Object-Refinement
משקולות: https://www.kaggle.com/models/rameezakther/enhanced-yolov8-l-on-seadronessee
מחברת inference של היוצר מציינת `/pytorch/v1/6/last.pt`; מחברת האימון מציינת גרסה 8. ברירת המחדל כאן **גרסה 6**, בהתאמה למחברת ה-inference. אין הנחה ש-last הוא best, ואין ערבוב גרסאות. נרשום hash ופרטי ארכיטקטורה בפלט.

התיאור מזכיר שני ראשי Detect. המחברת משתמשת ב-inference הרגיל של Ultralytics כפי שעושה היוצר; אינה מממשת fusion נוסף של ראשים או tracker. אין לנו עדיין אימות שה-checkpoint תואם לכל טענות ה-README. מקור ונתוני רישוי דורשים בדיקה לפני הפצה.
''')
code('''# 0. הגדרות
from pathlib import Path
INPUT_ROOT=Path('/kaggle/input')
WORK=Path('/kaggle/working')
RUN_TAG='yolosr_baseline_v1'
MODEL_HANDLE='rameezakther/enhanced-yolov8-l-on-seadronessee/pytorch/v1/6'
CHECKPOINT_FILE='last.pt'
LOCAL_WEIGHTS=''  # אם המודל מחובר כ-Input אפשר להגדיר כאן נתיב מדויק
SEA_YAML=''       # auto: beachguard_synth_ds_b1/data.yaml
SEA_SPLIT='val'
IMAGE_SIZES=[640,1344]
CONF=0.25
SAVE_MIN_CONF=0.01
NMS_IOU=0.60
MATCH_IOUS=[0.30,0.50]
MAX_DETECTIONS=300
MAX_IMAGES=None   # None = כל החלוקה; מספר = מדגם אבחוני בלבד
PREVIEW_COUNT=4
DEVICE=None
PERSON_CLASS_IDS=None  # ברירת מחדל לפי שמות; override רק אחרי בדיקת model.names
SEA_CLASS_OVERRIDE={}
POOL_RESULTS_ZIP=''  # אופציונלי; אחרת חיפוש אוטומטי ב-Input
POOL_RESULTS_DIR=''  # חלופה: תיקיית פלט הבריכה הפתוחה ב-Input
INCLUDE_WEIGHTS_IN_ZIP=False
CANONICAL={0:'swimmer',1:'distress',2:'out_of_water'}
''')
code('''# 1. התקנה וסביבה — לא מחליפים torch/torchvision
import sys,subprocess,os
os.environ['YOLO_AUTOINSTALL']='false'
subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics>=8.3,<9','kagglehub>=0.3,<2','pyyaml>=6,<7'])
import json,csv,hashlib,shutil,zipfile,re,time,platform,importlib.metadata as metadata
import numpy as np
import pandas as pd
import yaml
import torch
from PIL import Image,ImageOps,ImageDraw
from IPython.display import display,FileLink
from ultralytics import YOLO
import kagglehub
OUT=WORK/RUN_TAG;OUT.mkdir(parents=True,exist_ok=True)
if not 0<SAVE_MIN_CONF<=CONF<=1:raise ValueError('ספי confidence לא תקינים')
if not all(x>0 and x%32==0 for x in IMAGE_SIZES):raise ValueError('imgsz חייב להיות כפולה של 32')
if DEVICE is None:DEVICE=0 if torch.cuda.is_available() else 'cpu'
print('Torch:',torch.__version__,'CUDA:',torch.cuda.is_available(),'device:',DEVICE)
if torch.cuda.is_available():print(torch.cuda.get_device_name(0))
def save_json(path,obj):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def normalized(name):return re.sub('[^a-z0-9]','',str(name).lower())
ALIASES={'swimmer':0,'swimming':0,'distress':1,'drowning':1,'outofwater':2,'personoutofwater':2,'personoutwater':2}
'''+funcs(base['cells'][3]['source'],['class_map']))
md('''## 2. הורדת המשקולות וטעינה
מחפשים רק בנתיב המודל הנבחר, לעולם לא `best.pt` אקראי מהאימון הקודם. אפשר לשנות גרסת מודל במפורש, עם RUN_TAG חדש. שגיאת גישה מחייבת חיבור Model כ-Input או הרשאות בקאגל; אין לעקוף באמצעות checkpoint COCO.
''')
code('''def choose_checkpoint(root,filename):
 hits=sorted(Path(root).rglob(filename))
 if len(hits)!=1:raise ValueError(f'נדרש {filename} יחיד ב-{root}; נמצאו: {[str(p) for p in hits]}')
 return hits[0]
if LOCAL_WEIGHTS:
 weights=Path(LOCAL_WEIGHTS)
 if not weights.is_file():raise FileNotFoundError(weights)
 download_source='explicit local path'
else:
 # Match model owner/slug/framework/variation/version in attached Kaggle paths.
 rel=MODEL_HANDLE.split('/');owner,slug,framework,variation,version=rel
 attached=[]
 for p in INPUT_ROOT.rglob(CHECKPOINT_FILE):
  s=p.as_posix().lower()
  if slug.lower() in s and f'/{framework}/{variation}/{version}/' in s:attached.append(p)
 if len(attached)>1:raise ValueError('כמה עותקי משקולות; הגדר LOCAL_WEIGHTS במפורש')
 if attached:weights=attached[0];download_source='attached exact model/version'
 else:
  try:root=Path(kagglehub.model_download(MODEL_HANDLE))
  except Exception as e:
   raise RuntimeError(f'לא ניתן להוריד {MODEL_HANDLE}. חבר את המודל דרך Add Input → Models או הגדר LOCAL_WEIGHTS. שגיאה: {type(e).__name__}: {e}') from e
  weights=choose_checkpoint(root,CHECKPOINT_FILE);download_source='kagglehub.model_download'
if weights.stat().st_size<100000:raise ValueError('הקובץ קטן מדי עבור משקולות YOLO-SR')
try:model=YOLO(str(weights))
except Exception as e:
 save_json(OUT/'load_error.json',dict(path=str(weights),sha256=sha256(weights),error=repr(e)))
 raise RuntimeError('טעינת checkpoint YOLO-SR נכשלה. נשמר load_error.json. לא נוצר מודל חלופי ולא משקולות אקראיות. שלח את השגיאה לבדיקה.') from e
if model.task!='detect':raise ValueError(f'checkpoint אינו detect: {model.task}')
names={int(k):str(v) for k,v in model.names.items()}
if PERSON_CLASS_IDS is None:
 allowed={'swimmer','swimming','person','human','swimmerwithlifejacket','swimmerlifejacket','personwithlifejacket'}
 person_ids=sorted(k for k,v in names.items() if normalized(v) in allowed)
 if not person_ids:raise ValueError(f'אין מחלקת אדם מוכרת ב-{names}. בדוק PERSON_CLASS_IDS')
else:
 person_ids=list(PERSON_CLASS_IDS)
 if not person_ids or any(type(k)!=int or k not in names for k in person_ids):raise ValueError('PERSON_CLASS_IDS לא תקין')
head_info=[]
for name,module in model.model.named_modules():
 if module.__class__.__name__=='Detect':head_info.append(dict(module=name,type=type(module).__name__,nc=int(module.nc),nl=int(module.nl)))
model_record=dict(handle=MODEL_HANDLE,file=CHECKPOINT_FILE,loaded_path=str(weights),download_source=download_source,
 sha256=sha256(weights),bytes=weights.stat().st_size,names=names,person_class_ids=person_ids,
 ignored_class_ids=[k for k in names if k not in person_ids],detect_heads=head_info,
 classification_scope='person localization only; no distress classifier',inference='Author-style standard Ultralytics predict; no added head fusion/tracker')
save_json(OUT/'model_manifest.json',model_record)
print('Loaded:',weights,'| classes:',names,'| person IDs:',person_ids)
print('Detect heads:',head_info);model.info()
''')
md('''## 3. אותו דאטה ים — ולידציה לפני inference
אם SEA_YAML ריק מחפשים ds_b1, כולל ZIP. חסר label הוא שגיאה; label ריק הוא תמונה שלילית. לא משתמשים בצילומי Beach ללא אנשים במקום מאגר האנשים המתויג.
''')
# Reuse tested resolver/parser from the pool notebook.
source=base['cells'][7]['source']
helpers=funcs(source,['images_in','safe_extract','resolve_split','label_path','read_gt'])
select=funcs(source,['select_sea_yaml'])
code("IMAGE_EXT={'.jpg','.jpeg','.png','.bmp','.webp'}\n"+helpers+'\n\n'+select+'''
yp=select_sea_yaml();cfg=yaml.safe_load(yp.read_text(encoding='utf-8-sig'))
mapping=class_map(cfg['names'],SEA_CLASS_OVERRIDE)
paths=resolve_split(yp,cfg,SEA_SPLIT)
if not paths:raise ValueError('חלוקת הדאטה ריקה')
total_images=len(paths)
if MAX_IMAGES is not None:paths=paths[:MAX_IMAGES]
items=[]
for p in paths:
 items.append(dict(id='sea_'+hashlib.sha256(str(p).encode()).hexdigest()[:12],domain='sea',path=str(p),filename=p.name,
  labeled=True,gt=read_gt(p,mapping),sha256=sha256(p)))
save_json(OUT/'image_manifest.json',items)
save_json(OUT/'dataset.json',dict(yaml=str(yp),split=SEA_SPLIT,names=cfg['names'],mapping=mapping,total_available=total_images,
                               selected=len(items),sampled=MAX_IMAGES is not None))
print('Dataset:',yp,'split:',SEA_SPLIT,'images:',len(items),'/',total_images)
print('GT people:',sum(len(i['gt']) for i in items),'| by class:',
      {name:sum(g['cls']==c for i in items for g in i['gt']) for c,name in CANONICAL.items()})
if len(items)!=21 or sum(len(i['gt']) for i in items)!=116:
 print('שים לב: הספירות שונות מהריצה הקודמת (21 תמונות/116 אנשים); בדוק לפני השוואה.')
''')
md('''## 4. inference ושמירת תחזיות
שומרים גם סירות ב-raw_predictions.csv אך מסננים אותן מהערכת איתור אנשים. swimmer עם אפוד וללא אפוד נספרים כאדם; מבצעים NMS משותף למחלקות האדם כדי לא לספור את אותו אדם פעמיים, ושומרים את מספר התחזיות שהוסרו. משתמשים באותו NMS_IOU=0.60 כמו בהערכת הבריכה. אין סינון לפי כללי צורה או ים שעשויים להסתיר טעויות.
''')
code('''def nms_people(rows,threshold):
 kept=[]
 for row in sorted(rows,key=lambda x:-x['confidence']):
  b=[row[k] for k in ['x1','y1','x2','y2']]
  if all(iou(b,[q[k] for k in ['x1','y1','x2','y2']])<=threshold for q in kept):kept.append(row)
 return kept
'''+funcs(base['cells'][11]['source'],['iou'])+'''
settings=dict(model_sha=model_record['sha256'],person_ids=person_ids,images=[(i['sha256'],i['gt']) for i in items],
 imgsz=IMAGE_SIZES,confidence=CONF,min_conf=SAVE_MIN_CONF,nms_iou=NMS_IOU,match_ious=MATCH_IOUS,max_det=MAX_DETECTIONS)
signature=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
rp=OUT/'run_manifest.json'
if rp.exists() and json.loads(rp.read_text())['signature']!=signature:raise ValueError('ההגדרות השתנו; בחר RUN_TAG חדש')
save_json(rp,dict(signature=signature,settings=settings,python=platform.python_version(),device=str(DEVICE),
 packages={p:metadata.version(p) for p in ['ultralytics','torch','torchvision','kagglehub','numpy']}))
columns=['image_id','domain','filename','imgsz','raw_class','class_name','confidence','x1','y1','x2','y2']
raw_rows=[];person_rows=[];timings=[]
for size in IMAGE_SIZES:
 for j,item in enumerate(items):
  with Image.open(item['path']) as im:rgb=im.convert('RGB')
  start=time.perf_counter()
  try:r=model.predict(rgb,imgsz=size,conf=SAVE_MIN_CONF,iou=NMS_IOU,agnostic_nms=False,device=DEVICE,
                      max_det=MAX_DETECTIONS,verbose=False,save=False)[0]
  except Exception as e:
   save_json(OUT/'inference_error.json',dict(image=item['filename'],imgsz=size,error=repr(e)))
   raise
  local=[]
  for box,confidence,cl in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist()):
   row=dict(image_id=item['id'],domain='sea',filename=item['filename'],imgsz=size,raw_class=int(cl),
    class_name=names[int(cl)],confidence=float(confidence),x1=box[0],y1=box[1],x2=box[2],y2=box[3])
   raw_rows.append(row)
   if int(cl) in person_ids:local.append(row)
  kept=nms_people(local,NMS_IOU);person_rows.extend(kept)
  timings.append(dict(image_id=item['id'],imgsz=size,inference_ms=float(r.speed.get('inference',0)),
                      wall_seconds=time.perf_counter()-start,person_predictions=len(kept),removed_cross_class_nms=len(local)-len(kept)))
  if j%20==0 or j==len(items)-1:print(f'{size}: {j+1}/{len(items)}')
 pd.DataFrame(raw_rows,columns=columns).to_csv(OUT/'raw_predictions.csv',index=False)
 pd.DataFrame(person_rows,columns=columns).to_csv(OUT/'person_predictions.csv',index=False)
pred=pd.DataFrame(person_rows,columns=columns)
pd.DataFrame(timings).to_csv(OUT/'timings.csv',index=False)
''')
md('''## 5. מדדים — איתור אנשים בלבד
התאמה חד־חד־ערכית בסדר confidence יורד ב-IoU של 0.3 ושל 0.5. AP_truncated משתמש בתחזיות שנשמרו מעל SAVE_MIN_CONF; אינו COCO mAP. Precision/Recall בסף 0.25.
`recall_of_distress_people`: מתוך הדמויות המתויגות מצוקה, כמה קיבלו מסגרת אדם. אין למודל אפשרות לקבוע איזו מהן במצוקה. אין לחשב עבורו F1 של סיווג מצוקה באמצעות המצאת תווית.
''')
code(funcs(base['cells'][11]['source'],['match_image','ratio','prf','ap_truncated'])+'''
def detection_summary(rows,n_images):
 tp=sum(r['gt']>=0 and r['pred']>=0 for r in rows)
 fp=sum(r['gt']<0 for r in rows);fn=sum(r['pred']<0 for r in rows)
 result=dict(images=n_images,GT_people=tp+fn,TP_detection=tp,FP_detection=fp,FN_detection=fn,
  detection_precision=ratio(tp,tp+fp),detection_recall=ratio(tp,tp+fn),
  detection_F1=prf(tp,fp,fn)['F1'],FP_per_image=ratio(fp,n_images),duplicate_FP=sum(r['kind']=='duplicate_FP' for r in rows))
 for c,name in CANONICAL.items():
  total=sum(r['gt']==c for r in rows);found=sum(r['gt']==c and r['pred']>=0 for r in rows)
  result.update({f'GT_{name}':total,f'found_{name}':found,f'recall_of_{name}_people':ratio(found,total)})
 return result
metrics_rows=[];details=[];per_image=[]
for size in IMAGE_SIZES:
 full=pred[pred.imgsz==size].copy();full['class_id']=0
 for threshold in MATCH_IOUS:
  rows=[]
  for item in items:
   pp=[dict(cls=0,box=[p.x1,p.y1,p.x2,p.y2],conf=p.confidence) for p in full[(full.image_id==item['id'])&(full.confidence>=CONF)].itertuples()]
   rr=match_image(item['gt'],pp,threshold)
   rr=[dict(r,image_id=item['id'],imgsz=size,match_iou=threshold) for r in rr]
   rows.extend(rr);per_image.append(dict(image_id=item['id'],imgsz=size,match_iou=threshold,**detection_summary(rr,1)))
  metrics_rows.append(dict(model='YOLO-SR',domain='sea',imgsz=size,match_iou=threshold,conf=CONF,
    **detection_summary(rows,len(items)),AP_person_truncated=ap_truncated(items,full,threshold),ap_min_conf=SAVE_MIN_CONF))
  details.extend(rows)
metrics=pd.DataFrame(metrics_rows);detail=pd.DataFrame(details)
metrics.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(per_image).to_csv(OUT/'per_image_metrics.csv',index=False)
if len(detail):
 detail.to_json(OUT/'matches.json',orient='records',indent=2)
 detail[detail.kind!='matched'].to_csv(OUT/'detection_errors.csv',index=False)
display(metrics[['imgsz','match_iou','GT_people','TP_detection','FP_detection','FN_detection',
 'detection_recall','detection_precision','detection_F1','recall_of_distress_people']].round(3))
''')
md('''## 6. השוואה אוטומטית למודל הבריכה — רק כשהנתונים תואמים
חבר pool_baseline_v1_results.zip כ-Input, או את פלט המחברת הקודמת. נבדוק זהות תוכן תמונות ותיבות אמת, וגם conf, min_conf, NMS ו-max_det. לא משווים ריצות עם נתונים שונים. ההשוואה היא **איתור אנשים**, ולא סיווג מצוקה. העלאה ברזולוציה גבוהה אינה יוצרת מידע חדש, אך עשויה למנוע אובדן פרטים בהקטנה.
''')
code('''def dataset_signature(entries):
 rows=[]
 for i in entries:
  gs=sorted((int(g['cls']),*[round(float(x),4) for x in g['box']]) for g in (i['gt'] or []))
  rows.append((i['sha256'],gs))
 return hashlib.sha256(json.dumps(sorted(rows),sort_keys=True).encode()).hexdigest()
comparison=None;comparison_status='Pool results not attached'
archive=Path(POOL_RESULTS_ZIP) if POOL_RESULTS_ZIP else None
folder=Path(POOL_RESULTS_DIR) if POOL_RESULTS_DIR else None
if archive is None and folder is None:
 hits=sorted(INPUT_ROOT.rglob('pool_baseline_v1_results.zip'))
 if len(hits)==1:archive=hits[0]
 elif len(hits)>1:print('כמה ZIP-ים של הבריכה — הגדר POOL_RESULTS_ZIP')
 else:
  dirs=sorted(p.parent for p in INPUT_ROOT.rglob('model_manifest.json') if 'pool_baseline' in p.as_posix())
  if len(dirs)==1:folder=dirs[0]
if archive or folder:
 try:
  if archive:
   with zipfile.ZipFile(archive) as z:
    pm=pd.read_csv(z.open('metrics.csv'));old_items=json.loads(z.read('image_manifest.json'));old_run=json.loads(z.read('run_manifest.json'))
  else:
   pm=pd.read_csv(folder/'metrics.csv');old_items=json.loads((folder/'image_manifest.json').read_text());old_run=json.loads((folder/'run_manifest.json').read_text())
  old_sea=[i for i in old_items if i['domain']=='sea']
  if dataset_signature(old_sea)!=dataset_signature(items):raise ValueError('תמונות/תוויות שונות מריצת הבריכה')
  os_=old_run['settings']
  for k,val in [('confidence',CONF),('save_min_conf',SAVE_MIN_CONF),('nms_iou',NMS_IOU),('max_det',MAX_DETECTIONS)]:
   if os_.get(k)!=val:raise ValueError(f'פרמטר {k} שונה')
  common=['domain','imgsz','match_iou','conf','images','GT_people','TP_detection','FP_detection','FN_detection','detection_precision','detection_recall','FP_per_image']
  old=pm[pm.domain=='sea'][common].copy();old['model']='Pool checkpoint'
  new=metrics[common].copy();new['model']='YOLO-SR'
  comparison=pd.concat([old,new],ignore_index=True).sort_values(['imgsz','match_iou','model'])
  comparison.to_csv(OUT/'comparison_with_pool.csv',index=False);comparison_status='Verified same images, labels and operating settings'
  display(comparison[['model','imgsz','match_iou','TP_detection','FP_detection','FN_detection','detection_recall','detection_precision']].round(3))
 except Exception as e:comparison_status='Comparison skipped: '+str(e);print(comparison_status)
else:print('לא חוברו תוצאות הבריכה; בדיקת YOLO-SR נשמרת כרגיל.')
''')
md('''## 7. תחזיות וגרפים
ירוק=מסגרת אדם שהמודל מצא; שם המחלקה המקורית נשמר. אדום=תיבת אמת ללא התאמה (IoU=0.5) אם מופעל show_misses. כל התמונות נשמרות, לא רק דוגמאות מוצלחות. יש לבדוק אם ה-checkpoint אכן מזהה אנשים קטנים ולא מסתפק בסירות.
''')
code('''import matplotlib.pyplot as plt
for size in IMAGE_SIZES:
 folder=OUT/'vis'/str(size);folder.mkdir(parents=True,exist_ok=True)
 for j,item in enumerate(items):
  with Image.open(item['path']) as src:im=src.convert('RGB')
  draw=ImageDraw.Draw(im);lw=max(2,im.width//500)
  for p in pred[(pred.image_id==item['id'])&(pred.imgsz==size)&(pred.confidence>=CONF)].itertuples():
   draw.rectangle((p.x1,p.y1,p.x2,p.y2),outline=(20,185,90),width=lw)
   draw.text((p.x1,max(0,p.y1-14)),f'{p.class_name} {p.confidence:.2f}',fill=(20,185,90),stroke_width=1,stroke_fill='black')
  if len(detail):
   missing=detail[(detail.image_id==item['id'])&(detail.imgsz==size)&(detail.match_iou==.5)&(detail.kind=='missed')]
   for row in missing.itertuples():draw.rectangle(row.gt_box,outline=(235,40,45),width=lw)
  im.save(folder/(item['id']+'.jpg'),quality=94)
  if j<PREVIEW_COUNT:
   print(item['filename'],'imgsz',size,'green=prediction, red=missed reference');im.thumbnail((1100,700));display(im)
fig,ax=plt.subplots(figsize=(8,5))
plot=metrics[metrics.match_iou==.5]
x=np.arange(len(plot));ax.bar(x-.18,plot.detection_recall,.36,label='Person recall');ax.bar(x+.18,plot.detection_precision,.36,label='Person precision')
ax.set_xticks(x,plot.imgsz.astype(str));ax.set_ylim(0,1);ax.set(xlabel='Input size',ylabel='Score',title=f'YOLO-SR on {SEA_SPLIT} | conf={CONF} | IoU=0.5');ax.legend()
fig.tight_layout();fig.savefig(OUT/'detection_scores.png',dpi=160);display(fig);plt.close(fig)
''')
code('''# 8. סיכום וארכיון
summary=dict(model=model_record,dataset=str(yp),split=SEA_SPLIT,images=len(items),GT_people=sum(len(i['gt']) for i in items),
 comparison_status=comparison_status,metrics=json.loads(metrics.to_json(orient='records')),
 scope='Person localization only; no distress classification; no training',signature=signature,
 limitations=['Drone-trained model tested on synthetic sea people','No evidence of real-beach transfer from this run',
 'Source README architecture/performance claims not independently audited','Standard author-style inference; no added fusion/tracker'])
save_json(OUT/'summary.json',summary)
archive=WORK/(RUN_TAG+'_results.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in OUT.rglob('*'):
  if not p.is_file():continue
  rel=p.relative_to(OUT)
  if rel.parts[0]=='input_extracted':continue
  if not INCLUDE_WEIGHTS_IN_ZIP and p.suffix=='.pt':continue
  z.write(p,rel)
print('Saved:',archive);print('Comparison:',comparison_status);display(FileLink(str(archive)))
''')
n={'cells':cells,'metadata':base['metadata'],'nbformat':4,'nbformat_minor':5}
for i,c in enumerate(cells):c['id']=f'yolosr-{i:02d}'
for c in cells:
 if c['cell_type']=='code':ast.parse(c['source'])
p=Path('notebooks/02_yolosr_sea_baseline_kaggle.ipynb');p.write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf-8');print(p,len(cells),'cells')
