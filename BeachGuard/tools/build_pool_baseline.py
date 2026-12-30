import json,textwrap
from pathlib import Path
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=textwrap.dedent(s).strip()+'\n'))
def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=textwrap.dedent(s).strip()+'\n'))
md('''# BeachGuard — 01: בדיקת מודל הבריכה על בריכה ועל ים
**מטרה:** הורדת `tonett/drowningv1/best.pt`, בדיקת המחלקות והרצה ללא אימון. בסיס להשוואת התאמה לים בהמשך.

### הכנה בקאגל
1. Settings → Internet On. מומלץ GPU T4; אפשר גם CPU איטי יותר.
2. Add Input → הדאטה שלנו `beachguard_synth_ds_b1` עם `images`, `labels`, `data.yaml`, או ZIP שלו. ברירת המחדל היא **val**, לא test.
3. לתמונות בריכה משלך: חבר Dataset עם תיקייה בשם `pool_images`, או כתוב נתיב ב־`POOL_IMAGES_DIR`. אם יש גם תוויות YOLO כתוב `POOL_YAML`.
4. להרצת smoke test בלבד מורידים כברירת מחדל גם שתי תמונות דוגמה ממאגר GitHub חיצוני. מקורן מתועד; הן אינן מדגם בריכה עצמאי או הערכה כמותית. יש לבדוק מה הן מציגות בפועל. ניתן לבטל `DOWNLOAD_POOL_DEMOS`.
5. Run All. הקלטים מוצגים לפני ההרצה; אם נמצאו כמה מאגרי ים המחברת עוצרת עם רשימה ומבקשת נתיב חד־משמעי.

**פלט:** משקולות וחתימה, שמות מחלקות, תחזיות CSV, תמונות מסומנות, מדדים לפי תחום/גודל/IoU, מטריצות בלבול, קובצי שגיאות ו־ZIP להורדה. אין אישורים דרך widgets ואין אימון.

לפי תיעוד היוצר, המודל YOLOv8m אומן ב־SwimmingXDrowningv4 ולאחר מכן ב־drowningdetectiontonet. הוא מתואר כמודל לבריכות עם swimming/drowning. הרכב התמונות ותוקף התוויות לא אומתו אצלנו. לכן קודם בודקים את ה-checkpoint עצמו. הרישיון ותנאי הדאטה מתועדים חלקית; אין להציג תוצאות היוצר כתוצאות שלנו.
מקורות: https://huggingface.co/tonett/drowningv1 ; https://github.com/nixbel/Real-Time-Drowning-Detection-using-YOLOv8-Prototype-and-Training ; https://docs.ultralytics.com/modes/predict/
''')
code('''# 0. הגדרות — לפני Run All
from pathlib import Path
INPUT_ROOT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
RUN_TAG = 'pool_baseline_v1'  # שנה תג אם משנים מודל/דאטה/פרמטרים
MODEL_REPO = 'tonett/drowningv1'
MODEL_FILE = 'best.pt'
MODEL_REVISION = 'main'  # resolved commit SHA נרשם בפלט; אפשר לקבע ל-SHA בריצה הבאה
LOCAL_WEIGHTS = ''      # אופציונלי: נתיב מפורש ל-checkpoint שכבר חיברת
SEA_YAML = ''          # למשל /kaggle/input/datasets/shalompriav/dataset-b1/beachguard_synth_ds_b1/data.yaml
SEA_SPLIT = 'val'       # train / val / test / all. test רק אחרי שהגדרות ההערכה נקבעו
SEA_IMAGES_DIR = ''     # חלופה ללא תוויות — תמונות בלבד. אל תשתמש בתיקיית Beach הריקה מאנשים כבדיקת מצוקה
POOL_YAML = ''          # אם יש מאגר בריכה עם תוויות YOLO
POOL_SPLIT = 'val'
POOL_IMAGES_DIR = ''    # אם ריק: מחפש תיקייה ששמה pool_images
DOWNLOAD_POOL_DEMOS = True
IMAGE_SIZES = [640, 1344]
CONF = 0.25             # סף הדיווח והתצוגה; אין לכוון לפי test
SAVE_MIN_CONF = 0.01    # לשמירת תחזיות ועקומות AP; המדד מסומן AP_truncated
NMS_IOU = 0.60          # הסרת תחזיות כפולות; שונה מסף התאמה ל-GT
MATCH_IOUS = [0.30, 0.50]
MAX_IMAGES_PER_DOMAIN = None  # None = כל החלוקה. מספר = מדגם אבחוני בלבד, לא הערכה מלאה
PREVIEW_PER_DOMAIN = 4
MAX_DETECTIONS = 300
DEVICE = None          # None בוחר GPU ראשון אם קיים, אחרת CPU
MANUAL_MODEL_MAP = {}   # למשל {0:'swimmer',1:'distress'} רק אם שמות checkpoint עמומים; לא לנחש IDs
DATA_CLASS_OVERRIDES = {'sea':{}, 'pool':{}} # למשל {'sea':{0:'swimmer',1:'distress'}, 'pool':{}}
CANONICAL = {0:'swimmer',1:'distress',2:'out_of_water'}
INCLUDE_WEIGHTS_IN_ZIP = False
''')
md('''## 1. התקנה ובדיקת סביבה
לא מתקינים מחדש torch/torchvision ולא מתקינים Gradio או Diffusers. אם torch כבר לא תקין בסשן בעקבות התקנות קודמות, התחל סשן Kaggle חדש. תא ההתקנה עצמו אינו דורש API key.
''')
code('''import sys,subprocess,os
os.environ['YOLO_AUTOINSTALL']='false'
subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics>=8.3,<9',
    'huggingface_hub>=0.36,<2','pyyaml>=6,<7'])
import json,csv,hashlib,shutil,zipfile,re,time,platform,importlib.metadata as metadata
import numpy as np
import pandas as pd
import yaml
import torch
from PIL import Image,ImageOps,ImageDraw,ImageFont
from IPython.display import display,FileLink
from ultralytics import YOLO
from huggingface_hub import HfApi,hf_hub_download
OUT=WORK/RUN_TAG;OUT.mkdir(parents=True,exist_ok=True)
if not 0<SAVE_MIN_CONF<=CONF<=1:raise ValueError('נדרש 0 < SAVE_MIN_CONF <= CONF <= 1')
if not all(x>0 and x%32==0 for x in IMAGE_SIZES):raise ValueError('imgsz חייב להיות כפולה חיובית של 32')
if DEVICE is None:DEVICE=0 if torch.cuda.is_available() else 'cpu'
print('PyTorch:',torch.__version__,'| CUDA:',torch.cuda.is_available(),'| device:',DEVICE)
if torch.cuda.is_available():print(torch.cuda.get_device_name(0))
print('Output:',OUT)
def save_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def normalized(name):return re.sub('[^a-z0-9]','',str(name).lower())
ALIASES={'swimmer':0,'swimming':0,'normalswimming':0,'distress':1,'drowning':1,
 'personinwaterdistress':1,'outofwater':2,'personoutofwater':2,'personoutwater':2}
def class_map(names,override=None):
    names=dict(enumerate(names)) if isinstance(names,list) else {int(k):v for k,v in names.items()}
    result={}
    for i,name in names.items():
        target=(override or {}).get(i,(override or {}).get(str(i),name))
        k=normalized(target)
        if k not in ALIASES:raise ValueError(f'מחלקה לא מוכרת: {i}={name!r}. הגדר מיפוי מפורש במקום לנחש.')
        result[i]=ALIASES[k]
    if len(set(result.values()))!=len(result):raise ValueError('מיפוי מרובה מחלקות לאותה תווית אינו מאושר אוטומטית')
    return result
''')
md('''## 2. הורדת checkpoint ובדיקת מחלקות
שומרים את ה־commit המדויק ואת SHA-256 של הקובץ. `best.pt` אינו מוחלף אוטומטית במודל COCO אם ההורדה נכשלת. ניתן להמשיך מאותו קובץ באימון עתידי; תחילה צריך לוודא התאמה סמנטית של התוויות.
''')
code('''if LOCAL_WEIGHTS:
    weights=Path(LOCAL_WEIGHTS)
    if not weights.is_file():raise FileNotFoundError(weights)
    model_revision='local'
else:
    info=HfApi().model_info(MODEL_REPO,revision=MODEL_REVISION)
    model_revision=info.sha
    available={x.rfilename for x in info.siblings}
    if MODEL_FILE not in available:raise FileNotFoundError(f'{MODEL_FILE} חסר; קבצים זמינים: {sorted(available)}')
    weights=Path(hf_hub_download(repo_id=MODEL_REPO,filename=MODEL_FILE,revision=model_revision,
                                local_dir=OUT/'weights'))
if weights.stat().st_size<100000:raise ValueError('הורד קובץ קטן מדי; ייתכן pointer או דף שגיאה במקום משקולות')
model=YOLO(str(weights))
if model.task!='detect':raise ValueError(f'נדרש detection checkpoint; התקבל {model.task}')
MODEL_MAP=class_map(model.names,MANUAL_MODEL_MAP)
if not {0,1}<=set(MODEL_MAP.values()):raise ValueError('ה-checkpoint אינו כולל גם שחייה וגם מצוקה')
print('Checkpoint classes:',model.names,'| canonical mapping:',MODEL_MAP)
model.info()
model_record=dict(repo=MODEL_REPO,file=MODEL_FILE,resolved_revision=model_revision,sha256=sha256(weights),
                  bytes=weights.stat().st_size,names=model.names,canonical_map=MODEL_MAP,
                  task=model.task,provenance='Creator describes pool use; source composition not independently verified')
save_json(OUT/'model_manifest.json',model_record)
print('SHA-256:',model_record['sha256'])
''')
md('''## 3. איתור דאטה — ZIP, תיקייה או YAML
ל־ds_b1 תוויות swimmer/distress. אם נוספה מחלקת חוף היא נשארת `out_of_water`; מודל דו־מחלקתי אינו יכול לחזות אותה, והיא אינה הופכת אוטומטית לשחיין.

קובץ תוויות ריק הוא תמונה ללא אנשים. קובץ תוויות חסר במאגר מתויג הוא **שגיאה**, ולא שלילית. נתיבי YAML ישנים כגון `/kaggle/working/...` נפתרים מול מיקום המאגר המחובר. לא מחלצים backgrounds.zip או people.zip של מחולל במקום מאגר YOLO.
''')
code('''IMAGE_EXT={'.jpg','.jpeg','.png','.bmp','.webp'}
def images_in(folder):return sorted(p for p in Path(folder).rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXT)
def safe_extract(path,target):
    target=Path(target);target.mkdir(parents=True,exist_ok=True)
    marker=target/'extracted.sha256';h=sha256(path)
    if marker.exists() and marker.read_text()==h:return target
    with zipfile.ZipFile(path) as z:
        for zi in z.infolist():
            q=(target/zi.filename).resolve()
            if not q.is_relative_to(target.resolve()) or ((zi.external_attr>>16)&0o170000)==0o120000:
                raise ValueError('ZIP מכיל נתיב או קישור לא תקין')
        z.extractall(target)
    marker.write_text(h);return target

def select_sea_yaml():
    if SEA_YAML:
        p=Path(SEA_YAML)
        if not p.is_file():raise FileNotFoundError(p)
        return p
    candidates=list(INPUT_ROOT.rglob('data.yaml'))+list(INPUT_ROOT.rglob('data.yml'))
    preferred=[p for p in candidates if 'beachguard_synth_ds_b1' in str(p).lower()]
    if preferred:candidates=preferred
    else:candidates=[p for p in candidates if any(t in str(p).lower() for t in ['beachguard','ds_b1','dataset-b1'])]
    if not candidates:
        archives=sorted(INPUT_ROOT.rglob('beachguard_synth_ds*.zip'))
        if len(archives)>1:raise ValueError('כמה ZIP-ים של דאטה ים; ציין SEA_YAML אחרי חילוץ המאגר הרצוי')
        if archives:
            root=safe_extract(archives[0],OUT/'input_extracted'/archives[0].stem)
            candidates=list(root.rglob('data.yaml'))+list(root.rglob('data.yml'))
    candidates=sorted(set(candidates))
    if len(candidates)!=1:raise ValueError('חבר מאגר YOLO של הים או הגדר SEA_YAML. מועמדים: '+str([str(p) for p in candidates]))
    return candidates[0]

def resolve_split(yaml_path,cfg,split):
    entry=cfg.get(split)
    if entry is None:raise ValueError(f'{yaml_path}: אין split={split}')
    if isinstance(entry,list):
        all_paths=[]
        for v in entry:all_paths.extend(resolve_split(yaml_path,dict(cfg,**{split:v}),split))
        return sorted(set(all_paths))
    p=Path(str(entry));bases=[yaml_path.parent]
    declared=Path(str(cfg.get('path','')))
    bases.extend([declared,yaml_path.parent/declared])
    options=[]
    if p.is_absolute():options.append(p)
    else:options.extend(b/p for b in bases)
    # standard YOLO layout relocated from the creator's filesystem
    options.extend([yaml_path.parent/'images'/split,yaml_path.parent.parent/'images'/split])
    found=[]
    for candidate in options:
        if candidate.exists() and candidate.resolve() not in [x.resolve() for x in found]:found.append(candidate)
    if not found:raise FileNotFoundError(f'{yaml_path}: לא נפתר {split}={entry}')
    # YAML relative to its own location wins over a stale declared training path
    target=found[0]
    if target.is_dir():return images_in(target)
    if target.suffix.lower()=='.txt':
        result=[]
        for line in target.read_text().splitlines():
            if not line.strip():continue
            q=Path(line.strip());q=q if q.is_absolute() else target.parent/q
            if not q.is_file():raise FileNotFoundError(f'רשימת התמונות מכילה נתיב חסר: {q}')
            result.append(q)
        return sorted(set(result))
    if target.suffix.lower() in IMAGE_EXT:return [target]
    raise ValueError(f'נתיב תמונות לא נתמך: {target}')

def label_path(image):
    parts=list(image.parts)
    idx=[i for i,v in enumerate(parts) if v.lower()=='images']
    if not idx:raise ValueError(f'למאגר מתויג נדרש images/... לצד labels/...: {image}')
    parts[idx[-1]]='labels';return Path(*parts).with_suffix('.txt')

def read_gt(image,mapping):
    with Image.open(image) as im:
        if im.getexif().get(274,1)!=1:raise ValueError(f'{image}: EXIF מסובב; יש לנרמל תמונה ותיבות יחד לפני הערכה')
        w,h=im.size
    lp=label_path(image)
    if not lp.is_file():raise FileNotFoundError(f'תווית חסרה (לא שלילית): {lp}')
    rows=[]
    for line in lp.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        a=line.split()
        if len(a)!=5:raise ValueError(f'{lp}: נדרשות 5 עמודות detection YOLO')
        ci=float(a[0]);v=np.array(a[1:],float)
        if not ci.is_integer() or int(ci) not in mapping:raise ValueError(f'{lp}: class ID לא מוכר')
        if not np.isfinite(v).all() or not ((v>=0)&(v<=1)).all() or min(v[2:])<=0:raise ValueError(f'{lp}: תיבה לא תקינה')
        xc,yc,bw,bh=v;box=[(xc-bw/2)*w,(yc-bh/2)*h,(xc+bw/2)*w,(yc+bh/2)*h]
        if box[0]<-1 or box[1]<-1 or box[2]>w+1 or box[3]>h+1:raise ValueError(f'{lp}: תיבה חורגת מהתמונה')
        box=[max(0,box[0]),max(0,box[1]),min(w,box[2]),min(h,box[3])]
        rows.append(dict(cls=mapping[int(ci)],box=box))
    return rows

items=[];dataset_records=[]
def add_domain(domain,yaml_path=None,folder=None,split='val',qualitative=False):
    if yaml_path:
        yp=Path(yaml_path);cfg=yaml.safe_load(yp.read_text(encoding='utf-8-sig'))
        mapping=class_map(cfg['names'],DATA_CLASS_OVERRIDES.get(domain,{}))
        splits=[s for s in ['train','val','test'] if cfg.get(s) is not None] if split=='all' else [split]
        paths=[]
        for sp in splits:paths.extend(resolve_split(yp,cfg,sp))
        paths=sorted(set(paths));root=yp.parent
        dataset_records.append(dict(domain=domain,yaml=str(yp),split=split,names=cfg['names'],mapping=mapping))
    else:
        root=Path(folder);paths=images_in(root);mapping=None
        dataset_records.append(dict(domain=domain,folder=str(root),split='unlabeled',qualitative=True))
    if not paths:raise ValueError(f'{domain}: אין תמונות')
    total=len(paths)
    if MAX_IMAGES_PER_DOMAIN is not None:paths=paths[:MAX_IMAGES_PER_DOMAIN]
    for path in paths:
        key=hashlib.sha256(str(path).encode()).hexdigest()[:12]
        items.append(dict(id=domain+'_'+key,domain=domain,path=str(path),filename=path.name,
           labeled=bool(yaml_path),gt=read_gt(path,mapping) if yaml_path else None,sha256=sha256(path)))
    print(domain,':',len(paths),'/',total,'images |', 'labeled' if yaml_path else 'visual check only')

if SEA_IMAGES_DIR:add_domain('sea',folder=SEA_IMAGES_DIR)
else:add_domain('sea',yaml_path=select_sea_yaml(),split=SEA_SPLIT)
if POOL_YAML:add_domain('pool',yaml_path=POOL_YAML,split=POOL_SPLIT)
else:
    dirs=[Path(POOL_IMAGES_DIR)] if POOL_IMAGES_DIR else sorted(p for p in INPUT_ROOT.rglob('pool_images') if p.is_dir())
    if len(dirs)>1:raise ValueError('כמה תיקיות pool_images; ציין POOL_IMAGES_DIR')
    if dirs:add_domain('pool',folder=dirs[0])
    elif DOWNLOAD_POOL_DEMOS:
        import urllib.request
        folder=OUT/'pool_demo_inputs';folder.mkdir(exist_ok=True);sources=[]
        for name in ['test.jpg','test2.jpg']:
            url='https://raw.githubusercontent.com/tleeds1/Drown_detection/main/images/'+name
            dest=folder/name
            try:
                if not dest.exists():
                    with urllib.request.urlopen(url,timeout=60) as response:payload=response.read()
                    dest.write_bytes(payload)
                with Image.open(dest) as im:im.verify()
                sources.append(dict(file=name,url=url,sha256=sha256(dest)))
            except Exception as e:
                print('דוגמת בריכה לא הורדה:',name,type(e).__name__,str(e)[:160])
                if dest.exists():dest.unlink()
        save_json(OUT/'pool_demo_sources.json',sources)
        if sources:add_domain('pool_demo',folder=folder,qualitative=True)
        else:print('אין דוגמאות בריכה. חבר pool_images; בדיקת הים תמשיך.')
    else:print('אין תמונות בריכה. חבר pool_images או הגדר נתיב והריץ מחדש.')
# duplicates across domains can make apparent transfer misleading
hash_domains={}
for i in items:hash_domains.setdefault(i['sha256'],set()).add(i['domain'])
leaks=[h for h,v in hash_domains.items() if len(v)>1]
if leaks:raise ValueError('אותן תמונות נמצאו בשני תחומים; הפרד מקורות לפני ההשוואה')
save_json(OUT/'datasets.json',dataset_records)
save_json(OUT/'image_manifest.json',items)
print('Sea GT classes:',sorted({CANONICAL[g['cls']] for i in items if i['domain']=='sea' and i['gt'] is not None for g in i['gt']}))
unsupported={g['cls'] for i in items if i['gt'] is not None for g in i['gt']}-set(MODEL_MAP.values())
if unsupported:print('המודל אינו יכול לחזות:',[CANONICAL[c] for c in unsupported],'; נשמר במדדים ולא ממופה למחלקה אחרת')
for domain in sorted({i['domain'] for i in items}):
    first=next(i for i in items if i['domain']==domain)
    with Image.open(first['path']) as im:
        im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((900,550));print(domain,first['filename']);display(im)
''')
md('''## 4. הרצת inference — בלי אימון
כל תמונה עוברת אותם ספי ביטחון ו־NMS בשתי הרזולוציות. נשמרות תחזיות מ־0.01, אבל תצוגה והמדדים התפעוליים משתמשים ב־0.25. אין החלפת checkpoint או התאמת סף אוטומטית.

אם מריצים שוב עם שינוי בהגדרות או בדאטה, יש לבחור RUN_TAG חדש כדי לא לערבב תוצאות. הורדות ה-Hub עצמן נשמרות במטמון.
''')
code('''settings=dict(model_sha=model_record['sha256'],model_map=MODEL_MAP,images=[(i['id'],i['sha256'],i['gt']) for i in items],
    imgsz=IMAGE_SIZES,confidence=CONF,save_min_conf=SAVE_MIN_CONF,nms_iou=NMS_IOU,match_ious=MATCH_IOUS,max_det=MAX_DETECTIONS)
signature=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
run_path=OUT/'run_manifest.json'
if run_path.exists():
    previous=json.loads(run_path.read_text())
    if previous['signature']!=signature:raise ValueError('תצורה/דאטה השתנו. שנה RUN_TAG כדי לשמור ריצות נפרדות')
packages={p:metadata.version(p) for p in ['ultralytics','torch','torchvision','huggingface_hub','numpy','pillow']}
save_json(run_path,dict(signature=signature,settings=settings,packages=packages,python=platform.python_version(),device=str(DEVICE)))
pred_rows=[];timings=[]
for size in IMAGE_SIZES:
    for j,item in enumerate(items):
        t=time.perf_counter()
        with Image.open(item['path']) as raw_image:source_image=ImageOps.exif_transpose(raw_image).convert('RGB')
        r=model.predict(source=source_image,imgsz=size,conf=SAVE_MIN_CONF,iou=NMS_IOU,
                        device=DEVICE,batch=1,max_det=MAX_DETECTIONS,verbose=False,save=False)[0]
        elapsed=time.perf_counter()-t
        timings.append(dict(image_id=item['id'],domain=item['domain'],imgsz=size,wall_seconds=elapsed,
            inference_ms=float(r.speed.get('inference',0)),n_predictions=len(r.boxes)))
        for b,confidence,cls in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist()):
            pred_rows.append(dict(image_id=item['id'],domain=item['domain'],filename=item['filename'],imgsz=size,
               raw_class=int(cls),class_id=MODEL_MAP[int(cls)],confidence=float(confidence),x1=b[0],y1=b[1],x2=b[2],y2=b[3]))
        if j%20==0 or j==len(items)-1:print(f'{size}: {j+1}/{len(items)}')
    # partial CSV retained even if a later run is interrupted
    pd.DataFrame(pred_rows,columns=['image_id','domain','filename','imgsz','raw_class','class_id','confidence','x1','y1','x2','y2']).to_csv(OUT/'predictions.csv',index=False)
pred=pd.DataFrame(pred_rows,columns=['image_id','domain','filename','imgsz','raw_class','class_id','confidence','x1','y1','x2','y2'])
pd.DataFrame(timings).to_csv(OUT/'timings.csv',index=False)
print('Saved predictions:',len(pred),'| time includes preprocessing; first inference may have warm-up overhead')
''')
md('''## 5. הערכה: איתור אנשים בנפרד מסיווג מצוקה
התאמה חד־חד־ערכית לפי IoU, בסדר ביטחון יורד. בספירת זיהוי מתאימים בלי קשר למחלקה; בסיווג טעות מחלקה נספרת כ-FN למחלקת האמת ו-FP למחלקת התחזית. כפילות היא FP ולא TP נוסף.

`AP_truncated` מחושב רק מהתחזיות שנשמרו מעל `SAVE_MIN_CONF`, עם מעטפת precision–recall רציפה; זה אינו COCO mAP50–95 ואינו בהכרח זהה למימוש Ultralytics. סף 0.3 אינו AP50. מקרה ללא GT/ללא תחזיות מקבל NaN במדד שאינו מוגדר, ולא 100%.

לתמונות הדגמה ללא GT אין Recall/Precision. עמודת confidence היא ציון המודל ולא אומדן איכות. התוויות המקוריות swimmer/distress בדאטה הים הן הגדרות הפרויקט; לא אומתו כאבחון טביעה.
''')
code('''def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0]));iy=max(0,min(a[3],b[3])-max(a[1],b[1]))
    den=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-ix*iy
    return ix*iy/den if den>0 else 0.0

def prediction_list(frame):
    return [dict(cls=int(p.class_id),box=[p.x1,p.y1,p.x2,p.y2],conf=float(p.confidence)) for p in frame.itertuples()]

def match_image(gt,predictions,threshold):
    used=set();rows=[]
    for p in sorted(predictions,key=lambda x:-x['conf']):
        choices=[(iou(p['box'],g['box']),j) for j,g in enumerate(gt) if j not in used]
        v,j=max(choices,default=(0,None))
        if j is not None and v>=threshold:
            used.add(j);g=gt[j]
            rows.append(dict(kind='matched',gt=g['cls'],pred=p['cls'],iou=v,confidence=p['conf'],
                             box=p['box'],gt_box=g['box']))
        else:
            duplicate=any(iou(p['box'],g['box'])>=threshold for g in gt)
            rows.append(dict(kind='duplicate_FP' if duplicate else 'unmatched_FP',gt=-1,pred=p['cls'],
                             iou=0.,confidence=p['conf'],box=p['box'],gt_box=None))
    for j,g in enumerate(gt):
        if j not in used:rows.append(dict(kind='missed',gt=g['cls'],pred=-1,iou=0.,confidence=None,box=None,gt_box=g['box']))
    return rows

def ratio(a,b):return a/b if b else float('nan')
def prf(tp,fp,fn):return dict(precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),F1=ratio(2*tp,2*tp+fp+fn))
def summarize(rows,n_images):
    matched=[r for r in rows if r['gt']>=0 and r['pred']>=0]
    tp=len(matched);fp=sum(r['gt']<0 for r in rows);fn=sum(r['pred']<0 for r in rows)
    result=dict(images=n_images,GT_people=tp+fn,TP_detection=tp,FP_detection=fp,FN_detection=fn,
       detection_precision=ratio(tp,tp+fp),detection_recall=ratio(tp,tp+fn),FP_per_image=ratio(fp,n_images),
       duplicate_FP=sum(r['kind']=='duplicate_FP' for r in rows),cls_acc_on_detected=ratio(sum(r['gt']==r['pred'] for r in matched),tp))
    for c,name in CANONICAL.items():
        ct=sum(r['gt']==c and r['pred']==c for r in rows)
        cf=sum(r['pred']==c and r['gt']!=c for r in rows)
        cn=sum(r['gt']==c and r['pred']!=c for r in rows)
        result.update({f'{name}_{k}':v for k,v in dict(TP=ct,FP=cf,FN=cn,**prf(ct,cf,cn)).items()})
    return result

def ap_truncated(domain_items,frame,threshold,target=None):
    # target=None: class-agnostic person AP; otherwise class-specific AP
    refs={i['id']:[g for g in i['gt'] if target is None or g['cls']==target] for i in domain_items}
    count=sum(map(len,refs.values()))
    if count==0:return float('nan')
    if target is not None:frame=frame[frame.class_id==target]
    flags=[];used={k:set() for k in refs}
    for p in frame.sort_values('confidence',ascending=False).itertuples():
        gs=refs[p.image_id];box=[p.x1,p.y1,p.x2,p.y2]
        opts=[(iou(box,g['box']),j) for j,g in enumerate(gs) if j not in used[p.image_id]]
        v,j=max(opts,default=(0,None));hit=j is not None and v>=threshold
        flags.append(int(hit))
        if hit:used[p.image_id].add(j)
    if not flags:return 0.0
    tp=np.cumsum(flags);fp=np.cumsum(1-np.array(flags));rec=tp/count;precision=tp/(tp+fp)
    mr=np.r_[0.,rec,1.];mp=np.r_[1.,precision,0.];mp=np.maximum.accumulate(mp[::-1])[::-1]
    return float(np.sum(np.diff(mr)*mp[1:]))

summary=[];details=[];per_image=[]
for domain in sorted({i['domain'] for i in items if i['labeled']}):
    subset=[i for i in items if i['domain']==domain and i['labeled']]
    for size in IMAGE_SIZES:
        full=pred[(pred.domain==domain)&(pred.imgsz==size)]
        for threshold in MATCH_IOUS:
            rows=[]
            for item in subset:
                pp=prediction_list(full[(full.image_id==item['id'])&(full.confidence>=CONF)])
                rr=match_image(item['gt'],pp,threshold)
                rr=[dict(r,image_id=item['id'],domain=domain,imgsz=size,match_iou=threshold) for r in rr]
                rows.extend(rr)
                per_image.append(dict(image_id=item['id'],domain=domain,imgsz=size,match_iou=threshold,**summarize(rr,1)))
            summary.append(dict(domain=domain,imgsz=size,match_iou=threshold,conf=CONF,
                **summarize(rows,len(subset)),AP_person_truncated=ap_truncated(subset,full,threshold),
                AP_distress_truncated=ap_truncated(subset,full,threshold,1),ap_min_conf=SAVE_MIN_CONF))
            details.extend(rows)
metrics=pd.DataFrame(summary);detail=pd.DataFrame(details)
metrics.to_csv(OUT/'metrics.csv',index=False)
pd.DataFrame(per_image).to_csv(OUT/'per_image_metrics.csv',index=False)
if len(detail):detail.to_json(OUT/'matches.json',orient='records',indent=2)
if len(metrics):
    display(metrics[['domain','imgsz','match_iou','GT_people','TP_detection','FP_detection','FN_detection',
       'detection_recall','detection_precision','distress_recall','distress_precision','distress_F1']].round(3))
    print('המדדים המלאים ב-metrics.csv; דווח על תחום ורזולוציה ליד כל מספר.')
else:print('אין תוויות אמת — נשמרו תחזיות בלבד.')
''')
md('''## 6. תמונות תחזית, תצוגה מקורית וניתוח שגיאות
ירוק=שחיין, אדום=חשד למצוקה, כחול=מחוץ למים. מספר ליד תיבה מפנה ל-review_candidates.csv. התוויות הגרפיות אינן תוויות אמת. סקירת pool_demo אינה מוכיחה ביצועים בבריכה, וייתכן חפיפה עם מאגר אימון המקור.
''')
code('''COLORS={0:(20,170,100),1:(230,45,50),2:(40,100,230)}
def open_visual(item):
    with Image.open(item['path']) as im:
        return (im.convert('RGB') if item['labeled'] else ImageOps.exif_transpose(im).convert('RGB'))
review=[]
for domain in sorted({i['domain'] for i in items}):
    subset=[i for i in items if i['domain']==domain]
    for size in IMAGE_SIZES:
        folder=OUT/'vis'/domain/str(size);folder.mkdir(parents=True,exist_ok=True)
        for j,item in enumerate(subset):
            im=open_visual(item);d=ImageDraw.Draw(im);lw=max(2,im.width//500)
            pp=pred[(pred.image_id==item['id'])&(pred.imgsz==size)&(pred.confidence>=CONF)]
            for k,p in enumerate(pp.itertuples(),1):
                b=(p.x1,p.y1,p.x2,p.y2);col=COLORS[p.class_id]
                d.rectangle(b,outline=col,width=lw)
                d.text((p.x1,max(0,p.y1-14)),f'{k} {CANONICAL[p.class_id]} {p.confidence:.2f}',fill=col,stroke_width=1,stroke_fill='black')
                review.append(dict(image_id=item['id'],domain=domain,imgsz=size,candidate=k,pred_class=CANONICAL[p.class_id],confidence=p.confidence,
                    x1=p.x1,y1=p.y1,x2=p.x2,y2=p.y2,truth='',notes=''))
            review.append(dict(image_id=item['id'],domain=domain,imgsz=size,candidate='MISSED',truth='',notes='Check entire original image for people not predicted'))
            im.save(folder/(item['id']+'.jpg'),quality=94)
            if j<PREVIEW_PER_DOMAIN:
                print(domain,size,item['filename'],'detections:',len(pp));im.thumbnail((1100,700));display(im)
pd.DataFrame(review).to_csv(OUT/'review_candidates.csv',index=False,encoding='utf-8-sig')
if len(detail):
    errors=detail[(detail.gt!=detail.pred)|(detail.kind!='matched')].copy()
    errors.to_csv(OUT/'errors.csv',index=False)
    import matplotlib.pyplot as plt
    for (domain,size,threshold),sub in detail.groupby(['domain','imgsz','match_iou']):
        matrix=np.zeros((4,4),dtype=int)
        for r in sub.itertuples():matrix[r.gt if r.gt>=0 else 3,r.pred if r.pred>=0 else 3]+=1
        fig,ax=plt.subplots(figsize=(7,5));ax.imshow(matrix,cmap='Blues')
        labels=['swimmer','distress','out_of_water','unmatched/missed']
        ax.set_xticks(range(4),labels,rotation=25,ha='right');ax.set_yticks(range(4),labels)
        for a in range(4):
            for b in range(4):ax.text(b,a,str(matrix[a,b]),ha='center',va='center',color='white' if matrix[a,b]>matrix.max()/2 else 'black')
        ax.set(xlabel='Prediction',ylabel='Reference',title=f'Pool checkpoint | {domain} | imgsz={size} | IoU={threshold}')
        fig.tight_layout();fig.savefig(OUT/f'confusion_{domain}_{size}_iou{threshold}.png',dpi=160);display(fig);plt.close(fig)
    print('שגיאות:',len(errors),'| errors.csv. נתח בנפרד פספוסים, סיווג מוטעה ו-FP.')
''')
md('''## 7. סיכום ושמירת פלט
כדי להחליט אם המודל בסיס מתאים: בדוק קודם שמות מחלקות ופלט בריכה, ואז את פער הים. אין להסיק מהיעדר תחזיות שהמשקולות אינן נטענות — השווה רזולוציות ובדוק את התחזיות החלשות בקובץ CSV.

הבדיקה אינה כוללת אימון. להמשך יש לשמור את checkpoint המקורי קבוע ולהשוות לאותה קבוצת תמונות לאחר fine-tuning. אין להשתמש ב-test לבחירת סף/משקולות. התמונות הסינתטיות של הים אינן בדיקת מצוקה אמיתית.

הורד את ZIP ואת `model_manifest.json`. בקאגל שמור גם Save Version כדי שהפלט יישאר זמין. אם בריכה לא נבדקה, הסיכום יאמר זאת במפורש.
''')
code('''domains=sorted({i['domain'] for i in items})
report=dict(model=model_record,domains=domains,images_by_domain={d:sum(i['domain']==d for i in items) for d in domains},
    labeled_by_domain={d:sum(i['domain']==d and i['labeled'] for i in items) for d in domains},
    pool_status=('labeled evaluation' if POOL_YAML else 'qualitative user images' if 'pool' in domains else
                 'unverified-source qualitative demo only' if 'pool_demo' in domains else 'NOT TESTED'),
    sampling_limit=MAX_IMAGES_PER_DOMAIN,sea_split=SEA_SPLIT,settings_signature=signature,
    metrics=json.loads(metrics.to_json(orient='records')),
    limitations=['No training performed','Creator pool-training provenance not independently audited',
      'Pool demos have no independent labels and possible training overlap',
      'Sea annotations are project-defined synthetic scenarios','AP is confidence-truncated, not COCO mAP'])
save_json(OUT/'summary.json',report)
zip_path=WORK/(RUN_TAG+'_results.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(OUT)
        if rel.parts[0] in ['input_extracted','pool_demo_inputs']:continue
        if not INCLUDE_WEIGHTS_IN_ZIP and rel.parts[0]=='weights':continue
        z.write(p,rel)
print('Pool status:',report['pool_status'])
print('Saved:',zip_path)
print('Weights:',weights,'| hash:',model_record['sha256'])
display(FileLink(str(zip_path)))
''')
n={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'},'kaggle':{'accelerator':'gpu','isInternetEnabled':True,'language':'python','sourceType':'notebook'}},'nbformat':4,'nbformat_minor':5}
for i,c in enumerate(cells):c['id']=f'pool-baseline-{i:02d}'
p=Path('notebooks/01_pool_model_baseline_kaggle.ipynb');p.write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf-8');print(p,len(cells),'cells')
