import json,ast,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
nb=json.loads(Path('notebooks/02_yolosr_sea_baseline_kaggle.ipynb').read_text(encoding='utf-8'))
g=dict(Path=Path,np=np,pd=pd,json=json)
import hashlib
g['hashlib']=hashlib;g['CANONICAL']={0:'swimmer',1:'distress',2:'out_of_water'}
functions=['choose_checkpoint','iou','nms_people','match_image','ratio','prf','detection_summary','ap_truncated','dataset_signature']
for c in nb['cells']:
 if c['cell_type']!='code':continue
 ast.parse(c['source'])
 for node in ast.parse(c['source']).body:
  if isinstance(node,ast.FunctionDef) and node.name in functions:exec(compile(ast.Module(body=[node],type_ignores=[]),'notebook','exec'),g)
gt=[dict(cls=0,box=[0,0,10,10]),dict(cls=1,box=[20,0,30,10])]
pred=[dict(cls=0,box=[0,0,10,10],conf=.9),dict(cls=0,box=[20,0,30,10],conf=.8)]
r=g['match_image'](gt,pred,.5);s=g['detection_summary'](r,1)
assert s['detection_recall']==1 and s['recall_of_distress_people']==1
assert 'distress_F1' not in s
miss=g['detection_summary'](g['match_image'](gt,[],.5),1);assert miss['detection_recall']==0
assert np.isnan(miss['detection_precision'])
rr=[dict(confidence=.9,raw_class=0,x1=0,y1=0,x2=10,y2=10),dict(confidence=.8,raw_class=1,x1=0,y1=0,x2=10,y2=10)]
assert len(g['nms_people'](rr,.6))==1
r=g['match_image'](gt,pred+[dict(cls=0,box=[0,0,10,10],conf=.7)],.5)
assert g['detection_summary'](r,1)['duplicate_FP']==1
old=[dict(id='a',sha256='hash',gt=gt)];new=[dict(id='b',sha256='hash',gt=list(reversed(gt)))]
assert g['dataset_signature'](old)==g['dataset_signature'](new)
new[0]['gt']=[dict(cls=1,box=[0,0,10,10])]
assert g['dataset_signature'](old)!=g['dataset_signature'](new)
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);(p/'a').mkdir();(p/'a/last.pt').write_bytes(b'test')
 assert g['choose_checkpoint'](p,'last.pt')==p/'a/last.pt'
 (p/'last.pt').write_bytes(b'test')
 try:g['choose_checkpoint'](p,'last.pt')
 except ValueError:pass
 else:raise AssertionError('Ambiguous checkpoint accepted')
fr=pd.DataFrame([dict(image_id='a',class_id=0,confidence=.9,x1=0,y1=0,x2=10,y2=10),dict(image_id='a',class_id=0,confidence=.8,x1=20,y1=0,x2=30,y2=10)])
assert g['ap_truncated'](old,fr,.5)==1
print('PASS: syntax, checkpoint ambiguity, human-class NMS, detection-only metrics, distress-person localization, duplicates, empty predictions, dataset identity, AP.')

