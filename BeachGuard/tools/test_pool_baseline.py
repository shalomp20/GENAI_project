import json,ast,tempfile,zipfile,re
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from PIL import Image
nb=json.loads(Path('notebooks/01_pool_model_baseline_kaggle.ipynb').read_text(encoding='utf-8'))
for c in nb['cells']:
 if c['cell_type']=='code':ast.parse(c['source'])
# Execute actual notebook helper definitions without package installation/network/model loading.
g=dict(Path=Path,np=np,pd=pd,yaml=yaml,Image=Image,zipfile=zipfile)
g['re']=re
import hashlib
g['hashlib']=hashlib
names=['sha256','normalized','class_map','images_in','safe_extract','resolve_split','label_path','read_gt',
       'iou','prediction_list','match_image','ratio','prf','summarize','ap_truncated']
for cell in nb['cells']:
 if cell['cell_type']!='code':continue
 tree=ast.parse(cell['source'])
 for node in tree.body:
  if isinstance(node,ast.FunctionDef) and node.name in names:
   exec(compile(ast.Module(body=[node],type_ignores=[]),'notebook','exec'),g)
  elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['ALIASES','IMAGE_EXT'] for t in node.targets):
   exec(compile(ast.Module(body=[node],type_ignores=[]),'notebook','exec'),g)
g['CANONICAL']={0:'swimmer',1:'distress',2:'out_of_water'}
assert g['class_map']({0:'drowning',1:'swimming'})=={0:1,1:0}
try:g['class_map']({0:'person'})
except ValueError:pass
else:raise AssertionError('Unknown class silently mapped')
gt=[dict(cls=1,box=[0,0,10,10])]
rr=g['match_image'](gt,[dict(cls=1,box=[0,0,10,10],conf=.9),dict(cls=1,box=[0,0,10,10],conf=.8)],.5)
s=g['summarize'](rr,1)
assert (s['TP_detection'],s['duplicate_FP'],s['distress_precision'],s['distress_recall'])==(1,1,.5,1)
wrong=g['summarize'](g['match_image'](gt,[dict(cls=0,box=[0,0,10,10],conf=.9)],.5),1)
assert wrong['TP_detection']==1 and wrong['distress_FN']==1 and wrong['swimmer_FP']==1 and wrong['distress_F1']==0
miss=g['summarize'](g['match_image'](gt,[],.5),1)
assert miss['detection_recall']==0 and miss['distress_F1']==0 and np.isnan(miss['detection_precision'])
empty=g['summarize']([],1);assert np.isnan(empty['detection_recall'])
fr=pd.DataFrame([dict(image_id='a',class_id=1,confidence=.8,x1=0,y1=0,x2=10,y2=10)])
items=[dict(id='a',gt=gt)]
assert g['ap_truncated'](items,fr,.5,1)==1
assert g['ap_truncated'](items,fr.iloc[:0],.5,1)==0
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);(root/'images/val').mkdir(parents=True);(root/'labels/val').mkdir(parents=True)
 ip=root/'images/val/sample.png';Image.new('RGB',(100,100)).save(ip)
 lp=root/'labels/val/sample.txt';lp.write_text('1 0.5 0.5 0.2 0.4\n')
 yp=root/'data.yaml';yp.write_text('names: [swimmer, distress]\nval: /old/kaggle/images/val\n')
 cfg=yaml.safe_load(yp.read_text());assert g['resolve_split'](yp,cfg,'val')==[ip]
 actual=g['read_gt'](ip,{0:0,1:1});assert actual==[dict(cls=1,box=[40.,30.,60.,70.])]
 lp.write_text('');assert g['read_gt'](ip,{0:0,1:1})==[]
 lp.unlink()
 try:g['read_gt'](ip,{0:0,1:1})
 except FileNotFoundError:pass
 else:raise AssertionError('Missing annotation treated as empty')
 zp=root/'bad.zip'
 with zipfile.ZipFile(zp,'w') as z:z.writestr('../escape.txt','bad')
 try:g['safe_extract'](zp,root/'extract')
 except ValueError:pass
 else:raise AssertionError('Unsafe zip accepted')
print('PASS: all code cells compile; class mapping, duplicate detection, class errors, missed/empty cases, AP, relocated YOLO paths, missing labels, ZIP traversal.')

