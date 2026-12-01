import argparse
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
items=[]
for folder in sorted(a.root.iterdir()):
 f=folder/'comparison.png'
 if not f.is_file():continue
 im=Image.open(f).convert('RGB')
 im.thumbnail((1800,650))
 canvas=Image.new('RGB',(1800,700),'white');canvas.paste(im,((1800-im.width)//2,40))
 ImageDraw.Draw(canvas).text((20,12),folder.name,fill='black')
 items.append(canvas)
if not items:raise SystemExit('No comparison images found')
out=Image.new('RGB',(1800,700*len(items)),'white')
for i,im in enumerate(items):out.paste(im,(0,700*i))
out.save(a.root/'five_scenes_montage.jpg',quality=90)
print(a.root/'five_scenes_montage.jpg')
