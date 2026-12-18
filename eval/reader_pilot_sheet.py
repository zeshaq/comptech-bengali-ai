"""Build one four-line invented pilot fixture. Only the pinned artifact is accepted on replay.

Pass stdout directly to reader_pilot_replay.py or retain it in the private
lab. The black-on-white grayscale samples include no system or document data.
"""
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys


FONTS = {"Bengali":("NotoSansBengali-Regular.ttf","9bb35b3547829ecc42041b6017e87fd4c5f1da1edcd00f59171777050f346018"),
         "Latin":("NotoSans-Regular.ttf","89c3c497f618fdaa0b2d1e98fef93582f28c71debd2c4a8cdf41f190ced2909d")}
WORDS = (("বাংলা","বই"),("Code","০৭"),("মোট","৭৫.০০"),("Batch","12","৩৬"))
WIDTH, STEP = 336,64


def sheet():
    from PIL import Image,ImageDraw,ImageFont,features

    fonts = {}
    for script,(name,pin) in FONTS.items():
        path = Path("/usr/share/fonts/truetype/noto")/name
        if sha256(path.read_bytes()).hexdigest() != pin or not features.check("raqm"):
            raise ValueError("Requires the study fonts and text shaper")
        fonts[script] = ImageFont.truetype(str(path),32,layout_engine=ImageFont.Layout.RAQM)
    height = STEP*len(WORDS)
    page = Image.new("L",(WIDTH,height),255)
    lines = []
    for i,words in enumerate(WORDS):
        top = STEP*i
        items = []
        for j,text in enumerate(words):
            mask = Image.new("L",(WIDTH,STEP),0)
            script = "Bengali" if any("\u0980" <= c <= "\u09ff" for c in text) else "Latin"
            draw = ImageDraw.Draw(mask)
            draw.text((16+110*j,42),text,fill=255,font=fonts[script],anchor="ls")
            box = mask.getbbox()
            if not box or not (0 < box[0] < box[2] < WIDTH and 0 < box[1] < box[3] < STEP
                               and (not items or items[-1]["bounds"][2] < box[0])):
                raise ValueError("Overlapping or clipped label")
            page.paste(0,(0,top,WIDTH,top+STEP),mask)
            items.append(dict(text=text,bounds=list(box)))
        block = page.crop((0,top,WIDTH,top+STEP))
        box = block.point(lambda c:255-c).getbbox()
        lines.append(dict(top=top,bottom=top+STEP,text=" ".join(words),bounds=list(box),words=items))
    return dict(width=WIDTH,height=height,lines=lines,fields=[[1,1,2],[2,1,2],[3,1,2],[3,2,3]],
                pixels=base64.b64encode(page.tobytes()).decode("ascii"))


def encoded():
    return json.dumps(sheet(),sort_keys=True,separators=(",",":")).encode("ascii")+b"\n"


if __name__ == "__main__":
    sys.stdout.buffer.write(encoded())
