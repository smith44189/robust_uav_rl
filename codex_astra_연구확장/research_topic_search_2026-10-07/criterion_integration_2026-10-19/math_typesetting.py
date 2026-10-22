"""Explicit TeX math spans, rendered as embedded vector glyphs with one baseline."""
from __future__ import annotations
import hashlib
import html
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['mathtext.fontset'] = 'stix'
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from PIL import Image as PILImage
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Flowable


class MathTypesetter:
    def __init__(self, temp_dir: Path):
        self.parser = MathTextParser('path')
        self.expressions = {}
        self.fonts = {}
        self.inline_count = 0
        self.display_count = 0
        self.inline_metrics = []
        self.drawn_boxes = []
        self.temp_dir = temp_dir
        self.inline_keys = {}

    def parse(self, expression, size):
        expression = re.sub(r'\s+', ' ', expression.strip())
        expression = re.sub(r'\\mathcal\s+([A-Za-z])', r'\\mathcal{\1}', expression)
        expression = re.sub(r'\\sqrt\s*([A-Za-z0-9])', r'\\sqrt{\1}', expression)
        expression = re.sub(r'\\le(?![A-Za-z])', r'\\leq', expression)
        expression = re.sub(r'\\ge(?![A-Za-z])', r'\\geq', expression)
        expression = expression.replace(r'\lvert', '|').replace(r'\rvert', '|')
        key = hashlib.sha256(f'{size}:{expression}'.encode()).hexdigest()[:20]
        if key not in self.expressions:
            self.expressions[key] = self.parser.parse(
                '$'+expression+'$',dpi=72,prop=FontProperties(size=size))
        return key,self.expressions[key]

    def draw(self, canvas, parsed, x, baseline, scale=1):
        canvas.saveState()
        canvas.translate(x,baseline)
        canvas.scale(scale,scale)
        canvas.setFillColorRGB(0,0,0)
        for font,size,num,gx,gy in parsed.glyphs:
            path=str(font.fname)
            if path not in self.fonts:
                name='MathFont_'+str(len(self.fonts))
                pdfmetrics.registerFont(TTFont(name,path))
                self.fonts[path]=name
            canvas.setFont(self.fonts[path],size)
            canvas.drawString(float(gx),float(gy),chr(num))
        for x0,y0,w,h in parsed.rects:
            canvas.rect(float(x0),float(y0),float(w),float(h),stroke=0,fill=1)
        canvas.restoreState()

    def inline_math(self, expression, size):
        key,p=self.parse(expression,size)
        self.inline_count += 1
        self.inline_metrics.append({'expression':expression,'width':float(p.width),'height':float(p.height),'depth':float(p.depth)})
        # One atomic image fragment reserves the math box. The custom Canvas
        # draws vector glyphs in that fragment's final wrapped position instead
        # of displaying the placeholder. A separate zero-width callback can
        # migrate to the previous line and must not be used here.
        spacer=self.temp_dir/f'math_{key}.png'
        if not spacer.exists():PILImage.new('RGBA',(1,1),(255,255,255,0)).save(spacer)
        self.inline_keys[spacer.name]=key
        return (f'<img src="{spacer.as_posix()}" width="{float(p.width)+2:.3f}" '
                f'height="{float(p.height):.3f}" valign="{-float(p.depth):.3f}"/>')

    def markup(self, text, size):
        parts=re.split(r'(\$[^$\n]+\$)',text)
        result=[]
        for part in parts:
            if part.startswith('$') and part.endswith('$'):
                result.append(self.inline_math(part[1:-1],size))
            else:
                part=html.escape(part)
                part=re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)',r'<link href="\2" color="#244c78">\1</link>',part)
                part=re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',part)
                part=re.sub(r'`([^`]+)`',r'<font name="Courier" size="8.2">\1</font>',part)
                result.append(part)
        return ''.join(result)

    def display(self, expression, max_width=465, size=12):
        self.display_count += 1
        expression=expression.replace(r'\frac',r'\dfrac')
        _,p=self.parse(expression,size)
        return MathFlowable(self,p,max_width)


class MathFlowable(Flowable):
    def __init__(self,owner,parsed,max_width):
        super().__init__()
        self.owner=owner;self.parsed=parsed
        self.scale=min(1,max_width/parsed.width)
        self.width=float(parsed.width*self.scale)
        self.height=float(parsed.height*self.scale)+3
        self.hAlign='CENTER';self.spaceBefore=4;self.spaceAfter=7

    def draw(self):
        gx,gy=self.canv.absolutePosition(0,0)
        self.owner.drawn_boxes.append({'kind':'display','page':self.canv.getPageNumber(),
            'x':gx,'y':gy,'width':self.width,'height':self.height})
        self.owner.draw(self.canv,self.parsed,0,float(self.parsed.depth)*self.scale+1,self.scale)


class VectorMathCanvas(Canvas):
    def __init__(self,owner,*args,**kwargs):
        self.math_owner=owner
        super().__init__(*args,**kwargs)

    def drawImage(self,image,x,y,width=None,height=None,**kwargs):
        filename=getattr(image,'fileName',image)
        key=self.math_owner.inline_keys.get(Path(str(filename)).name)
        if key is not None:
            parsed=self.math_owner.expressions[key]
            gx,gy=self.absolutePosition(x,y)
            self.math_owner.drawn_boxes.append({'kind':'inline','page':self.getPageNumber(),
                'x':gx,'y':gy,'width':float(parsed.width)+2,'height':float(parsed.height)})
            self.math_owner.draw(self,parsed,x+1,y+float(parsed.depth))
            return (float(parsed.width)+2,float(parsed.height))
        return super().drawImage(image,x,y,width=width,height=height,**kwargs)
