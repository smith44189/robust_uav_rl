"""Render the complete review draft with vector math, without touching old stages."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'tmp'/'pdf_dependencies'))
import json, re, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER,TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate,Frame,PageTemplate,PageBreak,Paragraph,Image,Table,TableStyle,Spacer
import pymupdf as fitz
from math_typesetting import MathTypesetter,VectorMathCanvas

QA=HERE/'tmp'/'pdfs'; QA.mkdir(parents=True,exist_ok=True)
OUT=HERE/'output'/'pdf'; OUT.mkdir(parents=True,exist_ok=True)
FIG=HERE/'figures'; FIG.mkdir(exist_ok=True)
MATH=MathTypesetter(QA)

def figures():
    a=.01; P=(24*np.sqrt(1-a*a)+7*a)/25
    kc=2*(P-a)/(P+a); g=np.sqrt(2)*P*a/(P+a)
    ks=np.linspace(1,2.05,800)
    G=np.where(ks<kc,P*(1-ks/2)/np.sqrt(2),g)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(6.4,1.7),layout='constrained')
    ax.plot(ks,G,color='#245980',lw=2.1)
    ax.axhline(g,color='#b05e3b',lw=1,ls='--')
    ax.scatter([1,1.5,kc],[P/(2*np.sqrt(2)),P/(4*np.sqrt(2)),g],s=19,c='#245980',zorder=4)
    ax.annotate('Exact R optimum: 24.32 x',xy=(1,P/(2*np.sqrt(2))),xytext=(1.06,.313),fontsize=7.5)
    ax.annotate('Best at factor 1.5: 12.16 x',xy=(1.5,P/(4*np.sqrt(2))),xytext=(1.23,.235),
                arrowprops={'arrowstyle':'-','color':'#777777'},fontsize=7.5)
    ax.annotate('G optimum admitted at 1.95888',xy=(kc,g),xytext=(1.45,.07),
                arrowprops={'arrowstyle':'-','color':'#777777'},fontsize=7.5)
    ax.set(xlim=(.99,2.07),ylim=(0,.365),xlabel='Allowed R / optimal R',ylabel='Smallest attainable G')
    ax.grid(axis='y',alpha=.17)
    fig.savefig(FIG/'criterion_frontier.png',dpi=260)
    fig.savefig(FIG/'criterion_frontier.svg')
    plt.close(fig)

def render():
    for name,file in [('Paper','times.ttf'),('PaperBold','timesbd.ttf'),('PaperItalic','timesi.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/file)))
    pdfmetrics.registerFontFamily('Paper',normal='Paper',bold='PaperBold',italic='PaperItalic',boldItalic='PaperBold')
    styles={
        'body':ParagraphStyle('body',fontName='Paper',fontSize=10.3,leading=12.5,
                             autoLeading='max',spaceAfter=6.1,alignment=TA_LEFT),
        'h1':ParagraphStyle('title',fontName='PaperBold',fontSize=20,leading=23,alignment=TA_CENTER,spaceAfter=9),
        'h2':ParagraphStyle('heading',fontName='PaperBold',fontSize=12.1,leading=15,spaceAfter=7,keepWithNext=True),
        'meta':ParagraphStyle('meta',fontName='Paper',fontSize=8.9,leading=11,alignment=TA_CENTER,spaceAfter=12,
                              textColor=colors.HexColor('#555555')),
        'caption':ParagraphStyle('caption',fontName='PaperItalic',fontSize=8.3,leading=10,spaceAfter=6,autoLeading='max'),
        'ref':ParagraphStyle('ref',fontName='Paper',fontSize=9.2,leading=11.2,spaceAfter=6,autoLeading='max'),
        'cell':ParagraphStyle('cell',fontName='Paper',fontSize=8.7,leading=10.8,spaceAfter=0,autoLeading='max')}
    source=(HERE/'manuscript.md').read_text(encoding='utf-8')
    pages=source.split('<!-- pagebreak -->'); story=[]; headers=[]
    for pi,page in enumerate(pages):
        lines=page.strip().splitlines();i=0
        while i<len(lines):
            line=lines[i].strip()
            if not line: i+=1;continue
            if line=='$$':
                i+=1; formula=[]
                while i<len(lines) and lines[i].strip()!='$$':formula.append(lines[i]);i+=1
                story.append(MATH.display(' '.join(formula),max_width=472,size=11.5));i+=1;continue
            if line.startswith('# '):
                story.append(Paragraph(MATH.markup(line[2:],20),styles['h1']));i+=1;continue
            if line.startswith('## '):
                headers.append(line[3:]);story.append(Paragraph(MATH.markup(line[3:],12.1),styles['h2']));i+=1;continue
            if line.startswith('!['):
                match=re.match(r'!\[[^\]]*\]\(([^)]+)\)',line)
                fp=HERE/match.group(1)
                with PILImage.open(fp) as im:w,h=im.size
                story.append(Image(str(fp),width=472,height=472*h/w));i+=1;continue
            if line.startswith('|'):
                rows=[]
                while i<len(lines) and lines[i].strip().startswith('|'):
                    cols=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                    if not all(re.fullmatch(r'[-: ]+',c) for c in cols):
                        rows.append([Paragraph(MATH.markup(c,8.7),styles['cell']) for c in cols])
                    i+=1
                table=Table(rows,colWidths=[153,143,176],repeatRows=1,hAlign='CENTER')
                table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eef3f7')),
                    ('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#8599ab')),
                    ('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#a9b7c3')),
                    ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),
                    ('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),
                    ('BOTTOMPADDING',(0,0),(-1,-1),4)]))
                story.extend([table,Spacer(1,8)]);continue
            para=[line];i+=1
            while i<len(lines) and lines[i].strip() and not lines[i].strip().startswith(('#','$$','![','|')):
                para.append(lines[i].strip());i+=1
            para=' '.join(para)
            sk='body'
            if para.startswith('Research draft'):sk='meta'
            elif para.startswith('Figure '):sk='caption'
            elif re.match(r'^\[\d+\]',para):sk='ref'
            story.append(Paragraph(MATH.markup(para,styles[sk].fontSize),styles[sk]))
        if pi<len(pages)-1:story.append(PageBreak())
    target=OUT/'common_reward_regret_draft.pdf'
    doc=BaseDocTemplate(str(target),pagesize=(612,792),leftMargin=70,rightMargin=70,topMargin=43,bottomMargin=43,
                        title='Robust Value Regret Does Not Control Common Reward Regret',author='Research draft')
    frame=Frame(70,43,472,707,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
    def decor(c,d):
        c.saveState();c.setFont('Paper',7.5);c.setFillColor(colors.HexColor('#666666'))
        if d.page>1:c.drawString(70,766,'Robust Value and Common Reward Regret')
        c.drawRightString(542,766,'Research draft | 19 October 2026');c.drawCentredString(306,25,str(d.page));c.restoreState()
    doc.addPageTemplates([PageTemplate(id='review',frames=[frame],onPage=decor)])
    doc.build(story,canvasmaker=lambda *a,**kw:VectorMathCanvas(MATH,*a,**kw))
    d=fitz.open(target); infos=[]; thumbs=[]
    for i,p in enumerate(d):
        p.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False).save(QA/f'page_{i+1:02d}.png')
        txt=p.get_text(); out=[]
        for b in p.get_text('dict')['blocks']:
            if b['type']==0:
                x0,y0,x1,y1=b['bbox']
                if x0<25 or x1>587 or y0<12 or y1>780:out.append(b['bbox'])
        infos.append({'page':i+1,'text_chars':len(txt),'out_of_page_blocks':out,'replacement_characters':txt.count('\ufffd')})
        im=PILImage.open(QA/f'page_{i+1:02d}.png').convert('RGB');im.thumbnail((306,396));thumbs.append(im.copy())
    sheet=PILImage.new('RGB',(4*326,2*422),'#d6d6d6')
    for i,im in enumerate(thumbs[:8]):sheet.paste(im,((i%4)*326+10,(i//4)*422+10))
    sheet.save(QA/'contact_sheet.png')
    badmath=[b for b in MATH.drawn_boxes if b['x']<69.4 or b['x']+b['width']>542.6 or b['y']<42.5 or b['y']+b['height']>750.5]
    result={'status':'passed' if len(d)==8 and not badmath and not any(x['out_of_page_blocks'] or x['replacement_characters'] for x in infos) else 'needs_review',
            'pdf_pages':len(d),'expected_pages':8,'source_sections':headers,'page_checks':infos,
            'math_boxes':len(MATH.drawn_boxes),'math_boxes_outside_frame':badmath,
            'inline_math_occurrences':MATH.inline_count,'display_equations':MATH.display_count,
            'math_rendering':'embedded vector STIX glyphs; local helper copied from prior draft',
            'visual_review_status':'pending','pdf_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
            'new_environment_observations':0}
    (HERE/'pdf_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['page_checks','source_sections']},indent=2))

if __name__=='__main__':
    figures();render()
