"""Render the internal manuscript and existing population formulas; no sampling."""
from __future__ import annotations
import hashlib
import html
import io
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'tmp' / 'pdf_dependencies'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, PageBreak, PageTemplate, Paragraph,
    Spacer, Table, TableStyle,
)
import pymupdf as fitz

FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
OUT = HERE / 'output' / 'pdf'
OUT.mkdir(parents=True, exist_ok=True)
QA = HERE / 'tmp' / 'pdfs'
QA.mkdir(parents=True, exist_ok=True)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def population_figures():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9,
                         'axes.spines.top':False, 'axes.spines.right':False})
    A, B = 7/(25*np.sqrt(2)), 44/(125*np.sqrt(2))
    t = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(figsize=(6.4, 2.05), layout='constrained')
    ax.plot(t, np.maximum(A*t, B*(1-t)), color='#244c78', lw=2,
            label='Full interval regret')
    ax.plot(t, A*t, '--', color='#aa6570', lw=1.1, label='Low-correlation gap')
    ax.plot(t, B*(1-t), ':', color='#888888', lw=1.3, label='High-correlation gap')
    opt = 44/79
    ax.scatter([0,opt], [B,A*opt], c=['#ba5b34','#244c78'], zorder=4)
    ax.annotate('Only exact-safe choice', (0,B), xytext=(.08,B+.007), fontsize=8)
    ax.annotate('Unconstrained optimum', (opt,A*opt), xytext=(.48,.04),
                arrowprops={'arrowstyle':'-', 'color':'#555555'}, fontsize=8)
    ax.set(xlabel='Policy parameter t', ylabel='Robust-value regret',
           xlim=(-.015,1.01), ylim=(0,.29))
    ax.legend(frameon=False, loc='upper right', fontsize=7.2)
    ax.grid(axis='y', alpha=.13)
    fig.savefig(FIG/'exact_price.png', dpi=260)
    plt.close(fig)

    p = np.linspace(.45,.55,1601)
    gamma=.8; ell=np.sqrt(3/8); h=.9
    length=np.sqrt(gamma*p)
    c=np.sqrt(p/(1-gamma*(1-p)**2))
    rc=np.sqrt(1-c*c)
    a=ell*c-np.sqrt(1-ell*ell)*rc
    b=h*c-np.sqrt(1-h*h)*rc
    fig, ax=plt.subplots(figsize=(6.4,1.85), layout='constrained')
    for eta,color,label in [(0.,'#aa4e47','Exact safety'),(.002,'#287e89','Tolerance 0.002'),(.01,'#244c78','Tolerance 0.01')]:
        # eta is in bounded-reward units; normalize before applying source formula.
        val=np.zeros_like(p)
        below=p<.5
        bigA=-a[below]; bigB=b[below]; ll=length[below]
        val[below]=.2*np.maximum(ll*bigA*bigB/(bigA+bigB),
                                ll*bigB-bigB*(eta/.2)/bigA)
        ax.plot(p[below],val[below],color=color,lw=1.8,label=label)
        ax.plot(p[~below],val[~below],color=color,lw=1.8)
    B0=(45-np.sqrt(285))/100*.2
    ax.scatter([.5],[B0],facecolors='white',edgecolors='#aa4e47',zorder=5,s=32)
    ax.scatter([.5],[0],c='#aa4e47',zorder=6,s=24)
    ax.axvline(.5,color='#888888',lw=.7,ls='--')
    ax.set(xlabel='Unknown root transition p',ylabel='Optimal safe regret',
           xlim=(.45,.55),ylim=(-.0015,.060))
    ax.legend(frameon=False,fontsize=7.5,loc='upper right')
    ax.grid(axis='y',alpha=.13)
    fig.savefig(FIG/'boundary_tolerance.png',dpi=260)
    plt.close(fig)


def inline(s):
    # Plain-text mathematical names in the editable draft receive conventional
    # Greek symbols and sub/superscripts in the typeset discussion PDF.
    s=s.replace('>=','≥').replace('<=','≤').replace('!=','≠').replace('||','‖')
    s=re.sub(r'\b(max|min|sup|inf|Pr)_\{([^}]+)\}',r'\1<SUB>\2</SUB>',s)
    s=re.sub(r'\b(F|V|M|t|r|q|p|L|c|a|B|b|H|sigma|R|s|d|m|u)_\{([^}]+)\}',r'\1<SUB>\2</SUB>',s)
    s=re.sub(r"\bF_(ell|r|j),p('?)",r'F<SUB>\1,p\2</SUB>',s)
    # A comma separates expressions unless the F correlation/model index above
    # explicitly consumes it. In particular t_0,V_h must stay two expressions.
    s=re.sub(r'\b(F|V|M|t|r|q|p|L|c|a|B|b|H|sigma|R|s|d|m|u)_([A-Za-z0-9]+)',r'\1<SUB>\2</SUB>',s)
    s=re.sub(r'\^\{([^}]+)\}',r'<SUPER>\1</SUPER>',s)
    s=re.sub(r'\^(-?[0-9]+|[A-Za-z])\b',r'<SUPER>\1</SUPER>',s)
    names={'mu':'μ','nu':'ν','ell':'ℓ','gamma':'γ','eta':'η','delta':'δ','epsilon':'ε',
           'sigma':'σ','kappa':'κ','tau':'τ','chi':'χ','sqrt':'√'}
    for word,symbol in names.items():s=re.sub(r'\b'+word+r'\b',symbol,s)
    s=html.escape(s)
    for tag in ['SUB','SUPER']:
        s=s.replace('&lt;'+tag+'&gt;','<'+tag.lower()+'>').replace('&lt;/'+tag+'&gt;','</'+tag.lower()+'>')
    s=re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)',r'<link href="\2" color="#244c78">\1</link>',s)
    s=re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',s)
    s=re.sub(r'`([^`]+)`',r'<font name="Courier" size="8.2">\1</font>',s)
    return s


def equation(src, idx):
    target=QA/f'eq_{idx:02d}.png'
    expr='$'+re.sub(r'\s+',' ',src.strip())+'$'
    expr=re.sub(r'\\mathcal\s+([A-Za-z])',r'\\mathcal{\1}',expr)
    expr=re.sub(r'\\sqrt([A-Za-z0-9])',r'\\sqrt{\1}',expr)
    math_to_image(expr, target, prop=FontProperties(family='DejaVu Serif',size=12),dpi=260,color='#111111')
    with PILImage.open(target) as im:
        w,h=im.size
    ww=w*72/260; hh=h*72/260
    scale=min(1,465/ww)
    img=Image(str(target),width=ww*scale,height=hh*scale)
    img.hAlign='CENTER'
    img.spaceBefore=4
    img.spaceAfter=7
    return img


def render():
    for name,filename in [('Paper','times.ttf'),('PaperBold','timesbd.ttf'),('PaperItalic','timesi.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/filename)))
    pdfmetrics.registerFontFamily('Paper',normal='Paper',bold='PaperBold',italic='PaperItalic',boldItalic='PaperBold')
    styles={
      'body':ParagraphStyle('body',fontName='Paper',fontSize=10.7,leading=13.6,
           alignment=TA_JUSTIFY,spaceAfter=7.2),
      'h1':ParagraphStyle('h1',fontName='PaperBold',fontSize=19.5,leading=22,
           alignment=TA_CENTER,spaceAfter=8.5),
      'h2':ParagraphStyle('h2',fontName='PaperBold',fontSize=12.4,leading=15,
           spaceBefore=3,spaceAfter=8,keepWithNext=True),
      'meta':ParagraphStyle('meta',fontName='Paper',fontSize=9,leading=11,
           alignment=TA_CENTER,textColor=colors.HexColor('#555555'),spaceAfter=11),
      'caption':ParagraphStyle('caption',fontName='PaperItalic',fontSize=8.5,leading=10.2,
           spaceAfter=8),
      'cell':ParagraphStyle('cell',fontName='Paper',fontSize=8.5,leading=10.5,spaceAfter=0),
      'ref':ParagraphStyle('ref',fontName='Paper',fontSize=9.2,leading=12,spaceAfter=9),
    }
    source=(HERE/'manuscript.md').read_text(encoding='utf-8')
    pages=source.split('<!-- pagebreak -->')
    source_word_counts=[len(re.findall(r'\b[\w-]+\b',s)) for s in pages]
    story=[]; eq_no=0
    for page_index,page in enumerate(pages):
        lines=page.strip().splitlines();i=0
        while i<len(lines):
            line=lines[i].strip()
            if not line:i+=1;continue
            if line=='$$':
                i+=1;parts=[]
                while i<len(lines) and lines[i].strip()!='$$':parts.append(lines[i]);i+=1
                eq_no+=1;story.append(equation('\n'.join(parts),eq_no));i+=1;continue
            if line.startswith('# '):
                story.append(Paragraph(inline(line[2:]),styles['h1']));i+=1;continue
            if line.startswith('## '):
                story.append(Paragraph(inline(line[3:]),styles['h2']));i+=1;continue
            if line.startswith('!['):
                match=re.match(r'!\[([^\]]+)\]\(([^)]+)\)',line)
                path=HERE/match.group(2)
                with PILImage.open(path) as im:w,h=im.size
                img=Image(str(path),width=465,height=465*h/w)
                img.hAlign='CENTER';img.spaceAfter=5
                story.append(img);i+=1;continue
            if line.startswith('|'):
                rows=[]
                while i<len(lines) and lines[i].strip().startswith('|'):
                    cols=[s.strip() for s in lines[i].strip().strip('|').split('|')]
                    if not all(re.fullmatch(r'[:\- ]+',c) for c in cols):
                        rows.append([Paragraph(inline(c),styles['cell']) for c in cols])
                    i+=1
                table=Table(rows,colWidths=[142,106,106,111],repeatRows=1,hAlign='CENTER')
                table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#edf1f5')),
                      ('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#8899aa')),
                      ('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#aab4bd')),
                      ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),
                      ('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),
                      ('BOTTOMPADDING',(0,0),(-1,-1),5)]))
                story.extend([table,Spacer(1,9)]);continue
            parts=[line];i+=1
            while i<len(lines) and lines[i].strip() and not lines[i].strip().startswith(('#','$$','![','|')):
                parts.append(lines[i].strip());i+=1
            para=' '.join(parts)
            style=styles['body']
            if para.startswith('Research draft'):style=styles['meta']
            elif para.startswith('Figure '):style=styles['caption']
            elif page_index>=8:style=styles['ref']
            # The theorem statements are body text, with a compact bold identifier.
            para=re.sub(r'^(Theorem \d+ \([^)]*\)\.|Lemma \d+ \([^)]*\)\.|Proposition \d+ \([^)]*\)\.)',r'<b>\1</b>',inline(para))
            story.append(Paragraph(para,style))
        if page_index<len(pages)-1:story.append(PageBreak())
    target=OUT/'safe_proxy_policy_improvement_draft.pdf'
    doc=BaseDocTemplate(str(target),pagesize=(612,792),leftMargin=70,rightMargin=70,
          topMargin=42,bottomMargin=43,title='When Is Safe Policy Improvement Possible with Correlated Proxy Rewards?',
          author='Research draft',pageCompression=1)
    frame=Frame(70,43,472,707,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
    def decoration(canvas,doc):
        canvas.saveState()
        canvas.setFont('Paper',7.6);canvas.setFillColor(colors.HexColor('#666666'))
        if doc.page>1:canvas.drawString(70,766,'Safe Policy Improvement with Correlated Proxies')
        canvas.drawRightString(542,766,'Research draft | 15 October 2026')
        canvas.drawCentredString(306,25,str(doc.page))
        canvas.restoreState()
    doc.addPageTemplates([PageTemplate(id='paper',frames=[frame],onPage=decoration)])
    doc.build(story)
    return target,source_word_counts,eq_no


def verify(target,word_counts,eq_no):
    doc=fitz.open(target)
    info=[]
    for i,page in enumerate(doc):
        pix=page.get_pixmap(matrix=fitz.Matrix(1.35,1.35),alpha=False)
        pix.save(QA/f'page_{i+1:02d}.png')
        text=page.get_text()
        bad=[]
        for block in page.get_text('dict')['blocks']:
            if block['type']!=0:continue
            x0,y0,x1,y1=block['bbox']
            if x0<25 or x1>587 or y0<12 or y1>780:bad.append([x0,y0,x1,y1])
        info.append({'page':i+1,'text_characters':len(text),'replacement_glyphs':text.count(chr(65533)),
                     'out_of_page_blocks':bad,'images':len(page.get_images())})
    main_count=len(doc)-2
    assert len(doc)==10, f'Expected 8 main pages plus references and comparison, got {len(doc)}'
    assert all(not p['out_of_page_blocks'] and not p['replacement_glyphs'] for p in info)
    # Contact sheet for visual QA; full page renders remain available.
    thumbs=[]
    for i in range(len(doc)):
        im=PILImage.open(QA/f'page_{i+1:02d}.png').convert('RGB')
        im.thumbnail((306,396));thumbs.append(im.copy())
    sheet=PILImage.new('RGB',(3*326,4*422),'#d0d0d0')
    for i,im in enumerate(thumbs):sheet.paste(im,((i%3)*326+10,(i//3)*422+10))
    sheet.save(QA/'contact_sheet.png')
    prior=HERE.parent/'research_reset_2026-10-13'
    sources=['theory_safe_regret.md','boundary_learnability_theory.md','eta_safe_learning_upper_bound.md','viability_probe_results.json']
    frozen=json.loads((prior/'artifact_manifest.json').read_text(encoding='utf-8-sig'))
    entries=frozen.get('sha256',frozen.get('files',{}))
    if not isinstance(entries,dict):entries={r['path']:r.get('sha256') for r in entries}
    source_checks={name:{'sha256':digest(prior/name),'manifest_sha256':entries.get(name)} for name in sources}
    for check in source_checks.values():
        if check['manifest_sha256'] is not None:assert check['sha256']==check['manifest_sha256']
    result={'status':'passed','main_text_pages':main_count,'reference_pages':1,'comparison_pages':1,
            'pdf_pages':len(doc),'equations_rendered':eq_no,'source_word_counts_including_equations':word_counts,
            'page_checks':info,'source_checks':source_checks,'new_environment_observations':0,
            'new_policy_training':False,'manuscript_sha256':digest(HERE/'manuscript.md'),
            'pdf_sha256':digest(target),'visual_review_status':'pending'}
    (HERE/'draft_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_checks','page_checks']},indent=2))


if __name__=='__main__':
    population_figures()
    verify(*render())
