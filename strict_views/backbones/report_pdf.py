"""Render the English Markdown report as a paginated, linked PDF. Requires ReportLab."""
import argparse
import os
import re
import shutil
from html import escape
from pathlib import Path
from urllib.parse import urljoin

import reportlab
from reportlab.lib.colors import HexColor as color
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

BASE = Path(__file__).resolve().parents[2]
DOC = BASE / 'docs/backbone_study'
REPO = 'https://github.com/DeepBluesL/UAV-Active-Visual-Recognition-with-Scene-Decomposition-and-Memory/'
WEB = REPO + 'blob/main/docs/backbone_study/'
NAVY, INK, GREEN, MUTED = '#123448', '#213947', '#006a60', '#4a6575'
PALE, RULE, TEAL = '#e8f5f1', '#c8d8df', '#72ded1'
W, H = A4
X = 46
MAX = W - 2*X
SECTIONS = [(1, 'Research question and reconstruction'), (6, 'Data audit and evidence selection'),
            (11, 'Four backbone families'), (17, 'Candidate coverage and multi-view decisions'),
            (20, 'Image quality and robustness'), (22, 'Conclusions, reproducibility and sources')]


def fonts():
    root = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    bundled = Path(reportlab.__file__).resolve().parent / 'fonts'
    for short, win, fallback in [('Body','arial','Vera'), ('Bold','arialbd','VeraBd'),
                                 ('Italic','ariali','VeraIt'), ('BI','arialbi','VeraBI'),
                                 ('Title','georgia','Vera'), ('Heavy','georgiab','VeraBd')]:
        font = root / f'{win}.ttf'
        if not font.exists():
            font = bundled / f'{fallback}.ttf'
        pdfmetrics.registerFont(TTFont(short, str(font)))
    pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold',italic='Italic',boldItalic='BI')


def rich(text):
    s = escape(text, quote=False).replace('ᵢ', '<sub>i</sub>').replace('⁻¹²', '<super>−12</super>')
    s = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', s)
    return re.sub(r'\[([^]]+)\]\(([^)]+)\)',
                  lambda m: f'<link href="{urljoin(WEB,m[2])}" color="{GREEN}"><u>{m[1]}</u></link>', s)


def paragraph(text, font, pt, ink, leading=1.34, align=TA_LEFT):
    return Paragraph(rich(text), style=ParagraphStyle('Block', fontName=font, fontSize=pt,
                     leading=pt*leading, textColor=color(ink), alignment=align, splitLongWords=0,
                     allowWidows=False, allowOrphans=False))


def label(c,x,y,txt,font='Body',pt=10,ink=INK,align='left'):
    c.setFillColor(color(ink))
    c.setFont(font,pt)
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,y,txt)


def box(c,x,y,w,h,fill):
    c.setFillColor(color(fill))
    c.rect(x,y,w,h,stroke=0,fill=1)


def table(c,y,src,scale):
    rows = [[v.strip() for v in r.strip('|').split('|')] for r in src.splitlines()]
    align = [TA_RIGHT if s.endswith(':') else TA_LEFT for s in rows.pop(1)]
    ncol = len(align)
    assert all(len(r) == ncol for r in rows)
    pt = (9.1 if ncol <= 4 else 8.65) * scale
    pad = 5.2 * scale
    def width(r,j,i):
        return pdfmetrics.stringWidth(r[j], 'Bold' if i == 0 else 'Body', pt) + 2*pad + 1
    cols = [max(width(r,j,i) for i,r in enumerate(rows)) for j in range(ncol)]
    if sum(cols) <= MAX:
        gap = MAX - sum(cols)
        cols = [w + gap * (.40 if not j else .60/(ncol-1)) for j,w in enumerate(cols)]
    else:
        # Preserve space for numbers and let the longest text and column headings wrap.
        data = [max(width(r,j,i) for i,r in enumerate(rows) if i) for j in range(ncol)]
        mins = [min(w, MAX*.32 if not j else MAX*.21) for j,w in enumerate(data)]
        if sum(mins) > MAX:
            mins = [w*MAX/sum(mins) for w in mins]
        use = (MAX-sum(mins))/(sum(cols)-sum(mins))
        cols = [m+use*(w-m) for w,m in zip(cols,mins)]
    for i,r in enumerate(rows):
        cells = [paragraph(v,'Bold' if not i else 'Body',pt,'#ffffff' if not i else INK,
                           1.16,align[j]) for j,v in enumerate(r)]
        heights = [cell.wrap(w-2*pad, H)[1] for cell,w in zip(cells,cols)]
        h = max(heights)+8.4*scale
        y -= h
        if c:
            box(c,X,y,MAX,h,NAVY if not i else ('#eef4f6' if i%2 else '#f8fafb'))
            x = X
            for cell,w,ch in zip(cells,cols,heights):
                cell.drawOn(c,x+pad,y+(h-ch)/2+.65)
                x += w
    if c:
        box(c,X,y,MAX,.45,RULE)
    return y


def layout(c,body,top,scale):
    y = top
    for src in body.strip().split('\n\n'):
        gap = 9.5 * scale
        if src.startswith('|'):
            y = table(c,y,src,scale)
            gap = 6*scale
        elif src.startswith('!['):
            name = re.search(r'\(([^)]+)\)',src)[1]
            path = DOC / name
            w,h = ImageReader(str(path)).getSize()
            width = MAX * min(1,scale*1.025)
            height = width*h/w
            y -= height
            if c:
                c.drawImage(str(path), X+(MAX-width)/2, y, width=width, height=height)
            gap = 5*scale
        else:
            margin = 0.
            if src.startswith('### '):
                y -= 4*scale
                p = paragraph(src[4:], 'Bold', 12*scale, GREEN, 1.2)
                gap = 4.6*scale
            elif src.startswith('> '):
                margin = 11*scale
                p = paragraph(src[2:], 'Body', 10.55*scale, NAVY)
            elif src.startswith('*') and not src.startswith('**'):
                p = paragraph(src.strip('*'), 'Italic', 9.0*scale, MUTED, 1.24)
            else:
                p = paragraph(src, 'Body', 10.75*scale, INK, 1.42)
            h = p.wrap(MAX-2*margin,H)[1]
            y -= h+margin*1.65
            if c:
                if margin:
                    box(c,X,y,MAX,h+margin*1.65,PALE)
                    box(c,X,y,2.6,h+margin*1.65,GREEN)
                p.drawOn(c,X+margin,y+margin*.825)
        y -= gap
    return y+gap


def page(c,number,title,body):
    c.bookmarkPage(f's{number}')
    c.addOutlineEntry(f'{number:02}   {title}', f's{number}', level=0)
    chapter = max((x for x in SECTIONS if x[0] <= number), key=lambda x:x[0])[1]
    label(c,X,H-36,'UEVAVD    /    ACTIVE VISION', 'Bold',8.4,GREEN)
    label(c,W-X,H-36,chapter,'Body',8.6,MUTED,'right')
    box(c,X,H-46,MAX,.65,RULE)
    title_size = min(21.5, (MAX-44)*100/pdfmetrics.stringWidth(title,'Heavy',100))
    label(c,X,H-85,f'{number:02}','Bold',17,GREEN)
    label(c,X+37,H-85,title,'Heavy',title_size,NAVY)
    top = H-107
    # Keep tables intact and allow modest type changes between dense and text-only sections.
    scale = 1.125
    while scale > .785 and layout(None,body,top,scale) < 65:
        scale -= .005
    end = layout(c,body,top,scale)
    if end < 57:
        raise ValueError(f'Page {number} overflows by {57-end:.2f} pt')
    print(f'{number:02}  type {10.75*scale:.2f}  title {title_size:.1f}  lower margin {end:.1f}')
    box(c,X,47,MAX,.6,RULE)
    label(c,X,30,'When the Conflicts Change', 'Italic',8.4,MUTED)
    label(c,W/2,30,'14 December 2026', 'Body',8.2,MUTED,'center')
    label(c,W-X,30,f'{number:02}   /   24','Bold',8.5,NAVY,'right')
    c.linkRect('Contents','front',(X,24,X+140,44),relative=0,thickness=0)
    c.showPage()


def cover(c):
    c.bookmarkPage('front')
    c.addOutlineEntry('Contents','front',level=0)
    box(c,0,H-302,W,302,NAVY)
    box(c,X,H-58,39,3,TEAL)
    label(c,X,H-84,'UEVAVD     /     COMPUTER VISION RESEARCH REPORT','Bold',9.5,TEAL)
    label(c,X,H-150,'When the Conflicts','Heavy',36,'#ffffff')
    label(c,X,H-194,'Change','Heavy',36,'#ffffff')
    label(c,X,H-237,'Paired Evaluation of Evidence Selection in Active Vision','Body',15,'#f1f8fa')
    label(c,X,H-272,'14 December 2026     /     Independent reconstruction and controlled comparisons',
          'Body',10.1,'#c1dbe1')
    for i,(number,desc) in enumerate([('+0.17 pp','Verifier replacement'),('+8.17 pp','Candidate expansion'),
                                      ('+27.94 pp','Detail augmentation')]):
        x = X + i*(MAX+8)/3
        box(c,x,H-401,(MAX-16)/3,72,PALE)
        label(c,x+11,H-361,number,'Bold',19,GREEN)
        label(c,x+11,H-382,desc,'Body',9.25,NAVY)
    p = paragraph('The first estimate has a 95% interval spanning zero. The second changes the '
                  'permitted answers on identical scores. The third is an exploratory repair under '
                  'shared 16-pixel degradation. Each contrast uses a different control.',
                  'Body',10.55,INK)
    h = p.wrap(MAX,H)[1]
    p.drawOn(c,X,H-418-h)
    label(c,X,336,'Guide to the report','Heavy',17,NAVY)
    for i,(idx, name) in enumerate(SECTIONS):
        last = SECTIONS[i+1][0]-1 if i<5 else 24
        y = 303-i*36
        label(c,X,y,f'{idx:02} – {last:02}','Bold',10,GREEN)
        label(c,X+74,y,name,'Body',11,NAVY)
        box(c,X,y-10,MAX,.4,RULE)
        c.linkRect(name,'s'+str(idx),(X,y-9,W-X,y+17),relative=0,thickness=0)
    label(c,X,66,'Open the code, data records and reproduction instructions on GitHub','Bold',9,GREEN)
    c.linkURL(WEB+'README.md',(X,60,W-X,82),relative=0,thickness=0)
    label(c,X,42,'The page numbers above are clickable. The footer returns to this guide.','Body',8.7,MUTED)
    c.showPage()


def build(publish=False):
    fonts()
    src = (DOC / 'REPORT.md').read_text(encoding='utf8')
    pages = re.split(r'^## (\d\d)\. (.*)\n',src,flags=re.M)
    assert len(pages) == 1+24*3
    dest = BASE / 'output/pdf/UEVAVD_Report.pdf'
    dest.parent.mkdir(parents=True,exist_ok=True)
    c = canvas.Canvas(str(dest), pagesize=A4, pageCompression=1, invariant=1)
    c.setAuthor('UEVAVD research project')
    c.setTitle('When the Conflicts Change | Paired Evaluation of Evidence Selection in Active Vision')
    c.setSubject('Reconstruction, split audit and backbone comparisons on UEVAVD')
    cover(c)
    for n in range(24):
        number,title,body = pages[n*3+1:n*3+4]
        assert int(number) == n+1
        page(c,int(number),title,body)
    c.save()
    if publish:
        shutil.copyfile(dest, DOC / dest.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish', action='store_true')
    build(parser.parse_args().publish)
