"""English companion to the Korean three-page project poster."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader

ROOT=Path(__file__).parent; RES=ROOT/'results/review_v1'; DEST=ROOT/'output/pdf'
pdfmetrics.registerFont(TTFont('KR',r'C:\Windows\Fonts\malgun.ttf'))
pdfmetrics.registerFont(TTFont('KRB',r'C:\Windows\Fonts\malgunbd.ttf'))
W,H=841.89,1190.55
INK,TEAL,MUTED,BG,LINE='#143047','#087f86','#526a7c','#f1f6fa','#d9e5ed'
c=canvas.Canvas(str(DEST/'wafer_final_project_poster_3pages_en.pdf'),pagesize=(W,H))
c.setTitle('Wafer Classification and Review Allocation - InFact Final Project')
c.setAuthor('Shin Do-yun | InFact team project')

def text(s,x,y,w,size=12,bold=False,color=INK):
    st=ParagraphStyle('p',fontName='KRB' if bold else 'KR',fontSize=size,leading=size*1.5,textColor=HexColor(color))
    p=Paragraph(s,st);_,h=p.wrap(w,1000);p.drawOn(c,x,H-y-h);return h
def box(x,y,w,h,fill=BG):
    c.setFillColor(HexColor(fill));c.roundRect(x,H-y-h,w,h,10,fill=1,stroke=0)
def image(path,x,y,w,h):
    c.drawImage(ImageReader(str(path)),x,H-y-h,width=w,height=h,preserveAspectRatio=True,anchor='c',mask='auto')
def header(n,kicker,title,subtitle):
    c.setFillColor(HexColor(TEAL));c.rect(0,H-12,W,12,fill=1,stroke=0)
    text('INFACT · GACHON UNIVERSITY · FOUR MEMBERS · ONE SEMESTER',42,34,720,9,True,TEAL)
    text(f'{n} / 3',W-90,34,50,10,True,TEAL)
    text(kicker,42,64,755,13,True,MUTED)
    text(title,42,94,755,27,True)
    text(subtitle,42,141,755,11,color=MUTED)
def footer():
    c.setStrokeColor(HexColor(LINE));c.line(42,58,W-42,58)
    text('Source: MixedWM38 · seed-42 internal holdout · not measured factory impact',42,H-47,755,9,color=MUTED)
    c.linkURL('https://github.com/Junliangwangdhu/WaferMap',(42,12,650,42),relative=0)
def section(s,y):text(s,42,y,758,17,True)
def table(rows,x,y,widths,size=11):
    st=ParagraphStyle('cell',fontName='KR',fontSize=size,leading=size*1.4,textColor=HexColor(INK))
    t=Table([[Paragraph(str(v),st) for v in row] for row in rows],colWidths=widths)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),HexColor('#def0f1')),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[white,HexColor('#f3f7fa')]),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),10),
        ('LEFTPADDING',(0,0),(-1,-1),10),('LINEBELOW',(0,1),(-1,-1),.3,HexColor(LINE))]))
    _,h=t.wrap(sum(widths),1000);t.drawOn(c,x,H-y-h);return h

meta=json.loads((RES/'evaluation.json').read_text(encoding='utf-8'))
prov=json.loads((DEST/'pattern_example_provenance.json').read_text())['samples']
names=['Normal','Center','Donut','Edge-Loc','Edge-Ring','Loc','Near-Full','Scratch','Random']
plt.rcParams.update({'font.family':'DejaVu Sans','figure.dpi':150})
fig,ax=plt.subplots(figsize=(9,8))
ConfusionMatrixDisplay(np.array(meta['cnn_raw']['confusion_matrix']),display_labels=names).plot(ax=ax,cmap='Blues',xticks_rotation=45,colorbar=False)
ax.set_title('CNN held-out confusion matrix (1,184 maps)');fig.tight_layout()
fig.savefig(RES/'confusion_matrix_en.png');plt.close(fig)
pol=pd.read_csv(RES/'review_policy_results.csv')
base=pol[(pol['mode']=='equal_count')&(pol.missed_pattern_cost==5)&(pol.human_error_recovery==1)]
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
labels={'random':'Random (mean of 30 seeds)','uncertainty':'Uncertainty first','expected_loss':'Expected loss first'}
for name,g in base.groupby('policy'):
    a=g.groupby('fraction')[['residual_error_rate','residual_cost']].mean()
    style='x--' if name=='expected_loss' else 'o-'
    axes[0].plot(a.index*100,a.residual_error_rate*100,style,label=labels[name])
    axes[1].plot(a.index*100,a.residual_cost,style,label=labels[name])
axes[0].set_ylabel('Residual errors / all test maps (%)');axes[1].set_ylabel('Residual assumed loss')
for ax in axes:ax.set_xlabel('Human review fraction (%)');ax.grid(alpha=.25);ax.legend(fontsize=8)
fig.suptitle('Review workload vs residual errors · perfect human recovery · missed-pattern cost 5')
fig.tight_layout();fig.savefig(RES/'review_tradeoff_en.png');plt.close(fig)

header(1,'01  THE QUESTION AND THE WORKFLOW','Read defect patterns. Choose what to review.',
       'A semiconductor quality-analysis and review-allocation project.<br/>Shin Do-yun: topic selection, data analysis, CNN modeling, industrial-engineering decision evaluation.')
box(42,186,758,85,'#e7f4f3')
text('THE OPERATING QUESTION',58,199,720,12,True,TEAL)
text('When a person cannot inspect every classified wafer map,<br/>which predictions should be reviewed first to reduce remaining errors?',58,224,720,14,True)
steps=[('1. Public data','52×52 die states and pattern labels'),('2. Validate and split','Quarantine, deduplicate, four sets'),
       ('3. Train models','CNN versus random-forest baseline'),('4. Calibrate confidence','Use a separate calibration set'),
       ('5. Recommend review','Select within count / time budgets'),('6. Evaluate decisions','Residual errors, loss, workload')]
for k,(a,b) in enumerate(steps):
    x=42+(k%3)*258;y=285+(k//3)*74;box(x,y,242,61)
    text(a,x+12,y+8,218,12,True,TEAL);text(b,x+12,y+30,218,10)
section('Nine pattern classes: location and shape both matter',450)
text('Gray = outside wafer · teal = passing die · orange = failing die. These are electrical-test maps, not photographs.',42,482,758,10,color=MUTED)
descriptions=[('No dominant pattern','Normal does not require zero failing dies.'),('Central concentration','Compare central and outer fail density.'),
 ('Mid-radius ring','A band surrounds the central region.'),('Localized edge cluster','One part of the edge is affected.'),
 ('Peripheral ring','Failures extend along the outer rim.'),('Localized cluster','Failures form a concentrated patch.'),
 ('Widespread failures','Most active dies are marked failing.'),('Line-like pattern','Directional structure can coexist with noise.'),
 ('Irregular distribution','No single dominant geometric structure.')]
for cl,(meaning,note) in enumerate(descriptions):
    x=42+(cl%3)*258;y=513+(cl//3)*184;box(x,y,242,173)
    image(DEST/f'pattern_{cl:02d}.png',x+10,y+11,105,105)
    text(names[cl],x+126,y+12,107,12,True,TEAL);text(meaning,x+126,y+39,104,10,True)
    text(f"Source #{prov[cl]['source_index']}",x+126,y+86,104,9,color=MUTED)
    text(note,x+11,y+125,220,10)
text('Illustrative labeled examples are selected from the training split for visual contrast; they are not model predictions. Source IDs are recorded. The source dataset includes some GAN-generated maps.',42,1081,755,10,color=MUTED)
footer();c.showPage()

header(2,'02  DATA AND MODEL VERIFICATION','How well does the model work, and where does it fail?',
       'A traceable experiment from input validation to a frozen held-out evaluation.')
section('Data screening and four separate evaluation roles',185)
table([['Screening step','Maps'],['Raw public archive','38,015'],['Normal + single-pattern candidates','8,015'],
       ['Excluded: undocumented die code 3','105'],['Removed: exact / D4 duplicates','20'],['Final unique maps','7,890']],42,219,[385,115])
box(561,219,239,264)
text('FOUR SEPARATE SETS',576,234,208,13,True,TEAL)
text('Training: 4,733<br/>Model selection: 1,184<br/>Calibration: 789<br/>Final test: 1,184',576,272,208,12)
text('Seed 42. Exact rotations and reflections do not cross splits. Similar generated siblings may still remain.',576,383,208,10,color=MUTED)
section('Model comparison on exactly the same test cases',511)
rows=[['Model','Accuracy','Macro-F1','Log loss','ECE']]
for key,name in [('random_forest','Random forest'),('cnn_raw','CNN'),('cnn_calibrated','CNN + temperature scaling')]:
    m=meta[key];rows.append([name,f"{m['accuracy']:.2%}",f"{m['macro_f1']:.4f}",f"{m['log_loss']:.4f}",f"{m['ece_10_bins']:.4f}"])
table(rows,42,546,[270,120,120,125,123])
text('Accuracy: overall correctness. Macro-F1: equal-weight class F1 mean. Log loss and ECE assess different aspects of probability quality.',42,707,758,10,color=MUTED)
image(RES/'confusion_matrix_en.png',42,747,455,354)
text('HOW TO READ THE MATRIX',521,751,265,14,True,TEAL)
text('Rows are true labels; columns are predictions. Off-diagonal entries are mistakes.',521,790,265,12)
text('Weakest class: Edge-Loc',521,857,265,13,True)
text('117 / 150 correct: recall 78%.<br/>18 cases became Edge-Ring and 15 became Scratch.',521,891,265,12)
text('Zero defect-to-Normal errors here',521,975,265,12,True)
text('This is not a zero-miss guarantee in a factory. Near-Full has only 20 test examples.',521,1012,265,11,color=MUTED)
text('The existing CNN architecture was trained for up to 30 epochs. Temperature scaling uses a separate set and preserves argmax labels. This is a single-seed internal holdout, not external validation.',42,1100,758,10,color=MUTED)
footer();c.showPage()

header(3,'03  INDUSTRIAL-ENGINEERING DECISIONS','Connect predictions to limited human review capacity.',
       'Evaluate the classifier and the operating policy separately, including unfavorable outcomes.')
box(42,186,758,80,'#e7f4f3')
text('SELECT USING PREDICTIONS. EVALUATE USING TRUTH AFTER SELECTION.',57,199,725,13,True,TEAL)
text('Default action = CNN pattern assignment. Expected loss = sum of class probability × assignment-error cost.<br/>Defect-to-Normal costs 1 / 5 / 10; other errors cost 1. These are scenario scores, not measured money.',57,232,725,10)
table([['Review policy','Selection rule','Errors after 20% review'],['Random','Equal count, random selection; 30-seed mean','40.3'],
       ['Uncertainty first','Largest 1 - maximum calibrated probability','9'],['Expected loss first','Largest probability-weighted assignment loss','9']],42,288,[158,395,205])
text('236 of 1,184 maps selected. A reviewer perfectly corrects selected errors in this idealized scenario; no human trial was conducted.',42,463,758,10,color=MUTED)
image(RES/'review_tradeoff_en.png',42,492,758,305)
section('Unequal assumed durations: choose within a time budget',810)
text('Maximize selected expected loss, subject to total assumed review time ≤ budget; selection variables are binary.',42,846,758,11)
table([['Fraction of total assumed time','Uncertainty: errors left','MILP: errors left'],['10%','16','17 (worse)'],['20%','9','5'],['30%','1','1']],42,876,[280,239,239])
text('Duration is an assumed 1 / 2 / 3 units based on training fail-count tertiles, not measured minutes. Missed-pattern cost 5; perfect recovery. All nine MILP cases respect the budget, but realized errors need not be optimal.',42,1039,758,10,color=MUTED)
text('Evidence: a workload-error tradeoff. Limits: no extra count-policy advantage over uncertainty; real times, reviewer accuracy, factory prevalence, and external lots remain unverified.',42,1094,758,11,True)
footer();c.save()
import fitz
doc=fitz.open(DEST/'wafer_final_project_poster_3pages_en.pdf');assert len(doc)==3
for i,page in enumerate(doc):
    assert len(page.get_text())>200
    page.get_pixmap(matrix=fitz.Matrix(1.6,1.6)).save(DEST/f'poster_page_{i+1:02d}_en.png')
print('Created English 3-page PDF and PNG posters')
