"""Three A3 poster pages, rendered from genuine maps and measured experiments."""
import json
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import uniform_filter
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader
from wafer_data import load_eligible, CLASS_NAMES

ROOT = Path(__file__).parent
RES = ROOT/'results/review_v1'
DEST = ROOT/'output/pdf'
DEST.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont('KR', r'C:\Windows\Fonts\malgun.ttf'))
pdfmetrics.registerFont(TTFont('KRB', r'C:\Windows\Fonts\malgunbd.ttf'))
W, H = 841.89, 1190.55
INK, TEAL, MUTED, BG, LINE = '#143047', '#087f86', '#526a7c', '#f1f6fa', '#d9e5ed'
c = canvas.Canvas(str(DEST/'wafer_final_project_poster_3pages.pdf'), pagesize=(W,H))
c.setTitle('웨이퍼 결함 분류에서 품질검토 최적화까지 - InFact 최종 프로젝트')
c.setAuthor('신도윤 | InFact 프로젝트')


def box(x,y,w,h,fill=BG,stroke=None,r=10):
    c.setFillColor(HexColor(fill))
    c.setStrokeColor(HexColor(stroke or fill))
    c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=bool(stroke))


def text(s,x,y,w,size=12,bold=False,color=INK,leading=None):
    style=ParagraphStyle('p',fontName='KRB' if bold else 'KR',fontSize=size,
        leading=leading or size*1.55,textColor=HexColor(color),wordWrap='CJK',spaceAfter=0)
    p=Paragraph(s,style)
    _,height=p.wrap(w,1000)
    p.drawOn(c,x,H-y-height)
    return height


def image(path,x,y,w,h):
    if isinstance(path,Image.Image):
        im=ImageReader(path)
    else:
        im=ImageReader(str(path))
    c.drawImage(im,x,H-y-h,width=w,height=h,preserveAspectRatio=True,anchor='c',mask='auto')


def header(num,kicker,title,subtitle):
    c.setFillColor(HexColor('#ffffff'));c.rect(0,0,W,H,fill=1,stroke=0)
    box(0,0,W,12,TEAL,r=0)
    text('INFACT · 가천대학교 교내 학회 · 4인 · 한 학기 프로젝트',42,34,720,10,True,TEAL)
    text(kicker,42,64,720,13,True,MUTED)
    text(title,42,91,755,28,True)
    text(subtitle,42,139,755,12,color=MUTED)
    c.setStrokeColor(HexColor(LINE));c.line(42,54,W-42,54)
    text(f'{num} / 3',W-90,34,50,10,True,TEAL)


def footer(num):
    c.setStrokeColor(HexColor(LINE));c.line(42,58,W-42,58)
    text('자료: MixedWM38 공개 데이터 · seed 42 고정 테스트 · 실측 공장 효과와 구분',42,H-47,690,9,color=MUTED)
    c.linkURL('https://github.com/Junliangwangdhu/WaferMap',(42,12,450,42),relative=0)


def section(title,y):
    text(title,42,y,755,17,True)


def table(rows,x,y,widths,fontsize=11):
    st=ParagraphStyle('cell',fontName='KR',fontSize=fontsize,leading=fontsize*1.45,wordWrap='CJK',textColor=HexColor(INK))
    data=[[Paragraph(str(cell),st) for cell in row] for row in rows]
    t=Table(data,colWidths=widths,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),HexColor('#def0f1')),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[white,HexColor('#f3f7fa')]),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),10),
        ('BOTTOMPADDING',(0,0),(-1,-1),10),('LEFTPADDING',(0,0),(-1,-1),10),
        ('LINEBELOW',(0,0),(-1,0),.8,HexColor(TEAL)),
        ('LINEBELOW',(0,1),(-1,-1),.3,HexColor(LINE))]))
    _,h=t.wrap(sum(widths),1000);t.drawOn(c,x,H-y-h)
    return h


meta=json.loads((RES/'evaluation.json').read_text(encoding='utf-8'))
audit=json.loads((RES/'data_audit.json').read_text(encoding='utf-8'))
pol=pd.read_csv(RES/'review_policy_results.csv')
config=json.loads((ROOT/'outputs/review_v1/local_config.json').read_text())
maps,y,ids,_=load_eligible(config['data'])
train_ids=set(pd.read_csv(RES/'split_manifest.csv').query("split == 'train'").source_index)
yy,xx=np.mgrid[:52,:52];r=np.sqrt((xx-25.5)**2+(yy-25.5)**2)/25.5
def mean(a,mask):
    return float(a[mask].mean()) if mask.any() else 0.
def score(m,cl):
    f=(m==2).astype(float);active=m>0
    if cl==0:return -f[active].mean()
    if cl==1:return mean(f,(r<.3)&active)-mean(f,(r>.5)&active)
    if cl==2:return mean(f,(r>.25)&(r<.65)&active)-mean(f,(r<.2)&active)
    if cl==4:return mean(f,(r>.8)&active)-mean(f,(r<.55)&active)
    if cl==6:return f[active].mean()
    density=uniform_filter(f,size=9)
    if cl==3:return float(density[(r>.65)&active].max()-mean(f,(r<.4)&active))
    if cl==5:return float(density[active].max()-density[active].mean())
    if cl==7:
        # Maximum line-density contrast across horizontal, vertical and diagonal directions.
        lines=[f.sum(axis=0),f.sum(axis=1)]
        lines += [np.array([np.diag(np.rot90(f,k),k=o).sum() for o in range(-40,41)]) for k in (0,1)]
        return max(float(v.max()) for v in lines)-f.sum()/52
    return float(f[active].std())

desc=[('Normal','지배적인 결함 패턴 없음','불량 다이가 전혀 없다는 뜻은 아닙니다.'),
 ('Center','중앙부 집중형','중앙과 바깥의 불량 밀도 차이를 봅니다.'),
 ('Donut','중간 반경의 고리형','중심을 둘러싼 띠 모양이 특징입니다.'),
 ('Edge-Loc','가장자리 국소 집중형','외곽 일부 구역에 집중되는 패턴입니다.'),
 ('Edge-Ring','가장자리 고리형','외곽을 따라 넓게 분포하는 패턴입니다.'),
 ('Loc','국소 집중형','특정 위치의 불량 덩어리를 봅니다.'),
 ('Near-Full','광범위 불량형','활성 다이 대부분에 불량이 나타납니다.'),
 ('Scratch','선형 패턴','선 방향의 집중이 주변 잡음과 함께 나타납니다.'),
 ('Random','불규칙 분포형','뚜렷한 단일 기하 패턴이 약한 유형입니다.')]
selected=[]
palette=np.array([[235,241,245],[35,163,157],[239,119,82]],dtype='uint8')
for cl in range(9):
    candidates=[i for i in np.flatnonzero(y==cl) if int(ids[i]) in train_ids]
    idx=max(candidates,key=lambda i:score(maps[i],cl))
    selected.append(idx)
(DEST/'pattern_example_provenance.json').write_text(json.dumps({
    'selection':'Training split only; maximize simple visual contrast for explanation, not performance evaluation',
    'samples':[dict(class_name=CLASS_NAMES[cl],source_index=int(ids[i])) for cl,i in enumerate(selected)]},indent=2),encoding='utf-8')

header(1,'01  문제 이해와 전체 흐름','웨이퍼의 불량 모양을 읽고, 검토할 대상을 고르다',
       '반도체 품질 데이터 분석 + CNN 패턴 분류 + 검토자원 배분<br/>신도윤 담당: 주제 선정 · 데이터 분석 · CNN 모델링 · 산업공학적 의사결정 평가')
box(42,186,758,85,'#e7f4f3')
text('우리가 풀려는 질문',58,198,170,12,True,TEAL)
text('검사된 웨이퍼 맵이 많고 사람이 모두 확인할 수 없다면,<br/>어떤 분류 결과를 먼저 검토해야 남는 오류를 줄일 수 있을까?',58,222,720,14,True)
steps=[('1. 공개 데이터','52×52 다이 상태와 결함 라벨'),('2. 정제·분할','값 검증, 중복 제거, 4개 집합'),
       ('3. 모델 학습','CNN과 랜덤포레스트 비교'),('4. 확률 보정','별도 집합에서 확신도를 보정'),
       ('5. 검토 추천','같은 건수·시간 예산에서 선정'),('6. 의사결정 평가','잔여 오류·손실·검토량 비교')]
for k,(title,body) in enumerate(steps):
    x=42+(k%3)*258;y0=285+(k//3)*74
    box(x,y0,242,61)
    text(title,x+12,y0+8,218,12,True,TEAL);text(body,x+12,y0+30,220,10)
section('9개 분류 패턴: 어디에, 어떤 모양으로 불량이 모이는가?',450)
text('회색 = 웨이퍼 바깥 · 청록 = 정상 다이 · 주황 = 불량 다이. 사진이 아니라 전기검사 결과의 격자 지도입니다.',42,482,758,10,color=MUTED)
for cl,idx in enumerate(selected):
    x=42+(cl%3)*258;y0=513+(cl//3)*184
    box(x,y0,242,173)
    im=Image.fromarray(palette[maps[idx].astype(int)]).resize((312,312),Image.Resampling.NEAREST)
    im.save(DEST/f'pattern_{cl:02d}.png')
    image(im,x+10,y0+11,105,105)
    name,meaning,note=desc[cl]
    text(name,x+126,y0+12,107,12,True,TEAL)
    text(meaning,x+126,y0+37,104,11,True)
    text(f'원본 #{int(ids[idx])}',x+126,y0+80,104,9,color=MUTED)
    text(note,x+11,y0+125,220,10)
text('설명용 그림은 학습 집합에서 특징이 두드러지는 라벨 표본을 골랐습니다. 모델 예측 예시가 아니며, 원본 인덱스를 기록했습니다. 데이터에는 GAN 생성 맵이 일부 포함되어 있습니다.',42,1081,755,10,color=MUTED)
footer(1);c.showPage()

header(2,'02  데이터와 모델 검증','모델은 얼마나 맞히고, 어디에서 틀리는가?',
       '원본 데이터의 단위부터 최종 테스트까지 추적 가능한 실험으로 확인했습니다.')
section('정제 과정과 데이터 분할',185)
table([['데이터 처리 단계','맵 수'],['공개 파일의 원본','38,015'],['정상 + 단일 결함 후보','8,015'],
       ['정의되지 않은 다이 값 3 포함 제외','105'],['정확·회전·반사 중복 제거','20'],['최종 고유 맵','7,890']],42,219,[385,115])
box(561,219,239,264)
text('정답 누출을 막는 4분할',576,233,208,13,True,TEAL)
text('학습 4,733개<br/>모델 선택용 검증 1,184개<br/>확률 보정 789개<br/>최종 테스트 1,184개',576,269,208,12)
text('Seed 42. 같은 맵의 정확·회전·반사 중복이 집합을 넘지 않도록 제거했습니다. 유사 생성 표본까지 모두 검출한 것은 아닙니다.',576,376,208,10,color=MUTED)
section('최종 테스트 결과: 동일 분할에서 기준 모델과 비교',511)
rows=[['모델','정확도','Macro-F1','Log loss','ECE']]
for key,title in [('random_forest','랜덤포레스트'),('cnn_raw','CNN'),('cnn_calibrated','CNN + 확률 보정')]:
    m=meta[key];rows.append([title,f"{m['accuracy']:.2%}",f"{m['macro_f1']:.4f}",f"{m['log_loss']:.4f}",f"{m['ece_10_bins']:.4f}"])
table(rows,42,546,[270,120,120,125,123],11)
text('정확도: 전체 정답 비율 · Macro-F1: 9개 클래스의 F1을 같은 비중으로 평균 · Log loss / ECE: 예측 확률의 품질을 보는 서로 다른 지표',42,707,758,10,color=MUTED)
image(RES/'confusion_matrix.png',42,747,455,354)
text('혼동행렬 읽는 법',521,751,260,15,True,TEAL)
text('행은 실제 라벨, 열은 CNN 예측입니다. 대각선 밖의 숫자가 오류입니다.',521,789,265,12)
text('가장 취약한 유형: Edge-Loc',521,857,265,13,True)
text('150개 중 117개 정답, 재현율 78%.<br/>33개 오류 중 Edge-Ring 18개, Scratch 15개로 혼동했습니다.',521,888,265,12)
text('정상 누락은 이 테스트에서 0건',521,975,265,13,True)
text('‘실제 현장에서도 누락이 없다’는 뜻은 아닙니다. Near-Full 테스트 표본도 20개로 적습니다.',521,1006,265,11,color=MUTED)
text('CNN은 기존 구조를 유지해 최대 30 epoch 학습했습니다. 확률 보정은 별도 789개로 수행했으며 분류 라벨(argmax)은 바꾸지 않습니다. 테스트 1회·학습 seed 1개의 내부 평가입니다.',42,1100,758,10,color=MUTED)
footer(2);c.showPage()

header(3,'03  산업공학적 의사결정과 결과','분류 정확도를 검토 인력의 업무 선택으로 연결하다',
       '모델의 점수와 운영정책의 효과를 각각 평가하고, 유리하지 않은 결과까지 공개합니다.')
box(42,186,758,80,'#e7f4f3')
text('검토 대상은 예측값만으로 선정하고, 정답은 선정 후 평가에만 사용합니다.',57,199,725,14,True,TEAL)
text('기본 배정 = CNN 예측 패턴. 예상손실 = 각 실제 클래스의 예측 확률 × 해당 오분류 비용의 합.<br/>결함 패턴을 정상으로 분류하는 비용 1·5·10, 나머지 오류 비용 1은 연구용 가정입니다.',57,231,725,11)
table([['정책','선정 기준','검토 20% 후 잔여 오류'],['무작위','같은 건수를 무작위로 선정 (30개 시드 평균)','40.3건'],
       ['불확실성 우선','1 - 최대 보정 확률이 큰 순서','9건'],['예상 오류손실 우선','보정 확률로 계산한 예상손실이 큰 순서','9건']],42,288,[158,395,205],11)
text('검토 236 / 1,184개. 검토자가 선택된 오분류를 모두 바로잡는 이상적 시나리오이며 실제 사람 실험이 아닙니다.',42,463,758,10,color=MUTED)
image(RES/'review_tradeoff.png',42,492,758,305)
section('시간이 서로 다른 검토 작업: 예산 안에서 무엇을 고를까?',810)
text('목적: 선정 표본의 예상손실 합 최대화 / 제약: 선정 표본의 가정시간 합 ≤ 예산 / 변수: 선택 여부 0 또는 1',42,846,758,11)
table([['전체 가정시간 대비 예산','불확실성 우선 잔여 오류','MILP 잔여 오류'],['10%','16건','17건 (더 불리)'],
       ['20%','9건','5건'],['30%','1건','1건']],42,876,[280,239,239],11)
text('가정시간은 불량 다이 수를 학습 집합 분위수로 나눈 1·2·3단위이며 실측 분이 아닙니다. 누락 비용 5, 완전 교정 조건. MILP는 모든 9개 실험에서 예산을 만족했지만 실제 오류 최소화를 보장하지 않습니다.',42,1039,758,10,color=MUTED)
text('얻은 것: 검토량과 잔여 오류의 관계를 정량화. 남은 것: 비용정책의 추가 우월성 미확인, 실제 검토시간·사람 정확도·공장 발생률·외부 로트 검증 필요.',42,1094,758,11,True)
footer(3);c.save()

# Render every finished page using the embedded TrueType font.
import fitz
doc=fitz.open(DEST/'wafer_final_project_poster_3pages.pdf')
assert len(doc)==3
for i,page in enumerate(doc):
    page.get_pixmap(matrix=fitz.Matrix(1.6,1.6)).save(DEST/f'poster_page_{i+1:02d}.png')
    assert len(page.get_text())>200
print('Created searchable 3-page PDF and three PNG posters:',DEST)
