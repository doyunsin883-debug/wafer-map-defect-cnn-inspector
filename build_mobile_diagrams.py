"""Render mobile-safe static diagrams; preserve Mermaid source separately."""
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).parent
DEST=ROOT/'assets/final_diagrams'; DEST.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'docs/diagram_sources'; SRC.mkdir(parents=True,exist_ok=True)
REG=r'C:\Windows\Fonts\malgun.ttf';BOLD=r'C:\Windows\Fonts\malgunbd.ttf'
INK='#143047';TEAL='#087f86';MUTED='#526a7c';BG='#eff6fa'
def font(size,bold=False):return ImageFont.truetype(BOLD if bold else REG,size)
def wrap(draw,s,f,width):
    lines=[]
    for part in s.split('\n'):
        if part.isascii() and ' ' in part:
            line=''
            for word in part.split():
                candidate=(line+' '+word).strip()
                if line and draw.textlength(candidate,font=f)>width:lines.append(line);line=word
                else:line=candidate
            lines.append(line)
            continue
        line=''
        for ch in part:
            if line and draw.textlength(line+ch,font=f)>width:lines.append(line);line=ch
            else:line+=ch
        lines.append(line)
    return lines
def label(draw,s,rect,size=28,bold=False,fill=INK):
    x,y,w,h=rect;f=font(size,bold);lines=wrap(draw,s,f,w-28);lh=int(size*1.5)
    start=y+(h-len(lines)*lh)/2
    for i,line in enumerate(lines):draw.text((x+w/2,start+i*lh),line,font=f,fill=fill,anchor='mt')
def arrow(draw,a,b,color=TEAL,width=4):
    import math
    draw.line([a,b],fill=color,width=width)
    angle=math.atan2(b[1]-a[1],b[0]-a[0]);r=13
    p=[b,(b[0]-r*math.cos(angle-.45),b[1]-r*math.sin(angle-.45)),(b[0]-r*math.cos(angle+.45),b[1]-r*math.sin(angle+.45))]
    draw.polygon(p,fill=color)
def base(title,h,subtitle='',w=900):
    im=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(im);d.rectangle((0,0,w,12),fill=TEAL)
    label(d,title,(30,28,w-60,90),32,True)
    if subtitle:label(d,subtitle,(30,114,w-60,75),21,fill=MUTED)
    return im,d
def vertical(title,nodes,path,subtitle=''):
    top=210;step=145;h=top+step*len(nodes)+45;im,d=base(title,h,subtitle)
    for i,s in enumerate(nodes):
        yy=top+i*step
        if i:arrow(d,(450,yy-38),(450,yy-8))
        d.rounded_rectangle((90,yy,810,yy+107),radius=15,fill=BG,outline='#c6dce6',width=2)
        label(d,s,(100,yy,700,107),27,i in (0,len(nodes)-1))
    im.save(path,optimize=True)

for lang in ('kr','en'):
    kr=lang=='kr'
    vertical('전체 사고와 분석 흐름' if kr else 'Reasoning and analysis workflow',
      ['동일한 불량률에도 공간 패턴은 다르다','공개 데이터 검증: 값·라벨·중복','학습 / 검증 / 보정 / 테스트 분리','CNN과 랜덤포레스트를 같은 분할로 비교',
       '혼동행렬·Macro-F1·확률 신뢰성 평가','검토 가능 건수에 따른 우선순위 선정','가정시간 예산 아래 MILP·탐욕법 비교','잔여 오류·가정 손실·불리한 결과 기록'] if kr else
      ['Equal fail rates can hide different patterns','Validate die states, labels, and duplicates','Separate training / validation / calibration / test','Compare CNN and random forest on identical splits',
       'Evaluate confusion matrix, Macro-F1, confidence','Rank cases under limited review counts','Compare MILP and greedy under assumed time budgets','Record residual errors, assumed loss, and failures'],
      DEST/f'workflow_{lang}.png','분류 결과를 검토 의사결정으로 연결' if kr else 'Connect classification to review decisions')
    vertical('CNN 분석모델과 층별 출력' if kr else 'CNN model and layer outputs',
      ['입력: 52×52×1 · 다이 값 / 2','Conv32 + ReLU → 52×52×32','MaxPool → 26×26×32','Conv64 + ReLU + Pool → 13×13×64',
       'Conv128 + ReLU + Pool → 6×6×128','GlobalAveragePooling → 128','Dense128 + ReLU + Dropout 0.3','Dense9 + Softmax → 9종 패턴 확률'] if kr else
      ['Input: 52×52×1 · die codes / 2','Conv32 + ReLU → 52×52×32','MaxPool → 26×26×32','Conv64 + ReLU + Pool → 13×13×64',
       'Conv128 + ReLU + Pool → 6×6×128','Global average pooling → 128','Dense128 + ReLU + Dropout 0.3','Dense9 + Softmax → nine pattern probabilities'],
      DEST/f'cnn_{lang}.png','Adam · Cross-entropy · 검증 loss 기반 모델 선택' if kr else 'Adam · Cross-entropy · validation-loss model selection')
    vertical('현재 실제 배치 구조' if kr else 'Implemented deployment model',
      ['사용자 로컬 PC: 공개 NPZ 파일','오프라인 데이터 검증·중복 제거','TensorFlow 학습 → 확률 보정·테스트','가중치 / 예측 CSV / JSON / 테스트 맵 저장',
       '정책 실험·SciPy MILP → 보고서·포스터','Flask 127.0.0.1:5001: 저장된 예측 읽기','확률 기반 추천 재계산 → 브라우저·Canvas','운영 서버·인증·모니터링은 향후 계획'] if kr else
      ['Local workstation: public NPZ archive','Offline validation and deduplication','TensorFlow training → calibration and testing','Save weights / predictions / JSON / test maps',
       'Policy experiments and SciPy MILP → reports','Flask 127.0.0.1:5001 reads saved predictions','Recompute rankings → browser and Canvas','Hosted services / authentication / monitoring: future'],
      DEST/f'deployment_{lang}.png','로컬 시뮬레이터이며 생산 운영 배포가 아님' if kr else 'Local simulator; not a production deployment')
    im,d=base('유스케이스 관계도' if kr else 'Use-case relationships',1130,
              '구현된 역할과 기능 · 실제 사람 판정 기록은 미구현' if kr else 'Implemented actors and functions; actual review logging is not implemented')
    d.rounded_rectangle((320,205,865,1060),radius=20,outline='#bed4e0',width=3)
    label(d,'시스템 경계' if kr else 'System boundary',(350,215,480,50),23,True,TEAL)
    actors=['분석자·개발자','검토 사용자','오프라인 평가자'] if kr else ['Analyst / developer','Review user','Offline evaluator']
    uses=[['데이터 검증','모델 학습·보정·평가','보고서 생성'],['정책·검토량 선택','추천 원본 맵 확인'],['평가용 정답 공개']] if kr else [
        ['Validate data','Train, calibrate, evaluate','Generate report'],['Choose policy and capacity','Inspect source maps'],['Reveal evaluation truth']]
    ys=[300,640,900]
    for a,tasks,y0 in zip(actors,uses,ys):
        d.rounded_rectangle((30,y0,265,y0+112),radius=15,fill='#e3f2f1')
        label(d,a,(34,y0,227,112),25,True)
        for j,s in enumerate(tasks):
            yy=y0-45+j*105
            d.rounded_rectangle((370,yy,820,yy+83),radius=40,fill=BG,outline='#c6dce6',width=2)
            label(d,s,(380,yy,430,83),25)
            arrow(d,(265,y0+56),(370,yy+41))
    im.save(DEST/f'usecase_{lang}.png',optimize=True)
    w=1100;im,d=base('검토 추천 요청의 시퀀스' if kr else 'Review recommendation sequence',1530,
        '추천은 정답 없이 계산하고, 정답은 선정 후 평가에만 사용' if kr else 'Selection does not use truth; evaluation occurs afterward',w=w)
    heads=['사용자','브라우저','Flask API','저장 파일','검토정책'] if kr else ['User','Browser','Flask API','Saved files','Policy']
    xs=[110,330,550,770,990]
    for x,s in zip(xs,heads):
        d.rounded_rectangle((x-95,210,x+95,285),radius=12,fill='#e3f2f1');label(d,s,(x-95,210,190,75),23,True)
        d.line((x,285,x,1460),fill='#c6d5df',width=2)
    msgs=[(0,1,'정책·비율·비용 선택'),(1,2,'GET /api/review'),(2,3,'확률 CSV·원본 인덱스 읽기'),(3,2,'저장된 확률 반환'),(2,4,'확률·비용으로 점수·선정'),
          (4,2,'선정 인덱스 반환'),(2,2,'선정 후 실제 라벨로 오류 평가'),(2,1,'추천 목록·평가 JSON'),(0,1,'추천 표본 클릭'),(1,2,'GET /api/map/position'),(2,1,'원본 52×52 맵'),(1,0,'Canvas에 맵 표시')] if kr else [
          (0,1,'Choose policy, fraction, cost'),(1,2,'GET /api/review'),(2,3,'Read probabilities and source IDs'),(3,2,'Return saved probabilities'),(2,4,'Score and select without truth'),
          (4,2,'Return selected positions'),(2,2,'Evaluate using truth after selection'),(2,1,'Recommendation and metric JSON'),(0,1,'Select a recommended case'),(1,2,'GET /api/map/position'),(2,1,'Source 52×52 map'),(1,0,'Render map on Canvas')]
    for j,(a,b,s) in enumerate(msgs):
        yy=345+j*90
        if a==b:
            d.rounded_rectangle((xs[a]-210,yy-40,xs[a]+210,yy+19),radius=8,fill='#fff1dc');label(d,s,(xs[a]-210,yy-40,420,59),19)
        else:
            arrow(d,(xs[a],yy),(xs[b],yy));center=(xs[a]+xs[b])/2
            tw=max(300,abs(xs[a]-xs[b])+30)
            label(d,s,(max(10,min(w-tw-10,center-tw/2)),yy-51,tw,48),19)
    im.save(DEST/f'sequence_{lang}.png',optimize=True)

# Preserve the exact original definitions once, then replace inline code by PNGs.
RAW='https://raw.githubusercontent.com/doyunsin883-debug/wafer-map-defect-cnn-inspector/main/'
specs=[('README.md','kr',['workflow','usecase','sequence','deployment']),
       ('docs/FINAL_TECHNICAL_RECORD_KR.md','kr',['workflow','usecase','cnn','sequence','deployment']),
       ('docs/FINAL_TECHNICAL_RECORD_EN.md','en',['workflow','usecase','cnn','sequence','deployment'])]
for filename,lang,kinds in specs:
    path=ROOT/filename;s=path.read_text(encoding='utf-8');count=[0]
    def replace(m):
        kind=kinds[count[0]];count[0]+=1
        source=f'{Path(filename).stem}_{kind}.mmd';(SRC/source).write_text(m.group(1).strip()+'\n',encoding='utf-8')
        src=f'docs/diagram_sources/{source}'
        image_path=f'assets/final_diagrams/{kind}_{lang}.png'
        return f'![{kind} diagram / 다이어그램]({RAW}{image_path})\n\n[Diagram source / 원본 코드]({"" if filename=="README.md" else "../"}{src})'
    s=re.sub(r'```mermaid\s*\n(.*?)```',replace,s,flags=re.S)
    path.write_text(s,encoding='utf-8')

# Smaller, direct-address poster previews for mobile GitHub clients.
for lang in ('kr','en'):
    suffix='' if lang=='kr' else '_en'
    for i in range(1,4):
        name=f'poster_page_{i:02d}{suffix}.png';im=Image.open(ROOT/'output/pdf'/name).convert('RGB')
        im.thumbnail((900,1600),Image.Resampling.LANCZOS)
        im.save(DEST/f'mobile_{name}',optimize=True)
for filename in ['README.md','README_EN.md']:
    path=ROOT/filename;s=path.read_text(encoding='utf-8')
    s=re.sub(r'!\[([^\]]+)\]\(output/pdf/(poster_page_[^)]+\.png)\)',lambda m:f'![{m[1]}]({RAW}assets/final_diagrams/mobile_{m[2]})',s)
    s=s.replace('<details>\n<summary><b>English posters — expand to read all three pages</b></summary>','### English posters')
    s=s.replace('</details>','')
    path.write_text(s,encoding='utf-8')
for lang in ('kr','en'):
    suffix='' if lang=='kr' else '_en'
    title='모바일 프로젝트 보기' if lang=='kr' else 'Mobile project guide'
    lead='이미지는 터치해서 확대할 수 있습니다. 다이어그램은 코드가 아닌 PNG입니다.' if lang=='kr' else 'Tap images to zoom. Diagrams are PNG images, not executable Mermaid blocks.'
    s=f'# {title}\n\n{lead}\n\n'
    s+=f'[PDF]({RAW}output/pdf/wafer_final_project_poster_3pages{suffix}.pdf) · [Full record](FINAL_TECHNICAL_RECORD_{lang.upper()}.md)\n\n'
    for i in range(1,4):s+=f'## {i} / 3\n\n![Poster {i}]({RAW}assets/final_diagrams/mobile_poster_page_{i:02d}{suffix}.png)\n\n'
    for kind in ['workflow','usecase','cnn','sequence','deployment']:
        s+=f'## {kind}\n\n![{kind}]({RAW}assets/final_diagrams/{kind}_{lang}.png)\n\n'
    (ROOT/'docs'/f'MOBILE_{lang.upper()}.md').write_text(s,encoding='utf-8')
p=ROOT/'README.md';s=p.read_text(encoding='utf-8')
marker='## 1. 프로젝트와 내 역할'
if '**모바일 전용 보기' not in s:
    s=s.replace(marker,'**모바일 전용 보기 / Mobile:** [한국어](docs/MOBILE_KR.md) · [English](docs/MOBILE_EN.md)\n\n'+marker)
p.write_text(s,encoding='utf-8')
print('Rendered 10 static diagrams, 6 mobile posters; replaced inline Mermaid and added mobile guides.')
