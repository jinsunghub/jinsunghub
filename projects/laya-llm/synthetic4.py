"""Explicit Korean clause composition. Offline synthetic labels, not human gold."""
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

FIELDS = ('distance','safety','streetlight','cctv','stairs','crossing','bridge','time')
SPEC = dict(single=100000, compound2=140000, compound3=100000, compound4=40000,
            neutral=10000, partial=8000, nonrequest=2000)
SEED = 20261102
MAX_MASKED_REPEATS = 8

# Each noun phrase specifies exactly ONE supported factor. A general request
# ending changes politeness, never the label. No held-out clause bank is reused.
NOUNS = {
 ('distance','apply'): '걸어가는 총거리가 제일 짧은 경로|걸음 수보다 이동 거리 자체가 짧은 길|가능한 경로 중 거리가 최소인 길|돌아가는 거리 없이 가장 짧게 잇는 길|출발점과 도착점을 최단거리로 잇는 동선|이동 거리를 최우선으로 줄인 경로|도보 거리 기준으로 가장 가까운 길|다른 조건보다 짧은 거리를 우선한 길|전체 도보 길이가 최소인 경로|지름길 위주로 이어지는 경로|짧은 이동 거리를 우선해서 고른 길|목적지까지 가장 적은 거리를 걷는 동선',
 ('safety','apply'): '전반적인 보행 안전을 우선한 길|안전한 이동을 먼저 고려한 경로|위급할 때 경찰에 도움을 청하기 쉬운 길|파출소 인근을 경유하는 동선|지구대 옆을 거쳐 가는 경로|소방서와 가까운 구간을 잇는 길|응급의료기관 접근성이 좋은 길|응급실 인근을 지나는 동선|안전시설을 이용하기 편한 경로|119안전센터 주변을 거쳐 가는 길|도움을 받을 시설에 접근하기 좋은 경로|경찰서 인근 구간을 따라가는 길',
 ('streetlight','apply'): '가로등 불빛이 충분한 길|보행 구간의 조명이 고르게 밝은 경로|어두운 구간 없이 조명이 잘 갖춰진 길|가로등이 촘촘하게 설치된 경로|걷는 내내 길이 환한 동선|길바닥이 잘 보이도록 조명된 길|가로등 밝기를 우선해서 고른 경로|골목 조명이 충분히 켜진 길|어둡지 않고 환하게 이어진 길|가로등 설치가 풍부한 구간을 잇는 동선|조명 시설이 잘 마련된 경로|불빛이 부족한 구간을 피하는 길',
 ('cctv','apply'): 'CCTV 설치 밀도가 높은 경로|방범용 CCTV가 충분한 길|방범카메라 주변을 따라가는 경로|씨씨티비가 촘촘하게 있는 길|감시카메라 설치 구간이 많은 동선|주변 CCTV 수를 우선해서 고른 길|방범카메라가 잘 갖춰진 구간을 잇는 길|가까운 곳에 CCTV가 있는 경로|CCTV가 계속 보이는 구간 위주의 동선|방범용 카메라가 충분히 배치된 길|씨씨티비 설치가 잘 된 경로|감시 카메라가 많은 구간을 지나는 길',
 ('stairs','avoid'): '계단 구간을 한 군데도 포함하지 않은 길|층계를 전혀 이용하지 않는 경로|계단이 나타나는 구간을 모두 제외한 동선|계단을 오르내릴 필요가 없는 길|층계가 있는 곳을 완전히 우회하는 경로|계단을 한 번도 밟지 않는 길|계단 이용 구간을 빠짐없이 뺀 경로|계단 통과가 전혀 없는 동선|계단을 모두 피해 갈 수 있는 길|층계 없이 끝까지 이동하는 경로|계단이 하나도 들어가지 않는 길|계단을 완전히 배제한 도보 동선',
 ('stairs','minimize'): '계단을 일부 허용하되 통과 횟수를 줄인 길|층계가 있어도 되지만 가능한 적게 지나는 경로|계단 수가 적은 쪽을 우선한 길|계단을 가급적 덜 이용하는 동선|완전히 없앨 수 없다면 계단 구간을 줄인 경로|계단 이용을 최소한으로 제한한 길|조금은 괜찮지만 계단을 되도록 줄인 경로|층계 통과가 적게 들어간 동선|계단을 최대한 적게 오르내리는 길|일부 계단은 허용하면서 횟수를 최소화한 경로|계단을 덜 거치는 쪽으로 고른 길|층계가 나오는 구간 수를 줄인 동선',
 ('crossing','avoid'): '횡단보도를 한 번도 건너지 않는 길|건널목 통과를 완전히 제외한 경로|횡단보도가 있는 구간을 모두 피한 동선|도로의 건널목을 전혀 이용하지 않는 길|횡단보도 없는 구간만 이어지는 경로|건널목을 하나도 거치지 않는 길|횡단보도 통과를 빠짐없이 뺀 동선|건널목 이용이 전혀 없는 경로|횡단보도를 완전히 우회하는 길|건널목을 모두 피해 갈 수 있는 경로|횡단보도 구간을 전부 배제한 길|건널목 없이 끝까지 이어지는 동선',
 ('crossing','minimize'): '횡단보도를 일부 건너도 되지만 횟수가 적은 길|건널목을 가능한 적게 이용하는 경로|횡단보도 통과 수를 줄인 동선|필요한 건널목만 최소한으로 건너는 길|횡단보도가 있어도 되지만 적게 거치는 경로|건널목 이용을 되도록 줄인 길|완전 제외보다는 횡단보도 수를 최소화한 경로|건널목을 덜 건너는 쪽으로 고른 동선|횡단보도 통과가 적게 포함된 길|일부 허용하면서 건널목 횟수를 줄인 경로|횡단보도를 가급적 덜 이용하는 길|건널목 수가 적은 쪽을 우선한 경로',
 ('bridge','apply'): '보행육교를 이용해서 도로를 건너는 길|육교 통과가 들어간 경로|고가보도를 거쳐 이동하는 동선|도로를 육교로 건너도록 이어진 길|보행육교를 경유하는 경로|육교 이용을 우선해서 고른 길|육교 위로 건너가는 구간이 있는 동선|보행육교가 포함된 길|고가보도를 이용하는 쪽의 경로|육교를 통해 반대편으로 가는 길|육교 통과를 포함해 정한 동선|육교 이용 구간을 넣은 경로',
 ('bridge','avoid'): '육교 통과를 한 군데도 포함하지 않은 길|보행육교를 전혀 이용하지 않는 경로|고가보도가 있는 구간을 모두 피한 동선|육교를 한 번도 건너지 않는 길|육교 위로 올라갈 필요가 없는 경로|보행육교 구간을 완전히 뺀 길|육교를 모두 우회해서 가는 동선|고가보도 없이 이어지는 길|육교 이용이 전혀 없는 경로|육교를 빠짐없이 제외한 동선|보행육교가 하나도 포함되지 않은 길|육교 통과를 완전히 배제한 경로',
 ('bridge','minimize'): '육교는 일부 허용하되 통과 수를 줄인 길|보행육교를 되도록 적게 이용하는 경로|고가보도를 덜 거치는 동선|육교가 있어도 되지만 횟수를 최소화한 길|육교 이용 구간이 적은 경로|완전 제외보다는 육교 수를 줄인 동선|육교를 가능한 적게 건너는 길|일부 통과는 괜찮지만 보행육교가 적은 경로|육교 통과 횟수를 최대한 줄인 길|고가보도 이용을 가급적 덜 하는 동선|육교를 조금만 거치는 경로|육교 수가 적은 쪽을 우선한 길',
}
ENDINGS = '을 찾아주세요|을 추천해 주세요|로 안내해 주세요|로 갈 수 있게 알려주세요|로 잡아주실 수 있나요?|을 보여주시면 좋겠어요|을 원합니다|을 골라주실래요?|로 가고 싶어요|을 추천해줘'.split('|')
# Nouns end in either 길/경로/동선. Use Korean object particle automatically.
def object_particle(text):
    last = ord(text[-1])
    return '을' if 0xAC00 <= last <= 0xD7A3 and (last-0xAC00)%28 else '를'

PLACES = '집|회사|학교|대학교 정문|학원|도서관|주민센터|구청|우체국|동네 공원|아파트 정문|아파트 후문|지하철역 1번 출구|지하철역 3번 출구|버스 정류장|문화센터|체육관|미술관|박물관|동네 시장|마트 입구|카페|서점|약속 장소|광장|주차장 입구|동네 빵집|복지관|청소년센터|어린이집|시청|구민회관|영화관|동네 약국|공원 입구|상가 입구|사무실|기차역|스터디카페|정문 앞 버스 정류장|도화역|주안역|제물포역|인하대역|숭의역|수봉도서관|미추홀구청|수봉공원|석바위시장|신기시장|인하대학교|용현초등학교|관교초등학교|서울숲역|왕십리역|성수역|건대입구역|잠실역|삼성역|선릉역|서울역|용산역|공덕역|합정역|홍대입구역|신촌역|이대역|대흥역|마포구청|동네 은행|종합운동장|동네 세탁소|편의점 앞|주민회관|공공도서관'.split('|')
ROUTES = [
 '{o}에서 {d}까지 걸어가려는데 길 좀 알려주세요.',
 '{d}에 걸어서 가려고 합니다. 출발 장소는 {o}입니다.',
 '출발은 {o}, 도착은 {d}입니다. 걸어가는 길이 필요해요.',
 '{o} 앞에 있어요. {d}에 가는 도보 동선을 부탁해요.',
 '{o}부터 {d}까지 어떻게 걸어가면 될까요?',
 '지금 {o}에 있는데 {d}로 걸어가려 해요.',
 '{o} 출발해서 {d} 도착하는 도보 경로를 보여주세요.',
 '도착지는 {d}이고 출발지는 {o}입니다. 길 안내 부탁해요.',
 '{o} 쪽에서 출발해 {d}에 가려 합니다. 걸어갈 거예요.',
 '{o}하고 {d} 사이를 걸어서 이동할 경로가 필요합니다.',
 '{o}에서 나와서 {d}까지 가는 길을 찾아줄래요?',
 '{d}까지 가야 하는데 {o}에서 걸어가면 어떻게 되나요?',
 '{o}에서 {d}까지 도보로 이동하려고 하는데요.',
 '{d}에 가려고 {o}에서 출발해요. 걷는 길을 안내해 주세요.',
 '{o}에서 {d} 쪽으로 걸어가고 싶어요.',
 '걸어서 {d}에 갈 겁니다. 출발점은 {o}로 잡아주세요.',
]
CONTEXTS = ['', '초행길이라 경로를 보고 가려 해요.', '길을 미리 확인하고 싶어서요.',
 '혼자 걸어갈 예정입니다.', '둘이 같이 걸어가려고 해요.', '약속 장소로 이동하려고요.',
 '짐을 들고 걸어갈 예정이에요.', '아는 사람을 만나러 갑니다.', '일을 보러 가는 중이에요.',
 '길 안내를 보고 이동하려 합니다.', '처음 방문하는 곳이에요.', '산책 겸 걸어서 이동합니다.',
 '지도에 걷는 동선을 표시해 주세요.', '출발하기 전에 동선을 확인하고 싶어요.',
 '걸어서 갈 예정이라 도보 안내가 필요합니다.', '친구와 만나기로 했어요.']
JOINS = [' ', ' 그리고 ', ' 추가로 ', '\n', ' 또 ']
TAILS = ['', '이렇게 부탁드려요.', '말씀드린 기준으로 안내해 주세요.', '이 기준을 반영해 주세요.',
         '위 내용을 반영해서 찾아주세요.', '길을 고를 때 참고해 주세요.', '안내를 부탁합니다.', '이대로 경로를 보여주세요.']
PENDING = {'distance':'이동 거리는', 'safety':'안전시설 조건은', 'streetlight':'가로등 조건은',
           'cctv':'CCTV 조건은', 'stairs':'계단 구간은', 'crossing':'횡단보도는', 'bridge':'육교는', 'time':'출발 시각은'}
NONREQUEST = ['{d}에 두고 온 책을 {o}에 가져와야 한다고 메모했어요.',
 '{o}에서 {d}까지 찍어 온 사진을 정리하는 중이에요.',
 '{o}와 {d}가 나오는 주소 목록을 정리해 뒀어요.',
 '{d}와 {o}를 방문했던 이야기를 기록하고 있어요.',
 '{o} 근처 가게에서 산 물건을 {d}에 두고 왔어요.',
 '{d}에 살던 친구가 {o}로 이사했다는 소식을 들었어요.',
 '{o}하고 {d}가 나온 여행 일기를 읽고 있어요.',
 '{o}와 {d}의 사진을 앨범에 넣었어요.']
NOTE_CONTEXTS = ['', '이건 개인 메모예요.', '지난 일을 정리하고 있습니다.', '일기 내용을 옮겨 적는 중이에요.',
 '친구에게 들은 이야기입니다.', '사진 설명을 작성하는 중입니다.', '기억해 두려고 적었습니다.', '기록을 남겨 두려고요.',
 '지난 방문 기록을 정리했어요.', '사진을 보다가 생각났어요.', '지인이 말해 준 내용이에요.', '일상 기록입니다.',
 '관련 내용을 노트에 적었어요.', '개인 앨범에 설명을 달았어요.', '지난 일정을 돌아봤어요.', '단순한 메모입니다.']
NOTE_TAILS = ['', '나중에 다시 읽어 보려고요.', '내용은 여기까지예요.', '기록을 저장해 뒀어요.',
 '잊기 전에 적어 뒀습니다.', '그런 일이 있었습니다.', '내용을 확인했어요.', '메모를 마쳤어요.']


def norm(text):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC',text)).casefold()


def bank():
    result = {}
    for (factor,choice), packed in NOUNS.items():
        for n,noun in enumerate(packed.split('|')):
            for k,ending in enumerate(ENDINGS):
                if ending.startswith('을'):
                    ending = object_particle(noun) + ending[1:]
                # Directional 로/으로 after a noun ending in consonant other than ㄹ.
                if ending.startswith('로') and (ord(noun[-1])-0xAC00)%28 not in (0,8):
                    ending = '으'+ending
                result[f'{factor}:{choice}:{n}:{k}'] = (factor,choice,noun+ending+('' if ending.endswith('?') else '.'))
    for choice,hours in [('day',(9,10,11,13,14,15,16)),('night',(0,1,2,3,21,22,23))]:
        for hour in hours:
            for minute in range(60):
                period=('오전' if hour<12 else '오후') if choice=='day' else ('새벽' if hour<6 else '밤')
                hour_word={1:'한',2:'두',3:'세',4:'네',5:'다섯',6:'여섯',7:'일곱',8:'여덟',9:'아홉',10:'열',11:'열한',12:'열두'}[hour%12 or 12]
                clocks = [f'{hour:02}:{minute:02}', f'{period} {hour%12 or 12}시 {minute}분',
                          f'{period} {hour_word} 시 {minute}분']
                for k,clock in enumerate(clocks):
                    for e,suffix in enumerate(['에 여기서 출발할 예정입니다.', '에 이동을 시작할 거예요.', '에 출발하는 걸로 안내해 주세요.']):
                        result[f'time:{choice}:{hour}:{minute}:{k}:{e}'] = ('time',choice,clock+suffix)
    spoken = {
        'day': '오전에 출발할게요.|오후에 걸어갈 예정이에요.|오늘 낮에 이동하려고 합니다.|한낮에 출발하는 경로예요.|오전 열 시에 나가려고요.|오후 두 시에 출발할게요.|오후 세 시에 걷기 시작할 거예요.|아침 아홉 시에 출발하려고 해요.|정오에 여기서 출발할 예정이에요.|낮 시간에 이동할 거예요.|내일 오전에 출발할 생각입니다.|내일 낮에 걸어서 갈 예정이에요.',
        'night': '오늘 밤에 출발하려고 해요.|새벽에 걸어서 나갈 예정이에요.|야간에 이동할 경로가 필요해요.|저녁에 출발할 생각입니다.|밤 아홉 시에 출발할게요.|밤 열 시에 걷기 시작하려고요.|새벽 두 시에 나갈 예정입니다.|자정에 여기서 출발합니다.|심야에 이동을 시작할 예정이에요.|내일 새벽에 출발하려 합니다.|늦은 밤에 걸어서 이동할 거예요.|밤 열한 시에 출발하는 경로예요.'}
    for choice,texts in spoken.items():
        for n,text in enumerate(texts.split('|')):result[f'time:{choice}:spoken:{n}']=('time',choice,text)
    for factor,text in PENDING.items():
        result[f'{factor}:pending'] = (factor,'pending',text)
    return result


BANK = bank()
ACTIVE = {f: [key for key,value in BANK.items() if value[0]==f and value[1]!='pending'] for f in FIELDS}


def render(recipe, category):
    choices = dict.fromkeys(FIELDS,'skip')
    clauses = []
    for key in recipe['atoms']:
        factor,label,text = BANK[key]
        if choices[factor]!='skip':
            raise ValueError('Two clauses for one factor')
        choices[factor]=label;clauses.append(text)
    route = ROUTES[recipe['route']].format(o=recipe['o'],d=recipe['d'])
    context = CONTEXTS[recipe['context']]
    ending = TAILS[recipe['tail']]
    join = JOINS[recipe['join']]
    if category=='nonrequest':
        text = ' '.join(x for x in (NOTE_CONTEXTS[recipe['context']],
                NONREQUEST[recipe['nonrequest']].format(o=recipe['o'],d=recipe['d']),NOTE_TAILS[recipe['tail']]) if x)
        # No active or pending semantics are introduced by the neutral factual note.
        return text,dict.fromkeys(FIELDS,'skip')
    if recipe['layout']==0:
        chunks=[route,context,join.join(clauses),ending]
    elif recipe['layout']==1:
        chunks=[context,join.join(clauses),route,ending]
    else:
        chunks=[route,join.join(clauses),context,ending]
    text=' '.join(x for x in chunks if x).strip()
    if category=='partial':
        factor,label,fragment=BANK[recipe['pending']]
        if choices[factor]!='skip':raise ValueError('Pending factor was already requested')
        choices[factor]=label;text+=' '+fragment
    return text,choices


def create_row(rng,category,index):
    n = 1 if category=='single' else int(category[-1]) if category.startswith('compound') else rng.randrange(3) if category=='partial' else 0
    factors=rng.sample(FIELDS,n)
    # Balance semantic choices per selected factor; do not let time's numeric bank dominate.
    atoms=[]
    for factor in factors:
        label=rng.choice(LABELS[factor])
        candidates=CHOICE_BANKS[factor,label]
        if factor=='time':
            candidates=TIME_BANKS[label,'spoken' if rng.random()<0.4 else 'numeric']
        atoms.append(rng.choice(candidates))
    o,d=rng.sample(PLACES,2)
    recipe=dict(o=o,d=d,route=rng.randrange(len(ROUTES)),context=rng.randrange(len(CONTEXTS)),
                tail=rng.randrange(len(TAILS)),join=rng.randrange(len(JOINS)),layout=rng.randrange(3),atoms=atoms)
    if category=='partial':recipe['pending']=rng.choice([f for f in FIELDS if f not in factors])+':pending'
    if category=='nonrequest':recipe['nonrequest']=rng.randrange(len(NONREQUEST))
    text,choices=render(recipe,category)
    masked=dict(recipe,o='출발장소',d='도착장소')
    skeleton=norm(render(masked,category)[0])
    return dict(id=f'train400k-{index:06}',category=category,query=text,choices=choices,recipe=recipe),skeleton


CHOICE_BANKS={}
for key,(factor,label,text) in BANK.items():
    if label!='pending':CHOICE_BANKS.setdefault((factor,label),[]).append(key)
LABELS={f:sorted(label for factor,label in CHOICE_BANKS if factor==f) for f in FIELDS}
TIME_BANKS={(label,mode):[k for k in CHOICE_BANKS['time',label] if (':spoken:' in k)==(mode=='spoken')]
            for label in ('day','night') for mode in ('spoken','numeric')}


def validate_row(row,questions):
    if tuple(questions)!=FIELDS or set(row['choices'])!=set(FIELDS):raise ValueError('Wrong factor schema')
    if any(label not in questions[f]['criteria'] for f,label in row['choices'].items()):raise ValueError('Unknown label')
    text,choices=render(row['recipe'],row['category'])
    if text!=row['query'] or choices!=row['choices']:raise ValueError('Sentence/composition-label mismatch')
    active=sum(value not in ('skip','pending') for value in choices.values())
    pending=sum(value=='pending' for value in choices.values())
    category=row['category']
    if category=='single' and (active!=1 or pending):raise ValueError('Wrong single-condition composition')
    if category.startswith('compound') and (active!=int(category[-1]) or pending):raise ValueError('Wrong compound composition')
    if category in ('neutral','nonrequest') and (active or pending):raise ValueError('Unexpected label in neutral/nonrequest')
    if category=='partial' and (pending!=1 or active>2):raise ValueError('Wrong partial composition')
    if any(term in text for term in ('경사도','교차로')):raise ValueError('Unsupported condition')
    if not 1<=len(text)<=800:raise ValueError('Invalid sentence length')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def generate(out,questions_path,prior_files,spec=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'train400k.jsonl').exists():raise FileExistsError('Preserve existing generated data')
    questions=json.loads(Path(questions_path).read_text(encoding='utf-8-sig'))
    if tuple(questions)!=FIELDS:raise ValueError('The fixed eight conditions must be preserved')
    excluded=set();source={}
    for path in map(Path,prior_files):
        count=0
        with path.open(encoding='utf-8-sig') as stream:
            for line in stream:
                if line.strip():excluded.add(norm(json.loads(line)['query']));count+=1
        source[path.name]=dict(rows=count,sha256=sha(path))
    specification=spec or SPEC
    rng=random.Random(SEED);seen=set();skeletons=Counter();counts={f:Counter() for f in FIELDS}
    categories=Counter();samples=[];attempts=Counter();accepted=0;clause_counts=Counter();lengths=Counter()
    with (out/'train400k.jsonl').open('x',encoding='utf-8',newline='\n') as stream:
        for category,wanted in specification.items():
            for _ in range(wanted):
                while True:
                    attempts[category]+=1
                    if attempts[category]>wanted*200:raise RuntimeError('Insufficient phrasing diversity; do not duplicate rows')
                    row,skeleton=create_row(rng,category,accepted+1)
                    normalized=norm(row['query'])
                    if normalized in excluded or normalized in seen or skeletons[skeleton]>=MAX_MASKED_REPEATS:continue
                    validate_row(row,questions)
                    break
                accepted+=1;seen.add(normalized);skeletons[skeleton]+=1;categories[category]+=1
                for f,label in row['choices'].items():counts[f][label]+=1
                clause_counts.update(row['recipe']['atoms']);lengths[len(row['query'])]+=1
                if categories[category]<=12:samples.append(row)
                stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
                if accepted%20000==0:print('GENERATED',accepted,'/',sum(specification.values()),flush=True)
    audit=dict(schema='safealley-laya400k-composition-v1',sentences=accepted,condition_records=accepted*8,
               train_sha256=sha(out/'train400k.jsonl'),questions_sha256=sha(questions_path),categories=dict(categories),
               per_factor={f:{label:counts[f][label] for label in questions[f]['criteria']} for f in FIELDS},
               normalized_internal_duplicates=0,normalized_prior_overlap=0,excluded_sources=source,
               prior_unique_normalized_queries=len(excluded),unique_place_masked_requests=len(skeletons),
               maximum_repeats_after_masking_places=max(skeletons.values()),clause_variants_used=len(clause_counts),
               generation_attempts=dict(attempts),maximum_characters=max(lengths),seed=SEED,
               label_source='Explicit authored clause composition; validated against saved recipe and fixed choices',
               synthetic=True,human_reviewed=False,teacher_calls=0,paid_api_calls=0,
               semantic_independence_claimed=False,
               limitations=['Unique strings are not independent real user requests.',
                            'No claim that composition checks replace human semantic review.',
                            'Exact normalized overlap is excluded, not semantic paraphrase overlap.',
                            'The existing holdout has already been observed in earlier experiments; not a pristine new test.'])
    (out/'data-audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'samples.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in samples),encoding='utf-8')
    print('NEW_DATA_READY',json.dumps(audit,ensure_ascii=True),flush=True)
    return audit


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--questions',required=True);p.add_argument('--prior',nargs='+',required=True)
    args=p.parse_args();generate(args.out,args.questions,args.prior)
