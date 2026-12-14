"""Correction authority, near-contrast cases, and the saved stage-4 paired replay."""
from datetime import time
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.intent_preview import CARD_ORDER
from app.services import laya_preview_service as service


def body(**choices):
    return {'answers': {f: {'type':'choice', 'choice':choices.get(f,'skip'), 'confidence':.99}
                        for f in CARD_ORDER}}


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    monkeypatch.setattr(service, 'resolve_route_time', lambda clock:
                        SimpleNamespace(is_night=clock < time(6) or clock >= time(20)))
    monkeypatch.setattr(service.httpx, 'post', lambda *a, **kw: pytest.fail('Pure correction must not call a model'))


def correct(query, **native):
    return {c.factor:c for c in service.correct_preview(body(**native),query,policy='model_first')}


def test_new_policy_is_opt_in_and_validated(monkeypatch):
    monkeypatch.delenv('LAYA_PREVIEW_POLICY',raising=False)
    assert Settings().laya_preview_policy == 'legacy'
    assert Settings(laya_preview_policy='model_first').laya_preview_policy == 'model_first'
    with pytest.raises(ValidationError):
        Settings(laya_preview_policy='unknown')
    with pytest.raises(ValueError):
        service.correct_preview(body(),'길을 알려줘',policy='unknown')


@pytest.mark.parametrize('query',[
    '병원도 가까이 있는 길로 안내해 주세요.',
    '도움을 받을 시설이 가까운 길로 가고 싶어요.',
    '응급 도움을 받을 곳이 가까운 길을 골라 주세요.',
    '소방서에서 수봉공원까지 가고 싶어요. 도움을 받을 시설이 가까운 길이면 좋겠어요.',
    '도움을 받을 시설이 가까운 길로 소방서에서 수봉공원까지 안내해 주세요.',
])
def test_unmatched_facility_wording_cannot_become_distance_or_absent(query):
    cards=correct(query,safety='apply')
    assert cards['safety'].judgment=='apply'
    assert cards['distance'].judgment=='skip'


@pytest.mark.parametrize('factor,noun',[('stairs','계단'),('crossing','건널목'),('bridge','육교')])
def test_obstacle_object_exclusion_is_not_preference_cancellation(factor,noun):
    active=correct(f'{noun} 구간은 전부 빼고 길을 찾아 주세요.',**{factor:'avoid'})[factor]
    cancelled=correct(f'{noun} 회피 조건은 빼고 길을 찾아 주세요.',**{factor:'avoid'})[factor]
    assert (active.state,active.judgment)==('applied','avoid')
    assert (cancelled.state,cancelled.judgment)==('not_applied','skip')


@pytest.mark.parametrize('query,factor',[
    ('소방서 앞에서 수봉도서관까지 길을 알려 주세요.','safety'),
    ('경찰서 앞에서 수봉공원까지 걷는 경로를 찾아 주세요.','safety'),
    ('육교 앞에서 주안역까지 가는 길을 안내해 주세요.','bridge'),
])
def test_location_only_arguments_are_not_route_preferences(query,factor):
    assert correct(query,**{factor:'apply'})[factor].judgment=='skip'


def test_active_bridge_reduction_is_not_changed_to_use_preference():
    assert correct('육교를 이용하는 횟수를 줄여서 가고 싶어요.',bridge='minimize')['bridge'].judgment=='minimize'


def test_existing_inverse_lighting_recovery_and_pending_guard_remain_available():
    assert correct('가로등이 적은 곳을 피해서 갈래',streetlight='skip')['streetlight'].judgment=='apply'
    assert correct('가로등이 적은 곳을 피',streetlight='apply')['streetlight'].judgment=='pending'


@pytest.mark.parametrize('query,factor',[
    ('조명 없는 골목은 피해서 갈래.','streetlight'),
    ('가로등이 적은 곳은 피해 가고 싶어.','streetlight'),
    ('CCTV 없는 구간은 피해서 가고 싶어요.','cctv'),
    ('안전시설이 없는 곳은 피해서 가고 싶어요.','safety'),
])
def test_inverse_attribute_is_the_avoided_object_not_a_cancelled_preference(query,factor):
    assert correct(query,**{factor:'apply'})[factor].judgment=='apply'
    assert correct(query,**{factor:'skip'})[factor].judgment=='apply'


@pytest.mark.parametrize('query',[
    '안전시설과의 거리가 가까웠으면 좋겠어.',
    '경찰서와의 거리가 가까운 길로 가고 싶어.',
])
def test_facility_relation_can_still_reject_a_native_distance_false_positive(query):
    cards=correct(query,distance='apply',safety='apply')
    assert cards['distance'].judgment=='skip' and cards['safety'].judgment=='apply'


def test_explicit_trip_distance_is_not_suppressed_by_a_separate_facility_relation():
    cards=correct('안전시설과의 거리가 가까우면서 이동 거리가 짧은 길로 갈래.',distance='apply',safety='apply')
    assert cards['distance'].judgment=='apply' and cards['safety'].judgment=='apply'


def test_unfinished_distance_is_not_erased_by_a_facility_clause():
    cards=correct('안전시설 가까운 길로 가고 거리는',safety='apply',distance='pending')
    assert cards['safety'].judgment=='apply'
    assert (cards['distance'].state,cards['distance'].judgment)==('analyzing','pending')


def test_completed_condition_can_still_recover_a_pending_model_answer():
    assert correct('계단을 피하고 CCTV는',stairs='pending',cctv='pending')['stairs'].judgment=='avoid'
    assert correct('계단을 피하고 CCTV는',stairs='pending',cctv='pending')['cctv'].judgment=='pending'


@pytest.mark.parametrize('query',[
    '횡단보도를 이용해서 갈래.',
    '계단을 이용해서 가고 싶어요.',
])
def test_unrepresentable_use_request_does_not_become_reduction(query):
    factor='stairs' if '계단' in query else 'crossing'
    assert correct(query,**{factor:'minimize'})[factor].judgment=='skip'


def test_use_guard_preserves_a_separate_reduction_or_negative_use_request():
    assert correct('횡단보도를 이용해서 가되 건너는 횟수는 줄여 주세요.',crossing='minimize')['crossing'].judgment=='minimize'
    assert correct('횡단보도를 이용하지 않는 길로 안내해줘.',crossing='avoid')['crossing'].judgment=='avoid'


@pytest.mark.parametrize('query,wanted',[
    ('오후 10시에 출발할 거예요.','night'),
    ('오전 10시에 출발할 거예요.','day'),
    ('오후','pending'),
])
def test_clock_authority_is_preserved(query,wanted):
    assert correct(query,time='day' if wanted=='night' else 'night')['time'].judgment==wanted


def test_explanation_is_rejected_without_suppressing_navigation():
    assert all(c.judgment=='skip' for c in correct('가로등이 어떤 시설인지 설명해 주세요.',streetlight='apply').values())
    assert correct('가로등 많은 길로 안내해 주세요. 가로등의 뜻도 설명해 주세요.',streetlight='apply')['streetlight'].judgment=='apply'


def test_saved_stage4_cases_preserve_every_previous_fix_and_native_correct_choice():
    path=Path(__file__).with_name('fixtures')/'laya4_policy_existing200.json'
    if not path.is_file():
        import pytest
        pytest.skip("Private evaluation corpus is excluded from the public release")
    cases=json.loads(path.read_text(encoding='utf-8'))
    assert len(cases)==200
    for case in cases:
        native={f:a['choice'] for f,a in case['body']['answers'].items()}
        legacy={c.factor:c.judgment for c in service.correct_preview(case['body'],case['query'],policy='legacy')}
        improved={c.factor:c.judgment for c in service.correct_preview(case['body'],case['query'],policy='model_first')}
        assert legacy==case['legacy'],case['id']
        assert improved==case['expected'],case['id']
        for f,wanted in case['expected'].items():
            if native[f]!=wanted and legacy[f]==wanted:
                assert improved[f]==wanted,(case['id'],f,'lost correction')
