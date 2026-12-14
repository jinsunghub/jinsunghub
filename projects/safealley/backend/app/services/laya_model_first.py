"""Opt-in correction authority for stronger Laya checkpoints.

An unmatched phrase is uncertainty, not evidence that a request is absent.
Keep native choices unless a scoped exclusion, unfinished input, explicit clock,
non-navigation explanation, or location-only argument establishes a correction.
Legacy positive recoveries need independent, factor-local evidence.
No inference, calibration, training, or network calls are made here.
"""
import re

from app.schemas.intent_preview import ConditionCard
from app.services.distance_preference import short_distance_choice, _FACILITY_RELATION, _SHORT
from app.services.incomplete_conditions import (
    _CANCEL_CUE, _HELP_FACILITY, _INVERSE_CUES, _PREVIEW_METRICS, _POSITIVE_CUES, _preview_scope,
    incomplete_condition_factors, preview_factor_evidence,
)
from app.services.laya_clause_candidate_v2 import _EXPLANATION, _MOVEMENT, _NOUNS
from app.services.laya_clause_candidate_v3 import _COORDINATED, _DESIRABLE, _NEGATIVE_TAIL
from app.services.laya_clause_candidate_v4 import refine_clause_cards_v4
from app.services.laya_clause_candidate_v5 import refine_clause_cards_v5
from app.services.laya_clause_candidate_v5 import _NEGATIVE, _PARTIAL, _POSITIVE
from app.services.laya_clause_candidate_v6 import refine_clause_cards_v6
from app.services.laya_departure_clock import explicit_departure_clock

_OBSTACLES = {'stairs', 'crossing', 'bridge'}
_PREFERENCE_OBJECT = re.compile(r'조건|요청|선호|회피|우선')
_PLACE_FACTORS = {f: re.compile(p, re.I) for f, p in _NOUNS.items()}
_PLACE_FACTORS['safety'] = re.compile(r'안전\s*시설|도움\s*시설|' + _HELP_FACILITY)
_LOCATION_ARGUMENTS = re.compile(
    r'^\s*(?P<origin>[^.!?\n]{1,64}?)(?:에서|부터)\s*'
    r'(?P<destination>[^.!?\n]{1,64}?)(?:까지)\s*(?P<tail>[^.!?\n]*)[.!?]?\s*$'
)
# This recognizes route-only boilerplate, not arbitrary text after a place name.
# A separate preference clause or an unknown modifier therefore causes abstention.
_ROUTE_ONLY_TAIL = re.compile(
    r'(?:(?:걸어(?:서)?|걷는|가는|보행)\s*)?'
    r'(?:(?:길|경로)(?:을|를)?\s*)?(?:좀\s*)?'
    r'(?:안내(?:해)?|알려|찾아|보여)\s*(?:줘|주세요|주실래요|줄래요)'
    r'|(?:(?:걸어(?:서)?|도보로)\s*)?'
    r'(?:가고\s*싶(?:어요|어)|가려고\s*(?:해요|합니다)|갈래(?:요)?|갈\s*거예요)'
)
_USE = re.compile(r'^\s*(?:을|를|은|는|도)?\s*(?:이용|사용|활용|건너서)')
_VERBAL_NEGATION = re.compile(r'지\s*않|지\s*말|안\s*(?:이용|사용|활용|건너)')
_AVOID_ACTION = re.compile(r'피(?:하|해|할)|회피|싫')


def _replace(card, choice, reason):
    applied = choice not in {'skip', 'pending'}
    return ConditionCard(
        factor=card.factor,
        state='applied' if applied else 'analyzing' if choice == 'pending' else 'not_applied',
        judgment=choice, confidence=None,
        direction=(choice if choice in {'avoid', 'minimize'} else
                   'minimize' if card.factor == 'distance' else 'maximize') if applied else None,
        reason=reason,
    )


def _route_only_place_factors(query):
    match = _LOCATION_ARGUMENTS.fullmatch(query.strip())
    if match is None or _ROUTE_ONLY_TAIL.fullmatch(match['tail'].strip()) is None:
        return set()
    arguments = match['origin'] + ' ' + match['destination']
    # Do not swallow a preference preceding the route's origin into a place slot.
    if _MOVEMENT.search(arguments) or re.search(r'길|경로', arguments):
        return set()
    return {factor for factor, pattern in _PLACE_FACTORS.items() if pattern.search(arguments)}


def _explicit_rejection(query, factor):
    evidence, _ = preview_factor_evidence(query, factor)
    if evidence != 'negative':
        return False
    scope = _preview_scope(query, factor)
    if scope is None:
        return False
    after = scope[1]
    if _inverse_attribute_action(query, factor) in {'apply', 'pending', 'keep'}:
        return False
    cancellations = list(_CANCEL_CUE.finditer(after))
    # Removing an obstacle from the path is not removing its avoidance preference.
    if (factor in _OBSTACLES and cancellations
            and all(m.group().strip() == '빼고' for m in cancellations)
            and not _PREFERENCE_OBJECT.search(after[:cancellations[-1].start()])):
        return False
    return True


def _facility_owned_distance(query):
    matches = list(_SHORT.finditer(query))
    return bool(matches) and all(_FACILITY_RELATION.search(
        query[max(0, match.start()-24):match.start()]) for match in matches)


def _inverse_attribute_action(query, factor):
    """Bind rejection to an undesirable attribute, not to the preferred card.

    Reuse the existing attribute/action vocabulary independently of the noun
    between them. Unknown completions abstain rather than rejecting the model.
    """
    if factor not in {'safety', 'streetlight', 'cctv'}:
        return None
    scope = _preview_scope(query, factor)
    if scope is None:
        return None
    after = scope[1]
    inverse = _INVERSE_CUES[factor].search(after)
    if inverse is None or inverse.group().startswith('피하'):
        return None
    action = _AVOID_ACTION.search(after, inverse.end())
    if action is None:
        return None
    tail = after[action.start():].strip()
    if _NEGATIVE.match(tail) or _CANCEL_CUE.search(tail):
        return 'skip'
    if _PARTIAL.fullmatch(tail):
        return 'pending'
    if (_POSITIVE.match(tail) or _MOVEMENT.search(tail)
            or re.match(r'싫(?:어|어요|습니다)',tail)):
        return 'apply'
    return 'keep'


def _coordinated_rejections(query):
    rejected = set()
    for match in _COORDINATED.finditer(query):
        if not _NEGATIVE_TAIL.search(query[match.end():]):
            continue
        for factor, pattern in _DESIRABLE.items():
            if not re.search(pattern, match['nouns'], re.I):
                continue
            noun = {'distance':'최단거리', 'safety':'안전시설',
                    'streetlight':'가로등', 'cctv':'CCTV'}[factor]
            projected = query[:match.start()] + noun + '은 ' + query[match.end():]
            if preview_factor_evidence(projected, factor)[0] == 'negative':
                rejected.add(factor)
    return rejected


def _unsupported_use(query, factor):
    # These cards have avoidance/reduction choices, but no use-preference choice.
    if factor not in {'stairs', 'crossing'}:
        return False
    scope = _preview_scope(query, factor)
    if scope is None:
        return False
    after = scope[1]
    return bool(_USE.match(after) and not _POSITIVE_CUES[factor].search(after)
                and not _VERBAL_NEGATION.search(after))


def _can_recover(query, factor, candidate):
    if candidate.state != 'applied':
        return False
    evidence, choice = preview_factor_evidence(query, factor)
    if factor == 'distance':
        # Facility proximity alone cannot acquire trip-distance authority.
        return (short_distance_choice(query) == 'apply'
                and (evidence == 'positive' or re.search(_NOUNS['distance'], query) is not None))
    return evidence == 'positive' and candidate.judgment == choice


def _polarity_corrections(query, native_cards):
    # Collect the existing narrow inverse-attribute rules as explicit proposals.
    # Starting from neutral cards distinguishes an actual rule match from a
    # function that simply passes through a native prediction.
    neutral = [_replace(c, 'skip', '') for c in native_cards]
    proposed = refine_clause_cards_v4({}, query, neutral)
    proposed = refine_clause_cards_v5({}, query, proposed)
    proposed = refine_clause_cards_v6({}, query, proposed)
    result = {c.factor:c for c in proposed if c.state in {'applied', 'analyzing'}}
    for card in native_cards:
        choice = _inverse_attribute_action(query, card.factor)
        if choice in {'apply', 'pending', 'skip'}:
            result[card.factor] = _replace(card,choice,'속성에 대한 회피·허용과 조건 자체의 취소를 구분했습니다.')
    return result


def model_first_cards(query, native_cards, legacy_cards):
    if _EXPLANATION.search(query) and not _MOVEMENT.search(query):
        return [_replace(c, 'skip', '이동 요청이 아닌 설명 질문입니다.') for c in native_cards]
    suggestions = {c.factor: c for c in legacy_cards}
    unfinished = incomplete_condition_factors(query)
    places = _route_only_place_factors(query)
    shared_rejections = _coordinated_rejections(query)
    polarity = _polarity_corrections(query, native_cards)
    clock_status, _ = explicit_departure_clock(query)
    result = []
    for card in native_cards:
        factor = card.factor
        if factor == 'time' and clock_status != 'absent':
            result.append(suggestions[factor])  # Already normalized by the shared departure-time policy.
        elif (_PREVIEW_METRICS.get(factor) in unfinished
              or preview_factor_evidence(query, factor)[0] == 'incomplete'):
            result.append(_replace(card, 'pending', '해당 조건의 방향 입력이 아직 끝나지 않았습니다.'))
        elif factor in polarity:
            result.append(card if card.judgment == polarity[factor].judgment else polarity[factor])
        elif factor == 'distance' and _facility_owned_distance(query):
            result.append(_replace(card, 'skip', '시설까지의 거리를 전체 이동거리 선호와 구분했습니다.'))
        elif factor in shared_rejections or _explicit_rejection(query, factor):
            result.append(_replace(card, 'skip', '해당 조건에 명시적으로 연결된 제외·허용 요청입니다.'))
        elif factor in places:
            result.append(_replace(card, 'skip', '별도 조건 없이 출발지·목적지로만 사용된 시설명입니다.'))
        elif _unsupported_use(query, factor):
            result.append(_replace(card, 'skip', '이용 선호를 회피·줄이기 조건으로 바꾸지 않습니다.'))
        elif card.state in {'not_applied', 'analyzing'} and _can_recover(query, factor, suggestions[factor]):
            result.append(suggestions[factor])
        else:
            # In particular, absent lexical evidence cannot suppress a native positive,
            # and a weak recovery cannot change an already active direction.
            result.append(card)
    return result
