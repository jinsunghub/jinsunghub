"""Same query-major/factor-major records, without 1.6M materialized dicts."""
from array import array
from collections import Counter
import json
from pathlib import Path


class CompactItems:
    def __init__(self, prototypes, factors):
        self.prototypes = prototypes
        self.factors = factors
        self.tokens = array('I')
        self.offsets = array('Q', [0])
        self.template_ids = array('H')
        self.longest_row = 0
        self.longest_state = -1

    def __len__(self):
        return len(self.template_ids)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = index // self.factors
        start, end = self.offsets[row], self.offsets[row + 1]
        return dict(self.prototypes[self.template_ids[index]], state_ids=self.tokens[start:end].tolist())

    def longest_item(self):
        return self[self.longest_row * self.factors]

    def storage_bytes(self):
        return sum(len(v) * v.itemsize for v in (self.tokens, self.offsets, self.template_ids))


def make_compact_items(tr, tok, path, questions, count):
    prototypes = []
    template_ids = {}
    heads = {}
    for factor, question in questions.items():
        q = tr.to_internal(factor, question)
        head_ids, _, _ = tr.build_head(tok, q, 768)
        heads[factor] = len(head_ids)
        for choice in question['criteria']:
            target = tr.target_from_expected(q, choice)
            item, reason = tr.make_item(tok, q, target, [], 768, 1024)
            if reason:
                raise RuntimeError('Invalid fixed question: ' + str(reason))
            template_ids[factor, choice] = len(prototypes)
            prototypes.append(item)
    if len(prototypes) >= 65536:
        raise RuntimeError('Too many fixed prototypes')
    items = CompactItems(prototypes, len(questions))
    seen = set()
    counts = {f: Counter() for f in questions}
    maximum = 0
    rows = 0
    with Path(path).open(encoding='utf-8') as stream:
        for rows, row in enumerate(map(json.loads, stream), 1):
            if set(row['choices']) != set(questions) or row['id'] in seen:
                raise RuntimeError('Invalid labels or duplicate training ID')
            seen.add(row['id'])
            ids = tr.encode_state(tok, row['query'], 1024)
            if not ids or len(ids) + max(heads.values()) > 1024:
                raise RuntimeError('Input would be truncated')
            maximum = max(maximum, len(ids) + max(heads.values()))
            if len(ids) > items.longest_state:
                items.longest_state = len(ids)
                items.longest_row = rows - 1
            items.tokens.extend(ids)
            items.offsets.append(len(items.tokens))
            for factor in questions:
                choice = row['choices'][factor]
                items.template_ids.append(template_ids[factor, choice])
                counts[factor][choice] += 1
            if rows % 10000 == 0:
                print('PREPARE_COMPACT_ITEMS', Path(path).name, rows, '/', count, flush=True)
    if rows != count or len(items) != count * len(questions):
        raise RuntimeError('Wrong input/record count')
    audit = dict(sentences=rows, condition_records=len(items), max_sequence_tokens=maximum,
                 per_factor={f: dict(v) for f, v in counts.items()})
    print('COMPACT_INPUT_READY', json.dumps(dict(records=len(items), storage_mib=items.storage_bytes()/1024**2)), flush=True)
    return items, audit
