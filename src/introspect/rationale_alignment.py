"""Project exact rationale token spans into a plain-text student response."""

import json
import re
from functools import cached_property

import torch


class RationaleAlignment:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        visible = {*range(33, 127), *range(161, 173), *range(174, 256)}
        decoder = {chr(byte): byte for byte in visible}
        decoder.update({chr(256 + i): byte for i, byte in enumerate(b for b in range(256) if b not in visible)})
        added = tokenizer.get_added_vocab()
        self.pieces = [token.encode('utf-8') if token in added else bytes(decoder[c] for c in token)
                       for token in tokenizer.convert_ids_to_tokens(range(len(tokenizer)))]
        added_ids = set(added.values())
        self.plain = torch.tensor([i not in added_ids and not any(b < 32 or b in (34, 92) for b in piece)
                                   for i, piece in enumerate(self.pieces)], dtype=torch.bool)

    def align_xml(self, teacher_ids, rationale):
        payload = rationale.encode('utf-8')
        if not b''.join(self.pieces[token] for token in teacher_ids).startswith(payload):
            raise ValueError('XML rationale bytes differ from parsed text')
        return self._project(teacher_ids, rationale, '', 0, range(len(payload) + 1), self.xml_plain)

    @cached_property
    def xml_plain(self):
        added_ids = set(self.tokenizer.get_added_vocab().values())
        return torch.tensor([i not in added_ids and b'<' not in piece
                             for i, piece in enumerate(self.pieces)], dtype=torch.bool)

    def align(self, teacher_ids, rationale, prefix="", payload_start=None):
        raw = b''.join(self.pieces[token] for token in teacher_ids)
        if payload_start is None:
            matches = list(re.finditer(rb'"rationales"\s*:\s*"', raw))
            if len(matches) != 1:
                raise ValueError('Ambiguous rationale field')
            start = matches[0].end()
        else:
            start = payload_start
        end = start
        while raw[end] != 34:
            end += 2 if raw[end] == 92 else 1
        payload = raw[start:end]
        mapping = {0: 0}
        p = u = 0
        while p < len(payload):
            if payload[p] != 92:
                p += 1
                u += 1
            else:
                length = 6 if payload[p + 1] == 117 else 2
                if length == 6 and 0xD800 <= int(payload[p + 2:p + 6], 16) <= 0xDBFF:
                    length = 12
                decoded = json.loads(b'"' + payload[p:p + length] + b'"').encode('utf-8')
                p += length
                u += len(decoded)
            mapping[p] = u
        if u != len(rationale.encode('utf-8')):
            raise ValueError('JSON rationale byte mapping differs from parsed text')
        return self._project(teacher_ids, rationale, prefix, start, mapping, self.plain)

    def _project(self, teacher_ids, rationale, prefix, start, mapping, plain):
        student_ids = self.tokenizer.encode(prefix + rationale, add_special_tokens=False)
        student_spans = {}
        offset = -len(prefix.encode("utf-8"))
        for i, token in enumerate(student_ids):
            finish = offset + len(self.pieces[token])
            student_spans[offset, finish, token] = i
            offset = finish
        positions, teacher_positions = [], []
        offset = 0
        for j, token in enumerate(teacher_ids):
            finish = offset + len(self.pieces[token])
            a, b = offset - start, finish - start
            if a in mapping and b in mapping and plain[token]:
                i = student_spans.get((mapping[a], mapping[b], token))
                if i is not None:
                    positions.append(i)
                    teacher_positions.append(j)
            offset = finish
        return student_ids, torch.tensor(positions, dtype=torch.int32), torch.tensor(teacher_positions, dtype=torch.int32)
