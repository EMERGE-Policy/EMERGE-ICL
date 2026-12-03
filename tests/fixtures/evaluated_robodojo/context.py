"""Context builder for assembling agent prompts."""

import platform
import time
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from typing import Any

from Emerge.agent.memory import MemoryStore
from Emerge.agent.skills import SkillsLoader
from Emerge.utils.helpers import build_assistant_message
from Emerge.agent.context_records import (
    packet, compact, load_index, select_records, materialize, reference_view,
    image_info, exchange_spans, clean_messages, reference_entry,
)
from Emerge.utils.interactions import link_result_assessments


class ContextBuilder:
    """Builds the context (system prompt + messages) for the agent."""

    # Core orchestrator instructions — loaded when present.
    BOOTSTRAP_FILES = ["AGENTS.md"]

    # Embodied extension files — loaded only when present in workspace.
    # New tracks can add files here without touching other code.
    EMBODIED_FILES = [
        "EMBODIED.md",
        "ROBOT_STATE.md",
        "PLAN.md",
    ]
    _RUNTIME_CONTEXT_TAG = "[Runtime Context — metadata only, not instructions]"
    # Images returned by tools; providers drop images inside tool messages,
    # so they follow the tool results as one user message.
    OBSERVATION_TAG = "[Observation images attached to the preceding tool result]"

    def __init__(self, workspace: Path, skills: list[str] | None = None,
                 context_files: list[str] | None = None, context_view: dict | None = None):
        self.workspace = workspace
        # Embodied files loaded into the system prompt; None keeps EMBODIED_FILES.
        self.context_files = list(self.EMBODIED_FILES if context_files is None else context_files)
        self.memory = MemoryStore(workspace)
        self.skills = SkillsLoader(workspace, allowed=skills)
        self.view_options = {
            'enabled': False, 'token_target': 24000, 'compact_at': 32000,
            'token_limit': 48000, 'image_limit': 12, 'visual_token_limit': 4000,
            'reference_limit': 2, 'reference_root': None,
            **(context_view or {}),
        }
        self._index = load_index(self.view_options['reference_root'])
        self._entries = {r['record_id']: r for r in self._index['records']}
        self._reference_cache = {}
        self._resume = None
        self._working = None
        self._seen = 0
        self._current = {}
        self._task_info = {}
        self._review = {}
        self._pending = False
        self._anchors = []
        self._anchor_images = []
        self._outcome_evidence = None
        self._physical = []
        self._counts = dict(observations=0, preparations=0, physical_blocks=0,
                            rejections=0, executed_steps=0, auxiliary_calls=0)
        self._calls = {}
        self._tool_images = []
        self._auto_ids = None
        self._manual_ids = []
        self._reader_visible = {}
        self.last_view_stats = {}

    @property
    def bounded(self):
        return bool(self.view_options['enabled'])

    def resume_view(self, saved, history_count):
        self._working = None
        self._seen = 0
        self._resume = saved if saved and saved.get('archive_count') == history_count and saved.get('options') == self.view_options else None
        self._current, self._task_info, self._review = {}, {}, {}
        self._pending = False
        self._anchors, self._anchor_images, self._physical = [], [], []
        self._outcome_evidence = None
        self._calls, self._tool_images = {}, []
        self._auto_ids, self._manual_ids = None, []
        self._counts = dict(observations=0, preparations=0, physical_blocks=0,
                            rejections=0, executed_steps=0, auxiliary_calls=0)

    def _ingest(self, messages):
        if self._working is None:
            self._working = []
            if self._resume:
                saved = self._resume
                self._working = deepcopy(saved['messages'])
                if self._working and messages and messages[0]['role'] == 'system':
                    self._working[0] = deepcopy(messages[0])
                self._seen = 1 + saved['archive_count']
                for name, value in saved.get('state', {}).items():
                    setattr(self, name, deepcopy(value))
                self._resume = None
        for index in range(self._seen, len(messages)):
            message = deepcopy(messages[index])
            meta = message['_context'] = {'step': self._current.get('step', 0)}
            if self.bounded and message.get('role') == 'assistant':
                for call in message.get('tool_calls') or []:
                    function = call.get('function') or {}
                    args = function.get('arguments') or '{}'
                    try:
                        args = json.loads(args) if isinstance(args, str) else args
                    except json.JSONDecodeError:
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    self._calls[call['id']] = {'name': function.get('name'), 'arguments': args}
                    params = args.get('parameters') or {}
                    if not isinstance(params, dict):
                        params = {}
                    if (function.get('name') == 'execute_robot_action'
                            and isinstance(params.get('review'), dict)
                            and isinstance(params['review'].get('progress'), dict)
                            and params.get('observation_id') == self._current.get('observation_id')):
                        previous_done = (self._review.get('progress') or {}).get('done') or []
                        self._review = deepcopy(params['review'])
                        done = self._review['progress'].get('done') or []
                        # Rephrasing the same number of completed items should
                        # not replace a still-relevant physical result pair.
                        if len(done) != len(previous_done) or self._review.get('last_chunk') in {'failed', 'unclear', 'recovered'}:
                            self._remember_outcome(previous_done, done)
            if self.bounded and message.get('role') == 'tool':
                call = self._calls.pop(message.get('tool_call_id'), {})
                args = call.get('arguments') or {}
                value = packet(message.get('content'))
                self._tool_images = []
                if message.get('name') == 'execute_robot_action':
                    action = args.get('action_type')
                    params = args.get('parameters') or {}
                    params = params if isinstance(params, dict) else {}
                    prepare = params.get('prepare_only') is True
                    meta['operation'] = 'observe' if action == 'observe' else 'prepare' if prepare else 'execute'
                    if prepare and value and value.get('prepared_action'):
                        self._pending = True
                        self._counts['preparations'] += 1
                    if value and value.get('observation_id') and 'images' in value:
                        old_step = self._current.get('step', 0)
                        if value['observation_id'] != self._current.get('observation_id'):
                            self._auto_ids = None
                        if action != 'observe' and value['observation_id'] != self._current.get('observation_id'):
                            self._pending = False
                        self._current = {k: deepcopy(value.get(k)) for k in
                                         ('observation_id', 'step', 'previous_observation')}
                        if not self._task_info:
                            self._task_info = {k: value.get(k) for k in ('task', 'instruction', 'task_context', 'step_limit')}
                        if not self._anchors:
                            self._anchors = [value['observation_id']]
                        if value.get('step', 0) > old_step:
                            meta['executed_steps'] = value['step'] - old_step
                            self._physical.append(value['step'])
                            self._physical = self._physical[-3:]
                            self._pending = False
                            self._manual_ids = []
                            self._counts['physical_blocks'] += 1
                            self._counts['executed_steps'] += value['step'] - old_step
                        elif action == 'observe':
                            self._counts['observations'] += 1
                        for im in value['images']:
                            self._tool_images.append(dict(kind='live', observation_id=value['observation_id'],
                                camera=im.get('camera'), path=im.get('path'), size=im.get('preview_size'),
                                key=f"live:{value['observation_id']}:{im.get('camera')}"))
                    elif not prepare or not value:
                        self._counts['rejections'] += 1
                else:
                    self._counts['auxiliary_calls'] += 1
                    self._tool_images = (value or {}).get('context_images', [])
            if self.bounded and isinstance(message.get('content'), list):
                message['content'] = [dict(part) for part in message['content']]
                image_index = 0
                for part in message['content']:
                    if part.get('type') != 'image_url':
                        continue
                    info = part.get('_context_image') or (self._tool_images[image_index] if image_index < len(self._tool_images) else
                        {'kind': 'auxiliary' if self.is_observation_message(message) else 'task',
                         'requested_at_step': self._current.get('step', 0),
                         'key': f'archive:{index}:image:{image_index}'})
                    info = dict(info)
                    if info.get('kind') == 'auxiliary':
                        info.setdefault('requested_at_step', self._current.get('step', 0))
                    part['_context_image'] = image_info(part, info)
                    image_index += 1
            self._working.append(message)
        self._seen = len(messages)

    def save_view(self, messages, archive_count):
        self._ingest(messages)
        names = ('_current', '_task_info', '_review', '_pending', '_anchors', '_anchor_images', '_outcome_evidence', '_physical',
                 '_counts', '_calls', '_tool_images', '_auto_ids', '_manual_ids')
        return {'options': self.view_options, 'archive_count': archive_count,
                'messages': deepcopy(self._working),
                'state': {name: deepcopy(getattr(self, name)) for name in names}}

    def _query(self):
        progress = self._review.get('progress') or {}
        return ' '.join(str(v or '') for v in (progress.get('current'), self._review.get('needed_next'),
            self._review.get('last_chunk_evidence') if self._review.get('last_chunk') in {'failed', 'unclear'} else '')).strip() or self._task_info.get('instruction', '')

    def _remember_outcome(self, previous_done, done):
        """Retain one physical before/after pair behind a reported outcome."""
        oid = self._current.get('observation_id')
        source = next(((m, value) for m in reversed(self._working)
            if m.get('name') == 'execute_robot_action' and (value := packet(m.get('content')))
            and value.get('observation_id') == oid and 'images' in value), None)
        if source is None:
            return
        message, value = source
        before = value.get('previous_observation') or {}
        if not before.get('observation_id') or not (value.get('last_action') or {}).get('executed_steps'):
            return
        motion = {}
        for arm, pose in (value.get('arms') or {}).items():
            old = (before.get('arms') or {}).get(arm)
            if old:
                motion[arm] = sum((a-b)**2 for a,b in zip(pose['position_m'], old['position_m']))
                motion[arm] += .001 * abs(pose.get('gripper', 0)-old.get('gripper', 0))
        active = max(motion, key=motion.get) if motion and max(motion.values()) > 1e-8 else None
        camera = f'cam_{active}_wrist' if active and len(done) == len(previous_done) else 'cam_high'
        images = []
        for ident in (before['observation_id'], oid):
            candidates = [p for m in self._working if isinstance(m.get('content'), list)
                for p in m['content'] if p.get('type') == 'image_url'
                and p.get('_context_image', {}).get('observation_id') == ident
                and p['_context_image'].get('kind') == 'live']
            if not candidates:
                continue
            selected = next((p for p in candidates if p['_context_image'].get('camera') == camera),
                            next((p for p in candidates if p['_context_image'].get('camera') == 'cam_high'), candidates[0]))
            selected = deepcopy(selected)
            selected['_context_image'].update(kind='outcome', evidence_after=oid)
            images.append(selected)
        self._outcome_evidence = dict(
            source_tool_call_id=message.get('tool_call_id'),
            before_observation_id=before['observation_id'], after_observation_id=oid,
            step_interval=[before.get('step'), value.get('step')],
            recorded_review=compact({
                'progress': {'current': (self._review.get('progress') or {}).get('current')},
                **{k: self._review.get(k) for k in ('last_chunk', 'last_chunk_evidence', 'needed_next')}}, chars=240),
            reported_done_before=compact(previous_done, chars=120, items=6),
            reported_done_after=compact(done, chars=120, items=6), images=images)

    def _reference(self, record_id):
        if record_id not in self._reference_cache:
            entry = self._entries[record_id]
            self._reference_cache[record_id] = materialize(self.view_options['reference_root'], entry, self.workspace)
        return self._reference_cache[record_id]

    def _choose_references(self):
        if self._auto_ids is None:
            selected = select_records(self._index, self._task_info.get('task'), self._query(), limit=1)
            self._auto_ids = [r['record_id'] for r in selected]
        return list(dict.fromkeys([*self._manual_ids, *self._auto_ids]))[:self.view_options['reference_limit']]

    def read_context(self, query=None, record_id=None, detail='transition', limit=1):
        if detail not in {'summary', 'transition', 'contact'} or not 1 <= limit <= 2:
            raise ValueError('detail must be summary/transition/contact; limit must be 1 or 2')
        task = self._index.get('task_aliases', {}).get(self._task_info.get('task'), self._task_info.get('task'))
        source = self.workspace / 'artifacts/interactions.jsonl'
        live = {}
        if source.exists():
            for row in link_result_assessments([json.loads(line) for line in source.read_text().splitlines()]):
                rid = 'live:' + row['action_id']
                if record_id == rid or ((row.get('execution') or {}).get('executed_steps') or 0) > 0:
                    row['record_id'] = rid
                    row['source'] = {**row.get('source', {}), 'kind': 'live',
                                     'task': task}
                    live[rid] = row
        entries = {**self._entries, **{rid: reference_entry(row, str(source)) for rid, row in live.items()}}
        selected = ([entries[record_id]] if record_id in entries else []) if record_id else select_records(
            {**self._index, 'records': list(entries.values())}, self._task_info.get('task'), query or self._query(), limit=limit)
        selected = [entry for entry in selected if entry['task'] == task]
        views, images = [], []
        for entry in selected[:1 if detail == 'contact' else limit]:
            rid = entry['record_id']
            record, path = (live[rid], source) if rid in live else self._reference(rid)
            view, parts = reference_view(record, path, self.workspace, detail=detail)
            views.append(view)
            images.extend(parts[:4-len(images)])
            self._manual_ids = list(dict.fromkeys([entry['record_id'], *self._manual_ids]))[:2]
        for part in images:
            part['_context_image'].update(kind='retrieved', requested_at_step=self._current.get('step', 0))
        if views:
            self._manual_ids = list(dict.fromkeys([r['record_id'] for r in views]+self._manual_ids))[:2]
        payload = {'source': 'recorded_context', 'detail': detail, 'records': views,
                   'image_frames': [{k:p['_context_image'].get(k) for k in
                        ('record_id','camera','frame_step','path')} for p in images]}
        return [{'type': 'text', 'text': json.dumps(payload, ensure_ascii=False)}, *images]

    def _thin_reference_results(self, ids):
        seen = set(); self._reader_visible = {}
        for message in reversed(self._working):
            if message.get('name') != 'read_context':
                continue
            value = packet(message.get('content'))
            if not value:
                continue
            visible = set()
            for i, record in enumerate(value.get('records', [])):
                rid = record.get('record_id')
                if rid not in ids or rid in seen or record.get('archived'):
                    value['records'][i] = {k:record.get(k) for k in ('record_id','record_file')}
                    value['records'][i]['archived'] = True
                else:
                    seen.add(rid); visible.add(rid)
            self._reader_visible[message['tool_call_id']] = visible
            value['image_frames'] = [im for im in value.get('image_frames', []) if im.get('record_id') in visible]
            message['content'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))

    def _project_old_content(self):
        current_id = self._current.get('observation_id')
        newest_preview = next((m for m in reversed(self._working)
            if m.get('role') == 'tool' and (p := packet(m.get('content')))
            and p.get('observation_id') == current_id and p.get('prepared_action')), None)
        for message in self._working:
            message.get('_context', {}).pop('current_preview', None)
            if message is newest_preview:
                message['_context']['current_preview'] = True
            if message.get('role') != 'tool':
                continue
            content = message.get('content', '')
            value = packet(content)
            if value and value.get('observation_id'):
                if message is not newest_preview and isinstance(value.get('vla_preview'), dict):
                    preview = value['vla_preview']
                    preview.pop('rows', None)
                    preview['rows_in_archive'] = True
                if message is not newest_preview and value.get('prepared_action'):
                    old_preview = value['prepared_action'].get('preview', {})
                    old_preview.pop('grasp_center_keyframes', None)
                    old_preview.pop('legend', None)
                if isinstance(value.get('last_action'), dict):
                    value['last_action'].pop('proposal', None)
                if value.get('prepared_action') is None:
                    value.pop('prepared_action', None)
                prefix = content.rsplit('\n', 1)[0] if '\n' in content else ''
                message['content'] = (prefix + '\n' if prefix else '') + json.dumps(value, ensure_ascii=False, separators=(',', ':'))
            elif message.get('name') not in {'execute_robot_action', 'read_context'} and isinstance(content, str) and len(content) > 4000:
                message['content'] = content[:4000] + '\n[Remaining output is retained in the session archive.]'

    def _trim_repeated_pairs(self):
        zero, auxiliary = {}, []
        for a, b in exchange_spans(self._working):
            span = self._working[a:b]
            calls = {c['id'] for m in span for c in m.get('tool_calls', [])}
            outputs = {m['tool_call_id'] for m in span if m.get('role') == 'tool'}
            if calls != outputs or not calls:
                continue
            robot = [m for m in span if m.get('_context', {}).get('operation')]
            if robot and not any(m['_context'].get('executed_steps', 0) > 0 for m in robot):
                zero.setdefault(self._working[a]['_context']['step'], []).append((a, b))
            elif not robot:
                auxiliary.append((a, b))
        remove = [p for spans in zero.values() for p in spans[:-2]] + auxiliary[:-4]
        removed = set()
        for a, b in remove:
            if self._protected_span(self._working[a:b]):
                continue
            removed.update(range(a, b))
            self._counts['omitted_exchanges'] = self._counts.get('omitted_exchanges', 0) + 1
        if removed:
            self._working[:] = [m for i, m in enumerate(self._working) if i not in removed]

    def _protected_span(self, span):
        ids = {self._current.get('observation_id'),
               (self._current.get('previous_observation') or {}).get('observation_id')}
        for message in span:
            if message.get('_context', {}).get('current_preview'):
                return True
            if isinstance(message.get('content'), list) and any(
                p.get('_context_image', {}).get('kind') == 'live' and
                p['_context_image'].get('observation_id') in ids
                for p in message['content'] if p.get('type') == 'image_url'):
                return True
        return False

    def _overlay(self, ids):
        messages = deepcopy(self._working)
        insertion = next((i for i, m in enumerate(messages) if m.get('role') == 'assistant'), len(messages))
        if self._task_info:
            messages.insert(insertion, {'role': 'user', 'content': '[Task context]\n' + json.dumps(self._task_info, ensure_ascii=False)})
        anchor_pool = {p['_context_image']['observation_id']: p for p in self._anchor_images
                       if p['_context_image'].get('kind') == 'live'}
        for message in self._working:
            if not isinstance(message.get('content'), list):
                continue
            for part in message['content']:
                im = part.get('_context_image', {})
                if im.get('kind') == 'live' and im.get('observation_id') in self._anchors and any(
                        x in str(im.get('camera')).lower() for x in ('head', 'high', 'front')):
                    anchor_pool[im['observation_id']] = deepcopy(part)
        previous = (self._current.get('previous_observation') or {}).get('observation_id')
        older = [oid for oid in self._anchors if oid not in {self._current.get('observation_id'), previous} and oid in anchor_pool]
        ids_to_keep = list(dict.fromkeys(self._anchors[:1] + older[-1:]))
        self._anchor_images = [anchor_pool[oid] for oid in ids_to_keep if oid in anchor_pool]
        for part in self._anchor_images:
            im = part['_context_image']
            if im['observation_id'] not in {self._current.get('observation_id'), previous}:
                part = deepcopy(part); part['_context_image']['kind'] = 'anchor'
                messages.append({'role': 'user', 'content': [{'type': 'text', 'text':
                    '[Key recorded observation] ' + str(im['observation_id'])}, part]})
        if self._outcome_evidence:
            evidence = {k:v for k,v in self._outcome_evidence.items() if k != 'images'}
            messages.append({'role': 'user', 'content': [{'type': 'text', 'text':
                '[Recorded physical-action evidence; before then after]\n' + json.dumps(evidence, ensure_ascii=False)},
                *deepcopy(self._outcome_evidence['images'])]})
        already_read = {r['record_id']: (packet(m.get('content')) or {}).get('detail', 'transition')
                        for m in self._working if m.get('name') == 'read_context'
                        for r in (packet(m.get('content')) or {}).get('records', []) if not r.get('archived')}
        visible_images = {p.get('_context_image', {}).get('record_id') for m in self._working
                          if isinstance(m.get('content'), list) for p in m['content'] if p.get('type') == 'image_url'}
        for rid in ids:
            if rid not in self._entries:
                continue
            if rid in already_read and (already_read[rid] == 'summary' or rid in visible_images):
                continue
            record, path = self._reference(rid)
            view, parts = reference_view(record, path, self.workspace)
            text = ('[Reference images, before then after] ' + rid if rid in already_read else
                    '[Recorded reference]\n' + json.dumps(view, ensure_ascii=False))
            messages.append({'role': 'user', 'content': [{'type': 'text', 'text': text}, *parts]})
        return messages

    def _limit_images(self, messages, ids):
        current = self._current.get('observation_id')
        previous = (self._current.get('previous_observation') or {}).get('observation_id')
        candidates = []
        for mi, m in enumerate(messages):
            if not isinstance(m.get('content'), list):
                continue
            for pi, part in enumerate(m['content']):
                if part.get('type') != 'image_url':
                    continue
                info = part.get('_context_image') or image_info(part)
                part['_context_image'] = info
                oid, kind = info.get('observation_id'), info.get('kind')
                overview = any(x in str(info.get('camera')).lower() for x in ('head', 'high', 'front'))
                score = (101 if kind == 'candidate' and oid == current and self._pending else
                         100 if kind == 'live' and oid == current else
                         100 if kind == 'task' else
                         95 if kind == 'anchor' and oid in self._anchors[:1] else
                         90 if kind == 'live' and oid == previous else
                         88 if kind == 'outcome' else
                         85 if kind == 'auxiliary' and info.get('requested_at_step') == self._current.get('step') else
                         80 if kind == 'retrieved' and info.get('requested_at_step') == self._current.get('step')
                               and info.get('record_id') in self._reader_visible.get(info.get('tool_call_id'), set()) else
                         75 if kind in {'reference','retrieved'} and info.get('record_id') in ids
                               and (kind=='reference' or info.get('record_id') in self._reader_visible.get(info.get('tool_call_id'),set())) else
                         65 if kind == 'anchor' else
                         65 if kind == 'live' and oid in self._anchors and overview else 0)
                candidates.append((score, mi, pi, info))
        keep, seen, visual = set(), set(), 0
        covered_views = set()
        anchor_count = 0
        groups = set()
        for score, mi, pi, info in sorted(candidates, key=lambda x: (-x[0], x[1] if x[0]==65 else -x[1], x[2])):
            slot = (info.get('observation_id'), info.get('camera'))
            if (not score or info['key'] in seen or
                    (info.get('kind') in {'live', 'candidate', 'anchor'} and slot in covered_views) or
                    (score == 65 and anchor_count >= 2)):
                continue
            if info.get('kind') in {'reference', 'retrieved', 'outcome'}:
                group = (info['kind'], info.get('record_id') or info.get('evidence_after'))
                if group in groups:
                    continue
                groups.add(group)
                members = {}
                for candidate in candidates:
                    p = candidate[3]
                    if candidate[0] == score and (p.get('kind'),p.get('record_id') or p.get('evidence_after')) == group and p['key'] not in seen:
                        members[p['key']] = candidate
                cost = sum(x[3]['visual_tokens'] for x in members.values())
                if len(keep)+len(members) <= self.view_options['image_limit'] and visual+cost <= self.view_options['visual_token_limit']:
                    for _,mj,pj,data in members.values():
                        keep.add((mj,pj));seen.add(data['key'])
                    visual += cost
                continue
            if len(keep) >= self.view_options['image_limit'] or visual + info['visual_tokens'] > self.view_options['visual_token_limit']:
                if score >= 100:
                    raise ValueError('Current observations alone exceed the configured visual budget')
                continue
            keep.add((mi, pi)); seen.add(info['key']); visual += info['visual_tokens']
            if info.get('kind') in {'live', 'candidate', 'anchor'}:
                covered_views.add(slot)
            anchor_count += score in {65, 95}
        for mi, message in enumerate(messages):
            if not isinstance(message.get('content'), list):
                continue
            retained, omitted = [], 0
            for pi, part in enumerate(message['content']):
                if part.get('type') != 'image_url' or (mi, pi) in keep:
                    retained.append(part)
                else:
                    omitted += 1
            if omitted:
                retained.append({'type': 'text', 'text': f'[{omitted} earlier/duplicate image(s) retained in archive.]'})
                message['content'] = retained
        return visual

    def _view_tokens(self, messages, tools):
        tokens = self.estimate_tokens(messages) + len(json.dumps(tools or [], ensure_ascii=False)) // 2
        for message in messages:
            if isinstance(message.get('content'), list):
                for part in message['content']:
                    if part.get('type') == 'image_url':
                        tokens += part['_context_image']['visual_tokens'] - self._IMAGE_TOKENS
        return tokens

    def request_view(self, messages, *, tools=None, **legacy_budget):
        self._ingest(messages)
        if not self.bounded:
            # Compact this persistent working list, not a fresh archive copy every turn.
            self.compact_history(self._working, **legacy_budget)
            return clean_messages(self._working)
        self._project_old_content()
        ids = self._choose_references()
        self._thin_reference_results(ids)
        self._overlay(ids)  # retain key images before an older exchange is archived
        self._trim_repeated_pairs()
        self._thin_reference_results(ids)
        view = self._overlay(ids)
        self._limit_images(view, ids)
        estimate = self._view_tokens(view, tools)
        if estimate > self.view_options['compact_at']:
            target = self.view_options['token_target']
            while estimate > target:
                spans = exchange_spans(self._working)
                minimum_step = self._physical[-3] if len(self._physical) >= 3 else 0
                removable = next(((a,b) for a,b in spans[:-1]
                    if self._working[a].get('_context', {}).get('step', 0) < minimum_step), None)
                if removable is None:
                    break
                a,b = removable
                del self._working[a:b]
                self._counts['omitted_exchanges'] = self._counts.get('omitted_exchanges', 0) + 1
                view = self._overlay(ids); self._limit_images(view, ids)
                estimate = self._view_tokens(view, tools)
        # Auxiliary and zero-step repetition can grow without any physical-step boundary.
        while estimate > self.view_options['token_limit']:
            spans = exchange_spans(self._working)
            removable = next(((a,b) for a,b in spans[:-4] if not self._protected_span(self._working[a:b]) and not any(
                m.get('_context', {}).get('operation') == 'execute' and packet(m.get('content'))
                for m in self._working[a:b])), None)
            if removable:
                a,b=removable; del self._working[a:b]
                self._counts['omitted_exchanges'] = self._counts.get('omitted_exchanges', 0)+1
            elif ids:
                ids.pop()
            else:
                raise ValueError('Protected task/current action context exceeds the configured input budget')
            view=self._overlay(ids);self._limit_images(view,ids);estimate=self._view_tokens(view,tools)
        info = [p['_context_image'] for m in view if isinstance(m.get('content'),list)
                for p in m['content'] if p.get('type')=='image_url']
        self.last_view_stats = {'phase': 'review' if self._pending else 'proposal',
            'observation_id': self._current.get('observation_id'), 'estimated_input_tokens': estimate,
            'image_count':len(info), 'visual_tokens':sum(p['visual_tokens'] for p in info),
            'pixels':sum(p['pixels'] for p in info), 'references':ids,
            'image_keys':[p['key'] for p in info], 'archive_messages':len(messages),
            'working_messages':len(self._working), 'counts':dict(self._counts)}
        return clean_messages(view)

    def build_system_prompt(self, skill_names: list[str] | None = None) -> str:
        """Build the system prompt from identity, bootstrap files, memory, and skills."""
        parts = [self._get_identity()]

        bootstrap = self._load_bootstrap_files()
        if bootstrap:
            parts.append(bootstrap)

        memory = self.memory.get_memory_context() if not self.bounded else None
        if memory:
            parts.append(f"# Memory\n\n{memory}")

        always_skills = self.skills.get_always_skills()
        if always_skills:
            always_content = self.skills.load_skills_for_context(always_skills)
            if always_content:
                parts.append(f"# Active Skills\n\n{always_content}")

        skills_summary = self.skills.build_skills_summary()
        if skills_summary:
            parts.append(f"""# Skills

The following skills extend your capabilities. To use a skill, read its SKILL.md file using the read_file tool.
Skills with available="false" need dependencies installed first - you can try installing them with apt/brew.

{skills_summary}""")

        if self.bounded:
            parts.append('''# Recorded supervision examples
Use the source Agent's visible analysis, candidate judgment, action rationale and observed outcome to inform the existing review. Match the example's local conditions to current RGB and compute actions from current geometry.
Assess whether to release a prefix, correct it or let the VLA recover; verify any correction against the next observation. A source episode's final score and the outcome of this local action are separate evidence.
Use the current candidate's grasp-center path and opening events to anticipate a mismatched approach or release before execution. Query a matching recorded correction when helpful.
A reference may include a recorded follow_up a few physical blocks later. Compare it with the immediate outcome: briefly lifting an object does not establish that the grip survived transport. Displayed image steps identify the actual frames.
Use read_context when a specific problem needs more evidence: summary for overview, transition for the decision and result, contact for recorded wrist or calculation detail. Keep reasons concise.''')

        return "\n\n---\n\n".join(parts)

    def _get_identity(self) -> str:
        """Get the core identity section."""
        workspace_path = str(self.workspace.expanduser().resolve())
        system = platform.system()
        runtime = f"{'macOS' if system == 'Darwin' else system} {platform.machine()}, Python {platform.python_version()}"

        platform_policy = ""
        if system == "Windows":
            platform_policy = """## Platform Policy (Windows)
- You are running on Windows. Do not assume GNU tools like `grep`, `sed`, or `awk` exist.
- Prefer Windows-native commands or file tools when they are more reliable.
- If terminal output is garbled, retry with UTF-8 output enabled.
"""
        else:
            platform_policy = """## Platform Policy (POSIX)
- You are running on a POSIX system. Prefer UTF-8 and standard shell tools.
- Use file tools when they are simpler or more reliable than shell commands.
"""

        return f"""# Emerge 🤖

You are Emerge, a helpful AI assistant.

## Runtime
{runtime}

## Workspace
Your workspace is at: {workspace_path}
- Long-term memory: {workspace_path}/memory/MEMORY.md (write important facts here)
- Custom skills: {workspace_path}/skills/{{skill-name}}/SKILL.md

{platform_policy}

## Emerge Guidelines
- State intent before tool calls, but NEVER predict or claim results before receiving them.
- Before modifying a file, read it first. Do not assume files or directories exist.
- After writing or editing a file, re-read it if accuracy matters.
- If a tool call fails, analyze the error before retrying with a different approach.
- Ask for clarification when the request is ambiguous.

Reply directly with text for conversations. Use the 'message' tool only for meaningful progress updates to the current user."""

    @staticmethod
    def _build_runtime_context(channel: str | None, chat_id: str | None) -> str:
        """Build untrusted runtime metadata block for injection before the user message."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M (%A)")
        tz = time.strftime("%Z") or "UTC"
        lines = [f"Current Time: {now} ({tz})"]
        if channel and chat_id:
            lines += [f"Channel: {channel}", f"Chat ID: {chat_id}"]
        return ContextBuilder._RUNTIME_CONTEXT_TAG + "\n" + "\n".join(lines)

    def _load_bootstrap_files(self) -> str:
        """Load all bootstrap files from workspace.

        Core files (BOOTSTRAP_FILES) are always loaded.  Embodied extension
        files (EMBODIED_FILES) are loaded only when they exist, so new
        tracks can add protocol files without modifying this code.
        """
        parts = []

        for filename in self.BOOTSTRAP_FILES:
            file_path = self.workspace / filename
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                parts.append(f"## {filename}\n\n{content}")

        # Embodied extensions — present only when the controller is active
        for filename in self.context_files:
            file_path = self.workspace / filename
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                parts.append(f"## {filename}\n\n{content}")

        return "\n\n".join(parts) if parts else ""

    def build_messages(
        self,
        history: list[dict[str, Any]],
        current_message: str,
        skill_names: list[str] | None = None,
        channel: str | None = None,
        chat_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Build the complete message list for an LLM call."""
        runtime_ctx = self._build_runtime_context(channel, chat_id)
        merged = f"{runtime_ctx}\n\n{current_message}"

        return [
            {"role": "system", "content": self.build_system_prompt(skill_names)},
            *history,
            {"role": "user", "content": merged},
        ]

    def add_tool_result(
        self,
        messages: list[dict[str, Any]],
        tool_call_id: str,
        tool_name: str,
        result: str,
    ) -> list[dict[str, Any]]:
        """Add a tool result to the message list."""
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": result,
            }
        )
        return messages

    @staticmethod
    def split_tool_result(result: Any, tool_call_id: str | None = None) -> tuple[str, list[dict[str, Any]]]:
        """Split a tool result into tool-message text and image content parts."""
        if not isinstance(result, list):
            return result, []
        text = "\n".join(part["text"] for part in result if part.get("type") == "text")
        images = [dict(part) for part in result if part.get("type") == "image_url"]
        value = packet(text) or {}
        sources = value.get('context_images') or value.get('images') or []
        if len(sources) == len(images):
            for part, source in zip(images, sources):
                if '_context_image' not in part:
                    part['_context_image'] = (source if 'key' in source else dict(
                        kind='live', observation_id=value.get('observation_id'), camera=source.get('camera'),
                        path=source.get('path'), size=source.get('preview_size'),
                        key=f"live:{value.get('observation_id')}:{source.get('camera')}"))
        if tool_call_id is not None:
            for i, part in enumerate(images):
                info = dict(part.get('_context_image') or {'kind':'auxiliary','key':f'tool:{tool_call_id}:image:{i}'})
                info['tool_call_id'] = tool_call_id
                part['_context_image'] = info
        return text, images

    def add_observation_images(
        self, messages: list[dict[str, Any]], images: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        messages.append({"role": "user", "content": [{"type": "text", "text": self.OBSERVATION_TAG}, *images]})
        return messages

    @classmethod
    def is_observation_message(cls, message: dict[str, Any]) -> bool:
        content = message.get("content")
        return (message.get("role") == "user" and isinstance(content, list) and bool(content)
                and str(content[0].get("text", "")).startswith(cls.OBSERVATION_TAG))

    @classmethod
    def compact_history(
        cls,
        messages: list[dict[str, Any]],
        *,
        max_image_turns: int | None,
        full_action_results: int | None,
        token_budget: int | None = None,
        image_budget: int | None = None,
        action_tool: str = "execute_robot_action",
    ) -> None:
        """Bound long embodied runs in place: drop old images, shorten old action results.

        With ``token_budget``, compaction starts only once the estimated history
        exceeds it and then removes the oldest images and action details until
        the estimate is below 70% of the budget, so the prompt prefix stays
        stable between compactions. ``image_budget`` works the same way on the
        number of images: once exceeded, the oldest observation images are
        dropped in one batch down to half of it.
        """
        if token_budget is not None:
            cls._compact_to_budget(messages, token_budget, action_tool)
        if image_budget is not None:
            cls._compact_images(messages, image_budget)
        if max_image_turns is not None:
            observed = [m for m in messages if cls.is_observation_message(m)]
            for message in observed[:-max_image_turns]:
                message["content"] = cls.OBSERVATION_TAG + " (older images omitted)"
        if full_action_results is not None:
            results = [m for m in messages if m.get("role") == "tool" and m.get("name") == action_tool
                       and isinstance(m.get("content"), str) and "\n" in m["content"]]
            for message in results[:-full_action_results]:
                message["content"] = message["content"].split("\n", 1)[0] + " [older details omitted]"
        if token_budget is not None and cls.estimate_tokens(messages) > token_budget:
            target = int(token_budget * .7)
            while cls.estimate_tokens(messages) > target:
                starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
                if len(starts) <= 4:
                    break
                del messages[starts[0]:starts[1]]
            if cls.estimate_tokens(messages) > token_budget:
                raise ValueError("Current conversation exceeds the history token budget")


    # Per-item token costs for the budget estimate, measured on RoboDojo histories:
    # a 480 px preview is ~220 tokens and the JSON-heavy text averages ~1.9 characters per token.
    _IMAGE_TOKENS = 250
    _CHARS_PER_TOKEN = 2
    _REASONING_TOKENS = 300

    @classmethod
    def estimate_tokens(cls, messages: list[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            content = message.get("content")
            parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
            for part in parts:
                if part.get("type") == "image_url":
                    total += cls._IMAGE_TOKENS
                else:
                    total += len(str(part.get("text", ""))) // cls._CHARS_PER_TOKEN
            for call in message.get("tool_calls") or []:
                total += len(str((call.get("function") or {}).get("arguments", ""))) // cls._CHARS_PER_TOKEN
            total += cls._REASONING_TOKENS * len(message.get("thinking_blocks") or [])
        return total

    @classmethod
    def _compact_to_budget(cls, messages: list[dict[str, Any]], budget: int, action_tool: str) -> None:
        estimate = cls.estimate_tokens(messages)
        if estimate <= budget:
            return
        target = int(budget * 0.7)
        observed = [m for m in messages if cls.is_observation_message(m)]
        results = [m for m in messages if m.get("role") == "tool" and m.get("name") == action_tool
                   and isinstance(m.get("content"), str) and "\n" in m["content"]]
        # Oldest first; always keep the latest observation intact.
        for message in observed[:-1]:
            if estimate <= target:
                return
            saved = cls._IMAGE_TOKENS * sum(1 for p in message["content"] if p.get("type") == "image_url")
            message["content"] = cls.OBSERVATION_TAG + " (older images omitted)"
            estimate -= saved
        for message in results[:-1]:
            if estimate <= target:
                return
            before = len(message["content"]) // cls._CHARS_PER_TOKEN
            message["content"] = message["content"].split("\n", 1)[0] + " [older details omitted]"
            estimate -= before - len(message["content"]) // cls._CHARS_PER_TOKEN

    @classmethod
    def _compact_images(cls, messages: list[dict[str, Any]], budget: int) -> None:
        def count(message: dict[str, Any]) -> int:
            content = message.get("content")
            return sum(1 for p in content if p.get("type") == "image_url") if isinstance(content, list) else 0

        total = sum(count(m) for m in messages)
        if total <= budget:
            return
        observed = [m for m in messages if cls.is_observation_message(m)]
        # Oldest first; always keep the latest observation intact.
        for message in observed[:-1]:
            if total <= budget // 2:
                return
            total -= count(message)
            message["content"] = cls.OBSERVATION_TAG + " (older images omitted)"

    def add_assistant_message(
        self,
        messages: list[dict[str, Any]],
        content: str | None,
        tool_calls: list[dict[str, Any]] | None = None,
        reasoning_content: str | None = None,
        thinking_blocks: list[dict] | None = None,
    ) -> list[dict[str, Any]]:
        """Add an assistant message to the message list."""
        messages.append(
            build_assistant_message(
                content,
                tool_calls=tool_calls,
                reasoning_content=reasoning_content,
                thinking_blocks=thinking_blocks,
            )
        )
        return messages
