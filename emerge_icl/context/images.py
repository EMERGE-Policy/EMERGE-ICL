"""Image packaging, cost estimates and model-input image selection."""
import base64
import math
from io import BytesIO
from pathlib import Path


def image_info(part, metadata=None):
    from PIL import Image
    info = dict(metadata or {})
    url = part['image_url']['url']
    if not info.get('size'):
        if url.startswith('data:'):
            with Image.open(BytesIO(base64.b64decode(url.split(',', 1)[1]))) as im:
                info['size'] = list(im.size)
        elif info.get('path') and Path(info['path']).exists():
            with Image.open(info['path']) as im:
                info['size'] = list(im.size)
        else:
            raise ValueError('Image dimensions are needed for the context budget')
    w, h = info['size']
    detail = part['image_url'].get('detail', 'auto')
    if detail == 'low' and max(w, h) > 512:
        scale = 512 / max(w, h)
        w, h = int(w * scale), int(h * scale)
    patches = math.ceil(w / 32) * math.ceil(h / 32)
    if detail == 'high' and patches > 2500:
        scale = math.sqrt(2500 / patches)
        w, h = max(1, int(w * scale)), max(1, int(h * scale))
        while math.ceil(w / 32) * math.ceil(h / 32) > 2500:
            w, h = max(1, w-1), max(1, h-1)
        patches = math.ceil(w / 32) * math.ceil(h / 32)
    info.update(visual_tokens=math.ceil(patches * 1.2), detail=detail,
                pixels=info['size'][0] * info['size'][1])
    info.setdefault('key', info.get('path') or url)
    profile = f":{info['size'][0]}x{info['size'][1]}:{detail}"
    if not info['key'].endswith(profile):
        info['key'] += profile
    return info


def image_part(path, *, key, kind, observation_id=None, camera=None, record_id=None):
    path = Path(path)
    mime = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
    part = {'type': 'image_url', 'image_url': {
        'url': f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode(), 'detail': 'auto'}}
    part['_context_image'] = image_info(part, dict(key=key, kind=kind, path=str(path),
        observation_id=observation_id, camera=camera, record_id=record_id))
    return part


def select_input_images(messages, ids, *, current, previous, pending, anchors, options, reader_visible, current_step):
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
            score = (101 if kind == 'candidate' and oid == current and pending else
                     100 if kind == 'live' and oid == current else
                     100 if kind == 'task' else
                     95 if kind == 'anchor' and oid in anchors[:1] else
                     90 if kind == 'live' and oid == previous else
                     89 if kind == 'cycle' and info.get('retention_reason') == 'latest' else
                     88 if kind == 'cycle' and info.get('retention_reason') == 'evidence' else
                     88 if kind == 'outcome' else
                     85 if kind == 'auxiliary' and info.get('requested_at_step') == current_step else
                     80 if kind == 'retrieved' and info.get('requested_at_step') == current_step
                           and info.get('record_id') in reader_visible.get(info.get('tool_call_id'), set()) else
                     75 if kind in {'reference','retrieved'} and info.get('record_id') in ids
                           and (kind=='reference' or info.get('record_id') in reader_visible.get(info.get('tool_call_id'),set())) else
                     70 if kind == 'cycle' else
                     65 if kind == 'anchor' else
                     65 if kind == 'live' and oid in anchors and overview else 0)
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
        if info.get('kind') in {'reference', 'retrieved', 'outcome', 'cycle'}:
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
            if len(keep)+len(members) <= options['image_limit'] and visual+cost <= options['visual_token_limit']:
                for _,mj,pj,data in members.values():
                    keep.add((mj,pj));seen.add(data['key'])
                visual += cost
            continue
        if len(keep) >= options['image_limit'] or visual + info['visual_tokens'] > options['visual_token_limit']:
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



def annotate_message_images(message, sources, *, current_step, archive_index, is_observation):
    """Attach source/dimension metadata to a copied message, without selecting images."""
    message['content'] = [dict(part) for part in message['content']]
    image_index = 0
    for part in message['content']:
        if part.get('type') != 'image_url':
            continue
        info = part.get('_context_image') or (sources[image_index] if image_index < len(sources) else
            {'kind': 'auxiliary' if is_observation else 'task',
             'requested_at_step': current_step,
             'key': f'archive:{archive_index}:image:{image_index}'})
        info = dict(info)
        if info.get('kind') == 'auxiliary':
            info.setdefault('requested_at_step', current_step)
        part['_context_image'] = image_info(part, info)
        image_index += 1
