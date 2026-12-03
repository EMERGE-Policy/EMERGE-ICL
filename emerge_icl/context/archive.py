"""Persist the selected provider input, sharing unchanged messages and images."""
import base64
import hashlib
import json
import os
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from emerge_icl.context.history import packet
from emerge_icl.context.snapshot import input_content, output_content
from emerge_icl.records.store import cycle_directory


class ModelInputArchive:
    def __init__(self, workspace):
        self.root = Path(workspace) / 'artifacts/control_context'

    def _save_bytes(self, folder, data, suffix):
        ref = f'{folder}/{hashlib.sha256(data).hexdigest()}{suffix}'
        path = self.root / ref
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return ref

    def _externalize_images(self, value):
        if isinstance(value, str) and value.startswith('data:image/'):
            header, encoded = value.split(',', 1)
            suffix = '.' + header.split(';', 1)[0].split('/', 1)[1]
            ref = self._save_bytes('images', base64.b64decode(encoded), suffix)
            return {'$image': ref, 'header': header}
        if isinstance(value, dict):
            return {k:self._externalize_images(v) for k,v in value.items()}
        if isinstance(value, list):
            return [self._externalize_images(v) for v in value]
        return value

    def save(self, *, run_id, iteration, model, messages, tools, selection):
        """Capture logical messages/tools before provider conversion, not HTTP bytes."""
        oid=selection.get('current_cycle_observation_id') or selection.get('observation_id')
        directory=cycle_directory(self.root,oid)/'agent_calls' if oid is not None else self.root/'initial_calls'
        path=directory/run_id/f'{iteration:04d}.json'
        manifest=dict(schema_version='Emerge.control_call.v2',scope='agent_provider_input',
            control_cycle_id=oid,phase=selection.get('phase'),run_id=run_id,iteration=iteration,
            created_at=datetime.now(timezone.utc).isoformat(),
            storage_root=os.path.relpath(self.root,path.parent),
            input=dict(model=model,selection=deepcopy(selection),
                context=self._externalize_images(input_content(messages,selection)),
                tools=deepcopy(tools)),output=None,
            raw_messages=self._externalize_images(messages))
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        return path

    @staticmethod
    def save_output(input_path, response):
        """Complete the same Agent-call file; never create a separate output tree."""
        path=Path(input_path)
        call=json.loads(path.read_text())
        call['raw_output']=asdict(response)
        call['output']=output_content(call['raw_output'])
        call['completed_at']=datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(call,ensure_ascii=False,indent=2)+'\n')
        return path


def load_model_output(path):
    path=Path(path)
    manifest=json.loads(path.read_text())
    if manifest.get('schema_version') in {'Emerge.control_call.v1','Emerge.control_call.v2'}:
        return manifest.get('raw_output',manifest['output'])
    output_path=path if path.name.endswith('.output.json') else path.with_suffix('.output.json')
    return json.loads(output_path.read_text())['response'] if output_path.exists() else None


def load_model_input(path, *, inline_images=True):
    """Resolve a request manifest; inline_images=False exposes local image paths."""
    path = Path(path)
    manifest = json.loads(path.read_text())
    root=(path.parent/manifest['storage_root']).resolve() if 'storage_root' in manifest else path.parents[2]
    raw_messages=manifest.get('raw_messages')
    manifest=manifest.get('input',manifest)
    def restore(value):
        if isinstance(value, dict) and '$image' in value:
            image = root / value['$image']
            if inline_images:
                return value['header'] + ',' + base64.b64encode(image.read_bytes()).decode('ascii')
            return {'path': str(image), 'header': value['header']}
        if isinstance(value, dict):
            return {k:restore(v) for k,v in value.items()}
        if isinstance(value, list):
            return [restore(v) for v in value]
        return value
    if raw_messages is not None:
        return dict(model=manifest['model'],messages=restore(raw_messages),tools=manifest['tools'])
    return dict(model=manifest['model'],
        messages=[restore(json.loads((root / ref).read_text())) for ref in manifest['messages']],
        tools=json.loads((root / manifest['tools_ref']).read_text()))


def shared_observations(messages):
    """Read observation definitions from an already saved input snapshot."""
    catalog = {}
    def visit(value):
        if isinstance(value, dict):
            if value.get('observation_id') and 'step' in value and not value.get('ref'):
                if 'images' in value or 'arms' in value or 'joints' in value:
                    catalog[value['observation_id']] = deepcopy(value)
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str):
            parsed = packet(value)
            if isinstance(parsed, (dict, list)):
                visit(parsed)
    visit(messages)
    return catalog
