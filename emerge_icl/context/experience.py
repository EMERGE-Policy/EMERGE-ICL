"""Select recorded experience using the current review and task."""

import json
import math
import re
import shutil
from copy import deepcopy
from pathlib import Path

from emerge_icl.context.history import packet
from emerge_icl.context.images import image_part
from emerge_icl.context.reference_content import reference_content, reference_view_content
from emerge_icl.records.legacy import link_result_assessments
from emerge_icl.records.operation import normalize_operation, query_text
from emerge_icl.records.store import operation_source, read_operations


class ExperienceRetrievalMixin:
    """Select recorded experience using the current review and task."""

    def _experience_query(self):
        progress = self._review.get("progress") or {}
        return " ".join(
            str(v or "")
            for v in (
                progress.get("current"),
                self._review.get("needed_next"),
                self._review.get("last_chunk_evidence")
                if self._review.get("last_chunk") in {"failed", "unclear"}
                else "",
            )
        ).strip() or self._task_info.get("instruction", "")

    def _reference(self, record_id):
        if record_id not in self._reference_cache:
            entry = self._entries[record_id]
            self._reference_cache[record_id] = materialize(
                self.view_options["reference_root"],
                entry,
                self.workspace,
                settings=self.view_options.get("method"),
            )
        return self._reference_cache[record_id]

    def _choose_references(self):
        if self._auto_ids is None:
            selected = select_records(
                self._index, self._task_info.get("task"), self._experience_query(), limit=1
            )
            self._auto_ids = [r["record_id"] for r in selected]
        return list(dict.fromkeys([*self._manual_ids, *self._auto_ids]))[
            : self.view_options["reference_limit"]
        ]

    def read_context(self, query=None, record_id=None, detail="transition", limit=1):
        if detail not in {"summary", "transition", "contact"} or not 1 <= limit <= 2:
            raise ValueError("detail must be summary/transition/contact; limit must be 1 or 2")
        task = self._index.get("task_aliases", {}).get(
            self._task_info.get("task"), self._task_info.get("task")
        )
        source = operation_source(self.workspace / "artifacts")
        live = {}
        if source.exists():
            operations = link_result_assessments(read_operations(source))
            for row in operations:
                rid = "live:" + row["action_id"]
                if (
                    record_id == rid
                    or ((row.get("execution") or {}).get("executed_steps") or 0) > 0
                ):
                    row = deepcopy(row)
                    row["record_id"] = rid
                    row["source"] = {**row.get("source", {}), "kind": "live", "task": task}
                    live[rid] = row
        entries = {
            **self._entries,
            **{rid: reference_entry(row, str(source)) for rid, row in live.items()},
        }
        selected = (
            ([entries[record_id]] if record_id in entries else [])
            if record_id
            else select_records(
                {**self._index, "records": list(entries.values())},
                self._task_info.get("task"),
                query or self._experience_query(),
                limit=limit,
            )
        )
        selected = [entry for entry in selected if entry["task"] == task]
        views, images = [], []
        for entry in selected[: 1 if detail == "contact" else limit]:
            rid = entry["record_id"]
            record, path = (live[rid], source) if rid in live else self._reference(rid)
            view, parts = reference_view(
                record,
                path,
                self.workspace,
                detail=detail,
                settings=self.view_options.get("method"),
            )
            views.append(view)
            images.extend(parts[: 4 - len(images)])
            self._manual_ids = list(dict.fromkeys([entry["record_id"], *self._manual_ids]))[:2]
        for part in images:
            part["_context_image"].update(
                kind="retrieved", requested_at_step=self._current.get("step", 0)
            )
        if views:
            self._manual_ids = list(
                dict.fromkeys([r["record_id"] for r in views] + self._manual_ids)
            )[:2]
        payload = {
            "source": "recorded_context",
            "detail": detail,
            "records": views,
            "image_frames": [
                {
                    k: p["_context_image"].get(k)
                    for k in ("record_id", "camera", "frame_step", "path")
                }
                for p in images
            ],
        }
        return [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}, *images]

    def _thin_reference_results(self, ids):
        seen = set()
        self._reader_visible = {}
        for message in reversed(self._working):
            if message.get("name") != "read_context":
                continue
            value = packet(message.get("content"))
            if not value:
                continue
            visible = set()
            for i, record in enumerate(value.get("records", [])):
                rid = record.get("record_id")
                if rid not in ids or rid in seen or record.get("archived"):
                    value["records"][i] = {k: record.get(k) for k in ("record_id", "record_file")}
                    value["records"][i]["archived"] = True
                else:
                    seen.add(rid)
                    visible.add(rid)
            self._reader_visible[message["tool_call_id"]] = visible
            value["image_frames"] = [
                im for im in value.get("image_frames", []) if im.get("record_id") in visible
            ]
            message["content"] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def compact(value, *, chars=240, items=8, depth=0):
    """A display projection; original numbers and records remain in their files."""
    if depth > 5:
        return None
    if isinstance(value, str):
        return value if len(value) <= chars else value[:chars] + " …"
    if isinstance(value, list):
        if value and all(isinstance(x, (int, float, bool)) for x in value):
            return (
                deepcopy(value)
                if len(value) <= 16
                else {"length": len(value), "values": "see record_file"}
            )
        return [compact(v, chars=chars, items=items, depth=depth + 1) for v in value[:items]]
    if isinstance(value, dict):
        return {
            k: compact(v, chars=chars, items=items, depth=depth + 1)
            for k, v in value.items()
            if k not in {"rows", "commands", "states", "thinking_blocks"}
        }
    return value


def words(text):
    stop = set(
        "the a an and or of to in on for from with is are be this that it robot arm left right "
        "step steps vla candidate execution observation current previous next task episode "
        "continue finish complete completion verify confirm native remaining original now needed".split()
    )
    return (
        set(re.findall(r"[a-z][a-z0-9]*|[\u4e00-\u9fff]", str(text).lower().replace("_", " ")))
        - stop
    )


def load_index(root):
    path = Path(root) / "index.json" if root else None
    return (
        json.loads(path.read_text())
        if path and path.exists()
        else {"records": [], "task_aliases": {}}
    )


def select_records(index, task, query, *, limit=1):
    task = index.get("task_aliases", {}).get(task, task)
    terms = words(query)
    candidates = [
        (row, words(row.get("query_text", "")))
        for row in index.get("records", [])
        if row["task"] == task
    ]
    frequency = {word: sum(word in text for _, text in candidates) for word in terms}
    specific = {word for word in terms if frequency[word] <= max(1, (len(candidates) + 1) // 2)}
    ranked = []
    for row, text in candidates:
        overlap = terms & text
        if not overlap & specific:
            continue
        score = sum(1 + math.log((len(candidates) + 1) / (frequency[word] + 1)) for word in overlap)
        # A locally observed failure is useful evidence too. Do not rank every
        # action in an unsuccessful episode below every action in a successful one.
        ranked.append((-score, 0 if row.get("outcome") else 1, row["record_id"], row))
    return [r[3] for r in sorted(ranked)[:limit]]


def reference_entry(record, record_file=None):
    source = record["source"]
    return dict(
        record_id=record["record_id"],
        record_file=record_file,
        task=source.get("task"),
        source_kind=source.get("kind"),
        start_step=(record.get("observation") or {}).get("step"),
        end_step=(record.get("next_observation") or {}).get("step"),
        episode_success=(source.get("native_episode") or {}).get("success"),
        outcome=(record.get("result_assessment") or {}).get("outcome"),
        query_text=query_text(record),
    )


def materialize(root, entry, workspace, *, settings=None):
    """Copy only selected, small evidence files into the existing workspace."""
    record_file = Path(root) / entry["record_file"]
    root, workspace = record_file.parent.parent, Path(workspace)
    original = json.loads(record_file.read_text())
    record = reference_content(original, settings)
    record_name = str(Path("records") / record_file.name)
    destination = workspace / "references"
    for name in [record_name, *record.get("files", [])]:
        source, target = root / name, destination / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            if name == record_name and record is not original:
                target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            else:
                shutil.copyfile(source, target)
    return record, destination / record_name


def reference_view(record, record_file, workspace, *, detail="transition", settings=None):
    """Read the recorded example with the evaluated text and image selection."""
    record = deepcopy(reference_content(record, settings))
    if isinstance(record.get("assessment"), dict):
        record["assessment"] = normalize_operation({"assessment": record["assessment"]})[
            "assessment"
        ]
    if record.get("preview") is not None and record.get("proposal") is not None:
        record["proposal"] = {**record["proposal"], "preview": record["preview"]}
    source = record.get("source") or {}
    fields = (
        "observation",
        "proposal",
        "assessment",
        "decision",
        "execution",
        "next_observation",
        "result_assessment",
    )
    view = {k: compact(record.get(k)) for k in fields}
    view.update(
        record_id=record["record_id"],
        source={
            k: source.get(k)
            for k in (
                "kind",
                "episode_id",
                "task",
                "variant",
                "layout_id",
                "eval_seed",
                "candidate_origin",
                "native_episode",
            )
        },
        record_file=str(record_file),
    )

    def local_files(value):
        if isinstance(value, dict):
            return {k: local_files(v) for k, v in value.items()}
        if isinstance(value, list):
            return [local_files(v) for v in value]
        if isinstance(value, str) and value.startswith("assets/"):
            return str(Path(workspace) / "references" / value)
        return value

    view = local_files(view)
    if source.get("kind") == "historical_agent":
        assessment = record.get("assessment") or {}
        view.update(
            source={k: source.get(k) for k in ("kind", "episode_id", "task", "native_episode")},
            observation={"step": (record.get("observation") or {}).get("step")},
            proposal=None
            if record.get("proposal") is None
            else {"origin": record["proposal"].get("origin")},
            analysis=compact((record.get("analysis") or {}).get("text"), chars=240),
            assessment=compact(
                {
                    k: assessment.get(k)
                    for k in (
                        "last_chunk",
                        "last_chunk_evidence",
                        "needed_next",
                        "action_next",
                        "action_fit",
                        "action_fit_evidence",
                    )
                },
                chars=200,
            ),
            decision=compact(record.get("decision"), chars=240),
            execution={
                k: (record.get("execution") or {}).get(k)
                for k in ("status", "executed_steps", "step_interval")
            },
            next_observation={"step": (record.get("next_observation") or {}).get("step")},
            result_assessment=compact(record.get("result_assessment"), chars=240),
        )
        if detail == "contact" and record.get("supporting_tools"):
            view["supporting_tools"] = compact(record["supporting_tools"], chars=320, items=2)
    for key in ("observation", "next_observation"):
        if isinstance(view[key], dict):
            view[key].pop("images", None)
    follow = (view.get("result_assessment") or {}).get("follow_up")
    if follow and follow.get("observation"):
        follow["observation"].pop("images", None)
    if detail == "summary":
        assessment = record.get("assessment") or {}
        view.update(
            observation={"step": (record.get("observation") or {}).get("step")},
            proposal=None
            if record.get("proposal") is None
            else {"origin": (record["proposal"] or {}).get("origin")},
            assessment=compact(
                {
                    "progress": assessment.get("progress"),
                    "needed_next": assessment.get("needed_next"),
                },
                chars=120,
                items=3,
            ),
            decision=compact(record.get("decision"), chars=120, items=2),
            execution={
                k: (record.get("execution") or {}).get(k)
                for k in ("kind", "status", "executed_steps", "recorded_steps", "step_interval")
            },
            next_observation={"step": (record.get("next_observation") or {}).get("step")},
        )
        return reference_view_content(view, settings), []
    before = (record.get("observation") or {}).get("images", [])
    later = ((record.get("result_assessment") or {}).get("follow_up") or {}).get("observation")
    after_state = later or record.get("next_observation") or {}
    after = after_state.get("images", [])
    view["displayed_observation_steps"] = [
        (record.get("observation") or {}).get("step"),
        after_state.get("step"),
    ]
    selected = []

    def overview(images):
        return next(
            (
                im
                for im in images
                if any(x in im.get("camera", "").lower() for x in ("head", "high", "front"))
            ),
            images[0] if images else None,
        )

    for state, images in [(record.get("observation") or {}, before), (after_state, after)]:
        im = overview(images)
        if im:
            selected.append((state.get("step"), state.get("observation_id"), im))
    if detail == "contact":
        # Exact archived contact frames when present; otherwise endpoint wrist evidence.
        params = (record.get("decision") or {}).get("parameters") or {}
        arms = (record.get("observation") or {}).get("arms") or {}
        active = (
            next(iter(arms))
            if len(arms) == 1
            else "right"
            if "right" in params and "left" not in params
            else "left"
        )
        if record.get("contact_images"):
            selected.extend((im.get("step"), None, im) for im in record["contact_images"][:2])
        else:
            for state, images in [(record.get("observation") or {}, before), (after_state, after)]:
                im = next(
                    (
                        im
                        for im in images
                        if active in im.get("camera", "") and "wrist" in im.get("camera", "")
                    ),
                    None,
                )
                if im:
                    selected.append((state.get("step"), state.get("observation_id"), im))
    images, seen = [], set()
    for step, oid, im in selected:
        key = (
            f"live:{oid}:{im.get('camera')}"
            if source.get("kind") == "live" and oid
            else f"reference:{source.get('episode_id')}:{step}:{im['path']}"
        )
        if key in seen:
            continue
        seen.add(key)
        root = Path(workspace) if source.get("kind") == "live" else Path(workspace) / "references"
        path = root / im["path"]
        images.append(
            image_part(
                path,
                key=key,
                kind="reference",
                observation_id=oid,
                camera=im.get("camera"),
                record_id=record["record_id"],
            )
        )
        images[-1]["_context_image"]["frame_step"] = step
    return reference_view_content(view, settings), images[:4]
