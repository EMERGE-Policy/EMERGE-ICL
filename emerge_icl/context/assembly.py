"""Arrange evaluated task, scene, execution and reference evidence around native messages."""

import json
from copy import deepcopy

from emerge_icl.context.experience import reference_view
from emerge_icl.context.history import packet


class EvidenceLayoutMixin:
    def _overlay(self, ids):
        messages = deepcopy(self._working)
        insertion = next(
            (i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages)
        )
        if self._task_info:
            messages.insert(
                insertion,
                {
                    "role": "user",
                    "content": "[Task context]\n" + json.dumps(self._task_info, ensure_ascii=False),
                },
            )
        anchor_pool = {
            p["_context_image"]["observation_id"]: p
            for p in self._anchor_images
            if p["_context_image"].get("kind") == "live"
        }
        for message in self._working:
            if not isinstance(message.get("content"), list):
                continue
            for part in message["content"]:
                im = part.get("_context_image", {})
                if (
                    im.get("kind") == "live"
                    and im.get("observation_id") in self._anchors
                    and any(x in str(im.get("camera")).lower() for x in ("head", "high", "front"))
                ):
                    anchor_pool[im["observation_id"]] = deepcopy(part)
        previous = (self._current.get("previous_observation") or {}).get("observation_id")
        older = [
            oid
            for oid in self._anchors
            if oid not in {self._current.get("observation_id"), previous} and oid in anchor_pool
        ]
        ids_to_keep = list(dict.fromkeys(self._anchors[:1] + older[-1:]))
        self._anchor_images = [anchor_pool[oid] for oid in ids_to_keep if oid in anchor_pool]
        for part in self._anchor_images:
            im = part["_context_image"]
            if im["observation_id"] not in {self._current.get("observation_id"), previous}:
                part = deepcopy(part)
                part["_context_image"]["kind"] = "anchor"
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "[Key recorded observation] " + str(im["observation_id"]),
                            },
                            part,
                        ],
                    }
                )
        if self._outcome_evidence:
            evidence = {k: v for k, v in self._outcome_evidence.items() if k != "images"}
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "[Recorded physical-action evidence; before then after]\n"
                            + json.dumps(evidence, ensure_ascii=False),
                        },
                        *deepcopy(self._outcome_evidence["images"]),
                    ],
                }
            )
        already_read = {
            r["record_id"]: (packet(m.get("content")) or {}).get("detail", "transition")
            for m in self._working
            if m.get("name") == "read_context"
            for r in (packet(m.get("content")) or {}).get("records", [])
            if not r.get("archived")
        }
        visible_images = {
            p.get("_context_image", {}).get("record_id")
            for m in self._working
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if p.get("type") == "image_url"
        }
        for rid in ids:
            if rid not in self._entries:
                continue
            if rid in already_read and (already_read[rid] == "summary" or rid in visible_images):
                continue
            record, path = self._reference(rid)
            view, parts = reference_view(
                record, path, self.workspace, settings=self.view_options.get("method")
            )
            text = (
                "[Reference images, before then after] " + rid
                if rid in already_read
                else "[Recorded reference]\n" + json.dumps(view, ensure_ascii=False)
            )
            messages.append({"role": "user", "content": [{"type": "text", "text": text}, *parts]})
        return messages
