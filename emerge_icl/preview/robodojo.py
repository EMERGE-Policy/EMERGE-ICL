"""Project candidate grasp-center paths on real camera frames."""
import numpy as np


def candidate_overlay(image, current, poses, intrinsics, camera_from_env, *, max_edge=480):
    """Project commanded grasp centers onto the current head RGB; no scene rollout."""
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(image).convert("RGB")
    original_size = canvas.size
    if max_edge > 0:
        canvas.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(canvas)
    scale = np.asarray(canvas.size) / original_size
    keyframes = {}
    for arm, color in (("left", (0, 220, 255)), ("right", (255, 90, 200))):
        centers = [current[arm]["grasp_center_m"], *[p[arm]["grasp_center_m"] for p in poses]]
        camera = np.asarray(centers) @ camera_from_env[:3, :3].T + camera_from_env[:3, 3]
        pixels = camera @ intrinsics.T
        front = camera[:, 2] > 0
        uv = np.divide(pixels[:, :2], pixels[:, 2:3], out=np.zeros((len(centers), 2)),
                       where=front[:, None]) * scale
        visible = front & (uv[:, 0] >= 0) & (uv[:, 0] < canvas.width) & (uv[:, 1] >= 0) & (uv[:, 1] < canvas.height)
        for i in range(1, len(uv)):
            if visible[i-1] and visible[i] and (i <= 15 or i % 2):
                draw.line([tuple(uv[i-1]), tuple(uv[i])], fill=color, width=2 if i <= 15 else 1)
        opening = [current[arm]["gripper"], *[p[arm]["gripper"] for p in poses]]
        events = {i: "C" if opening[i] < .5 else "O" for i in range(1, len(opening))
                  if (opening[i] < .5) != (opening[i-1] < .5)}
        indices = sorted({0, 1, min(15, len(poses)), len(poses), *list(events)[:2]})
        keyframes[arm] = [dict(step=i, center_m=[round(float(x), 4) for x in centers[i]],
                              opening=round(float(opening[i]), 3), event=events.get(i)) for i in indices]
        labels = {}
        for i in indices:
            if not visible[i]:
                continue
            x, y = uv[i]
            draw.ellipse((x-2, y-2, x+2, y+2), fill=color, outline="black")
            cell = (int(x)//12, int(y)//12)
            labels.setdefault(cell, [x, y, []])[2].append(str(i)+events.get(i, ""))
        for x, y, names in labels.values():
            text = names[0]+"-"+names[-1] if len(names) > 2 and all(n.isdigit() for n in names) else "/".join(names)
            label = ("L" if arm == "left" else "R") + text
            box = draw.textbbox((0, 0), label)
            x, y = min(x+4, canvas.width-(box[2]-box[0])-2), min(y+3, canvas.height-14)
            draw.text((max(1, x), max(1, y)), label, fill=color, stroke_width=1, stroke_fill="black")
    return canvas, keyframes
