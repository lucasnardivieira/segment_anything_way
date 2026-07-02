import argparse
import base64
import copy
import json
import os
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SKIP_KEYS = {"bounding_box", "entries", "file_id", "crop_file_id"}
OBJ_RGX = re.compile(r"object_(\d+)")

TAXONOMY = [
    "TEXT",
    "PICTOGRAM",
    "IMAGE",
    "BUTTON",
    "LIST_ITEM",
    "NAVIGATION_BAR",
    "LABEL",
    "TOOLBAR",
    "TEXT_INPUT",
    "CHECKBOX",
    "RADIO_BUTTON",
    "SWITCH",
    "PAGER_INDICATOR",
    "UNKNOWN",
]

ALLOWED_SEMANTIC_KEYS = {
    "role",
    "action",
    "enabled",
    "description",
    "selected",
    "text",
    "required",
    "checked",
}

COLORS = {
    "TEXT": (40, 220, 40),
    "LABEL": (120, 255, 120),
    "PICTOGRAM": (255, 200, 0),
    "IMAGE": (0, 200, 255),
    "BUTTON": (255, 80, 80),
    "LIST_ITEM": (200, 0, 255),
    "NAVIGATION_BAR": (0, 128, 255),
    "TOOLBAR": (0, 90, 220),
    "TEXT_INPUT": (255, 80, 160),
    "CHECKBOX": (180, 180, 0),
    "RADIO_BUTTON": (180, 120, 0),
    "SWITCH": (120, 180, 0),
    "PAGER_INDICATOR": (150, 150, 255),
    "UNKNOWN": (0, 0, 255),
}


PHASE2_INSTRUCTIONS = """
You are a VISION-UI parsing assistant.

TASK
-----
You will receive:
 - the full screenshot
 - a crop that contains one group of children
 - the group's JSON snippet

Decide whether ALL children in that group together form one single,
indivisible UI element (self-contained), or whether at least one child
is independently meaningful/actionable (not self-contained).

OUTPUT
------
Reply only with exactly one JSON object:
{"self_contained": true}
or
{"self_contained": false}
"""


PHASE3_INSTRUCTIONS = """
You are a VISION-UI grouping assistant.

INPUT
-----
You receive:
- full screenshot
- crops for each direct child object in the current group
- the group JSON

OUTPUT
------
Return exactly one JSON object:
{"groups": [["object_7","object_9"], ["object_2","object_3"]]}
or
{"groups": []}

Rules:
- Each object id appears in at most one inner list.
- Only include groups that should merge semantically.
"""


PHASE4_INSTRUCTIONS = f"""
You are a VISION-UI role classifier.

You receive:
- full screenshot with red rectangle highlighting target object
- crop of target object
- JSON metadata with geometry hints

Choose exactly one role from: {TAXONOMY}
Also provide optional semantic fields whenever inferable.

Output format:
Return exactly one JSON object with keys from
{{"role", "action", "enabled", "description", "selected", "text", "required", "checked"}}
"""


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        if self.p[x] != x:
            self.p[x] = self.find(self.p[x])
        return self.p[x]

    def union(self, a, b):
        pa, pb = self.find(a), self.find(b)
        if pa != pb:
            self.p[pb] = pa


def is_inside(inner, outer):
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    return ix >= ox and iy >= oy and ix + iw <= ox + ow and iy + ih <= oy + oh


def get_parent_index(boxes, idx):
    curr = boxes[idx]
    parents = [(i, other) for i, other in enumerate(boxes) if i != idx and is_inside(curr, other)]
    if not parents:
        return None
    parents.sort(key=lambda x: x[1][2] * x[1][3])
    return parents[0][0]


def is_single_color(crop):
    return crop.size == 0 or np.all(crop == crop[0, 0])


def boxes_overlap(a, b):
    return not (
        a["x"] + a["w"] < b["x"]
        or b["x"] + b["w"] < a["x"]
        or a["y"] + a["h"] < b["y"]
        or b["y"] + b["h"] < a["y"]
    )


def boxes_close(a, b, thr):
    dx = max(a["x"] - (b["x"] + b["w"]), b["x"] - (a["x"] + a["w"]), 0)
    dy = max(a["y"] - (b["y"] + b["h"]), b["y"] - (a["y"] + a["h"]), 0)
    return dx <= thr and dy <= thr


def finalize_tree(node):
    if not isinstance(node, dict):
        return node
    ent = node.get("entries")
    kids = [k for k in node if k != "entries"]
    if ent and not kids:
        return ent
    out = {}
    if ent:
        out["entries"] = ent
    for k in kids:
        out[k] = finalize_tree(node[k])
    return out


def clamp_bbox(x, y, w, h, W, H):
    x = max(0, int(x))
    y = max(0, int(y))
    w = max(1, min(int(w), W - x))
    h = max(1, min(int(h), H - y))
    return x, y, w, h


def node_bbox(node):
    if "bounding_box" in node:
        return node["bounding_box"]
    ent = node.get("entries", [{}])[0]
    return {"x": ent.get("x", 0), "y": ent.get("y", 0), "w": ent.get("w", 1), "h": ent.get("h", 1)}


def obj_bbox(node):
    if "bounding_box" in node:
        return node["bounding_box"]
    return node.get("entries", [{}])[0]


def union_bbox(b1, b2):
    x1 = min(b1["x"], b2["x"])
    y1 = min(b1["y"], b2["y"])
    x2 = max(b1["x"] + b1["w"], b2["x"] + b2["w"])
    y2 = max(b1["y"] + b1["h"], b2["y"] + b2["h"])
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}


def bgr_to_data_url(arr):
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError("Failed to encode image")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def safe_json_loads(text, default):
    try:
        return json.loads(text)
    except Exception:
        return default


def make_hints_from_xywh(x, y, w, h, W, H, parent_role=None, child_count=0):
    sr_w = round(w / max(1, W), 3)
    sr_h = round(h / max(1, H), 3)
    cx = round((x + w / 2) / max(1, W), 3)
    cy = round((y + h / 2) / max(1, H), 3)
    ar = round(w / max(1, h), 3)
    return {
        "child_count": child_count,
        "size_ratio": {"w": sr_w, "h": sr_h},
        "center": {"x": cx, "y": cy},
        "aspect_ratio": ar,
        "parent_role": parent_role,
    }


def normalize_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "yes", "y", "1", "on", "checked", "selected", "enabled", "required"}:
            return True
        if v in {"false", "no", "n", "0", "off", "unchecked", "unselected", "disabled", "optional"}:
            return False
    return None


def clean_classifier_reply(raw):
    if not isinstance(raw, dict):
        raw = {}
    role = str(raw.get("role", "UNKNOWN")).strip().upper() or "UNKNOWN"
    raw["role"] = role if role in TAXONOMY else "UNKNOWN"

    for skey in ["action", "description", "text"]:
        if skey in raw and raw[skey] is not None:
            sval = str(raw[skey]).strip()
            if sval:
                raw[skey] = sval
            else:
                raw.pop(skey, None)

    for bkey in ["enabled", "selected", "required", "checked"]:
        if bkey in raw:
            bval = normalize_bool(raw[bkey])
            if bval is None:
                raw.pop(bkey, None)
            else:
                raw[bkey] = bval

    return {k: v for k, v in raw.items() if k in ALLOWED_SEMANTIC_KEYS}


def make_full_marked(image_bgr, x, y, w, h):
    H, W = image_bgr.shape[:2]
    x, y, w, h = clamp_bbox(x, y, w, h, W, H)
    margin = max(4, int(0.2 * max(w, h)))
    x0 = max(0, x - margin)
    y0 = max(0, y - margin)
    x1 = min(W - 1, x + w + margin)
    y1 = min(H - 1, y + h + margin)
    full = image_bgr.copy()
    cv2.rectangle(full, (x0, y0), (x1, y1), (0, 0, 255), 3)
    return full


def phase1_segment(image, out_dir, proximity_thresh=10):
    image = image.copy()
    H, W = image.shape[:2]

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(3.0, (8, 8))
    l = clahe.apply(l)
    image = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    cb, cg, cr = cv2.split(image)
    for ch in (cb, cg, cr):
        cv2.GaussianBlur(ch, (3, 3), 0.5, dst=ch)

    kernelx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
    kernely = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], np.float32)

    def prewitt_xy(ch):
        return cv2.filter2D(ch, cv2.CV_32F, kernelx), cv2.filter2D(ch, cv2.CV_32F, kernely)

    px_b, py_b = prewitt_xy(cb)
    px_g, py_g = prewitt_xy(cg)
    px_r, py_r = prewitt_xy(cr)
    mag_p = np.sqrt(px_b**2 + py_b**2 + px_g**2 + py_g**2 + px_r**2 + py_r**2)
    prewitt_color = cv2.normalize(mag_p, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    scharr = cv2.magnitude(cv2.Scharr(gray, cv2.CV_32F, 1, 0), cv2.Scharr(gray, cv2.CV_32F, 0, 1))
    scharr = cv2.normalize(scharr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.bitwise_or(prewitt_color, scharr)
    edges = cv2.bitwise_or(edges, cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    edges = cv2.bitwise_or(edges, cv2.Canny(gray, 50, 150))
    edges = cv2.normalize(edges.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, binary = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    parent_map = {i: get_parent_index(boxes, i) for i in range(len(boxes))}

    boxed = image.copy()
    tree = {}
    valid_objs = []

    crops_dir = out_dir / "objects"
    crops_dir.mkdir(parents=True, exist_ok=True)

    for i, (x, y, w, h) in enumerate(boxes):
        if w < 4 or h < 4:
            continue
        crop = image[y : y + h, x : x + w]
        if is_single_color(crop):
            continue

        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 2)

        path_parts = []
        cur = i
        while parent_map[cur] is not None:
            p = parent_map[cur]
            path_parts.insert(0, f"object_{p}")
            cur = p
        path_parts.append(f"object_{i}")

        fld = crops_dir.joinpath(*path_parts)
        fld.mkdir(parents=True, exist_ok=True)
        fn = fld / f"object_{i}.png"
        cv2.imwrite(str(fn), crop)

        rel = str(Path("objects").joinpath(*path_parts, f"object_{i}.png")).replace("\\", "/")
        obj = {"id": f"object_{i}", "file": rel, "x": int(x), "y": int(y), "w": int(w), "h": int(h)}
        valid_objs.append(obj)

        entry = obj.copy()
        entry.pop("id")
        node = tree
        for part in path_parts:
            node = node.setdefault(part, {})
        node.setdefault("entries", []).append(entry)

    with open(out_dir / "bounding_boxes.json", "w", encoding="utf-8") as jf:
        json.dump({k: finalize_tree(tree[k]) for k in tree}, jf, indent=2, ensure_ascii=False)

    N = len(valid_objs)
    dsu = DSU(N)
    for i in range(N):
        for j in range(i + 1, N):
            if boxes_overlap(valid_objs[i], valid_objs[j]) or boxes_close(valid_objs[i], valid_objs[j], proximity_thresh):
                dsu.union(i, j)

    groups = defaultdict(list)
    for idx, obj in enumerate(valid_objs):
        groups[dsu.find(idx)].append(obj)

    grouped_json = {}
    for g_idx, objs in enumerate(groups.values(), 1):
        xs = [o["x"] for o in objs]
        ys = [o["y"] for o in objs]
        xe = [o["x"] + o["w"] for o in objs]
        ye = [o["y"] + o["h"] for o in objs]
        group_dict = {
            "bounding_box": {
                "x": int(min(xs)),
                "y": int(min(ys)),
                "w": int(max(xe) - min(xs)),
                "h": int(max(ye) - min(ys)),
            }
        }

        rects = [(o["x"], o["y"], o["w"], o["h"]) for o in objs]
        pmap = {i: get_parent_index(rects, i) for i in range(len(objs))}

        nodes = {i: {"entries": [{k: v for k, v in objs[i].items() if k != "id"}]} for i in range(len(objs))}
        roots = []
        for i, parent in pmap.items():
            if parent is None:
                roots.append(i)
            else:
                nodes[parent][objs[i]["id"]] = nodes[i]

        for r in roots:
            group_dict[objs[r]["id"]] = nodes[r]

        grouped_json[f"group_{g_idx:02d}"] = group_dict

    with open(out_dir / "phase_1.json", "w", encoding="utf-8") as jf:
        json.dump(grouped_json, jf, indent=2, ensure_ascii=False)

    cv2.imwrite(str(out_dir / "phase_1_objects.png"), boxed)
    return grouped_json


def call_openai_json(client, model, instructions, blocks, retries=5):
    if client is None:
        raise RuntimeError("OpenAI client not available")

    last_err = None
    for attempt in range(retries):
        try:
            rsp = client.responses.create(
                model=model,
                instructions=instructions,
                input=[{"role": "user", "content": blocks}],
                text={"format": {"type": "json_object"}},
                temperature=0.0,
            )
            return safe_json_loads(rsp.output_text, {})
        except Exception as exc:
            last_err = exc
            wait_s = 3 * (attempt + 1)
            time.sleep(wait_s)
    raise RuntimeError(f"OpenAI call failed after retries: {last_err}")


def phase2_prune(image, phase1, client, model, workers=8):
    H, W = image.shape[:2]
    full_url = bgr_to_data_url(image)
    lock = threading.Lock()

    def recurse(name, node):
        child_keys = [k for k in node if k not in ("bounding_box", "entries") and isinstance(node[k], dict)]
        if len(child_keys) <= 1:
            return {"bounding_box": node_bbox(node)}

        bb = node_bbox(node)
        x, y, w, h = clamp_bbox(bb["x"], bb["y"], bb["w"], bb["h"], W, H)
        crop = image[y : y + h, x : x + w]

        blocks = [
            {
                "type": "input_text",
                "text": "Full screenshot, group crop and group JSON follow. Return exactly the requested JSON.",
            },
            {"type": "input_image", "image_url": full_url},
            {"type": "input_image", "image_url": bgr_to_data_url(crop)},
            {"type": "input_text", "text": json.dumps({name: node}, ensure_ascii=False)},
        ]

        result = call_openai_json(client, model, PHASE2_INSTRUCTIONS, blocks)
        verdict = bool(result.get("self_contained", False))

        if verdict:
            kept = {k: node[k] for k in ("bounding_box", "entries") if k in node}
            return kept

        pruned = {}
        for k, v in node.items():
            if k in ("bounding_box", "entries"):
                pruned[k] = v
            elif isinstance(v, dict):
                pruned[k] = recurse(k, v)
            else:
                pruned[k] = v

        with lock:
            pass
        return pruned

    refined = {}
    with ThreadPoolExecutor(max_workers=workers) as exe:
        futs = {exe.submit(recurse, gid, gnode): gid for gid, gnode in phase1.items()}
        for fut in as_completed(futs):
            refined[futs[fut]] = fut.result()
    return refined


def phase3_group(image, phase2, client, model, workers=8):
    H, W = image.shape[:2]
    full_url = bgr_to_data_url(image)

    def ask_group(group_name, node, child_keys):
        blocks = [
            {
                "type": "input_text",
                "text": "Below are full screenshot, child crops and JSON. Return JSON with merge groups.",
            },
            {"type": "input_image", "image_url": full_url},
        ]

        for key in child_keys:
            bb = obj_bbox(node[key])
            x, y, w, h = clamp_bbox(bb["x"], bb["y"], bb["w"], bb["h"], W, H)
            crop = image[y : y + h, x : x + w]
            blocks.append({"type": "input_text", "text": f"child={key}"})
            blocks.append({"type": "input_image", "image_url": bgr_to_data_url(crop)})

        blocks.append({"type": "input_text", "text": json.dumps({group_name: node}, ensure_ascii=False)})
        result = call_openai_json(client, model, PHASE3_INSTRUCTIONS, blocks)
        return result.get("groups", []) if isinstance(result, dict) else []

    def recurse(name, node):
        kids = [k for k in node if isinstance(node[k], dict) and k not in ("bounding_box", "entries")]
        if len(kids) >= 3:
            merge_sets = ask_group(name, node, kids)
            for merge in merge_sets:
                if not isinstance(merge, list) or len(merge) < 2:
                    continue
                valid = [m for m in merge if m in node and OBJ_RGX.search(m)]
                if len(valid) < 2:
                    continue
                merge_ints = [int(OBJ_RGX.search(k).group(1)) for k in valid]
                keeper = valid[merge_ints.index(min(merge_ints))]
                merged = obj_bbox(node[keeper])

                for victim in valid:
                    if victim == keeper:
                        continue
                    merged = union_bbox(merged, obj_bbox(node[victim]))
                    node.pop(victim, None)

                node[keeper].pop("bounding_box", None)
                node[keeper]["entries"] = [
                    {
                        "x": int(merged["x"]),
                        "y": int(merged["y"]),
                        "w": int(merged["w"]),
                        "h": int(merged["h"]),
                    }
                ]

        kids = [k for k in node if isinstance(node[k], dict) and k not in ("bounding_box", "entries")]
        for k in kids:
            node[k] = recurse(k, node[k])
        return node

    grouped = copy.deepcopy(phase2)
    with ThreadPoolExecutor(max_workers=workers) as exe:
        futs = {exe.submit(recurse, gid, grouped[gid]): gid for gid in grouped}
        for fut in as_completed(futs):
            gid = futs[fut]
            grouped[gid] = fut.result()
    return grouped


def phase4_classify(image, phase3, client, model, workers=8):
    H, W = image.shape[:2]
    grouped = copy.deepcopy(phase3)

    def classify_leaf(name, obj):
        bb = obj_bbox(obj)
        x, y, w, h = clamp_bbox(bb["x"], bb["y"], bb["w"], bb["h"], W, H)
        crop = image[y : y + h, x : x + w]
        full_marked = make_full_marked(image, x, y, w, h)
        hints = make_hints_from_xywh(x, y, w, h, W, H)

        payload = {"object_name": name, "object": obj, "hints": hints}
        blocks = [
            {
                "type": "input_text",
                "text": "Classify this one UI element and return one JSON object only.",
            },
            {"type": "input_image", "image_url": bgr_to_data_url(full_marked)},
            {"type": "input_image", "image_url": bgr_to_data_url(crop)},
            {"type": "input_text", "text": json.dumps(payload, ensure_ascii=False)},
        ]
        raw = call_openai_json(client, model, PHASE4_INSTRUCTIONS, blocks, retries=8)
        attrs = clean_classifier_reply(raw)
        if attrs:
            obj.update(attrs)
        if "entries" not in obj:
            obj["entries"] = [{"x": int(x), "y": int(y), "w": int(w), "h": int(h)}]

    def walk(node_name, node):
        has_child = False
        descendant_classified = False
        for k, v in node.items():
            if k not in SKIP_KEYS and isinstance(v, dict):
                has_child = True
                if walk(k, v):
                    descendant_classified = True

        if (not has_child) or (not descendant_classified):
            classify_leaf(node_name, node)
            return True
        return False

    with ThreadPoolExecutor(max_workers=workers) as exe:
        futs = {exe.submit(walk, gid, grouped[gid]): gid for gid in grouped}
        for _ in as_completed(futs):
            pass
    return grouped


def save_overlay(image, grouped, out_path):
    overlay = image.copy()
    H, W = image.shape[:2]

    def bbox_from_node(node):
        if "bounding_box" in node:
            return node["bounding_box"]
        if "entries" in node and node["entries"]:
            e = node["entries"][0]
            return {"x": e["x"], "y": e["y"], "w": e["w"], "h": e["h"]}
        return None

    def draw_node(node, elem_id):
        bb = bbox_from_node(node)
        if not bb:
            return
        role = str(node.get("role", "UNKNOWN")).upper()
        color = COLORS.get(role, (255, 255, 255))
        x, y, w, h = clamp_bbox(bb["x"], bb["y"], bb["w"], bb["h"], W, H)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
        label = f"{role} ({elem_id})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        tx, ty = x, max(0, y - 4)
        tx = min(tx, max(0, W - (tw + 6)))
        cv2.rectangle(overlay, (tx, max(0, ty - th - 2)), (tx + tw + 6, ty + 2), (0, 0, 0), -1)
        cv2.putText(overlay, label, (tx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    def walk_draw(current_id, node):
        has_child = False
        for k, v in node.items():
            if k not in SKIP_KEYS and isinstance(v, dict):
                has_child = True
                walk_draw(k, v)
        if not has_child:
            draw_node(node, current_id)

    for gid, group_node in grouped.items():
        walk_draw(gid, group_node)

    cv2.imwrite(str(out_path), overlay)


def collect_images(paths):
    all_images = []
    for p in paths:
        root = Path(p)
        if not root.exists():
            continue
        for f in sorted(root.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                all_images.append(f)
    return all_images


def run_for_image(image_path, scenario_name, out_root, client=None, model="gpt-4o", workers=8):
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    image_out = out_root / scenario_name / image_path.stem
    image_out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_out / "input.png"), image)

    phase1 = phase1_segment(image, image_out)

    with open(image_out / "phase_1.json", "w", encoding="utf-8") as f:
        json.dump(phase1, f, indent=2, ensure_ascii=False)

    if client is None:
        return {"phase_1": "ok", "phase_2": "skipped", "phase_3": "skipped", "phase_4": "skipped"}

    phase2 = phase2_prune(image, phase1, client, model, workers=workers)
    with open(image_out / "phase_2.json", "w", encoding="utf-8") as f:
        json.dump(phase2, f, indent=2, ensure_ascii=False)

    phase3 = phase3_group(image, phase2, client, model, workers=workers)
    with open(image_out / "phase_3.json", "w", encoding="utf-8") as f:
        json.dump(phase3, f, indent=2, ensure_ascii=False)

    phase4 = phase4_classify(image, phase3, client, model, workers=workers)
    with open(image_out / "phase_4.json", "w", encoding="utf-8") as f:
        json.dump(phase4, f, indent=2, ensure_ascii=False)

    save_overlay(image, phase4, image_out / "phase_4_overlay.png")
    return {"phase_1": "ok", "phase_2": "ok", "phase_3": "ok", "phase_4": "ok"}


def build_client(enable_openai=True):
    if not enable_openai:
        return None
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    return OpenAI(api_key=key)


def main():
    parser = argparse.ArgumentParser(description="Batch GSEA pipeline for LinkedIn and YouTube screenshots")
    parser.add_argument("--output", default="outputs", help="Output root directory")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model name")
    parser.add_argument("--workers", type=int, default=8, help="Thread workers for OpenAI stages")
    parser.add_argument("--no-openai", action="store_true", help="Run only Phase 1 (skip phases 2-4)")
    args = parser.parse_args()

    scenario_map = {
        "linkedin": ["linkedin_screenshots", "likedin_screenshots"],
        "youtube": ["youtube_screenshots"],
    }

    client = build_client(enable_openai=not args.no_openai)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {}
    for scenario, paths in scenario_map.items():
        images = collect_images(paths)
        if not images:
            summary[scenario] = {"status": "no_images"}
            continue

        summary[scenario] = {}
        for img in images:
            print(f"[RUN] scenario={scenario} image={img}")
            try:
                result = run_for_image(img, scenario, out_root, client=client, model=args.model, workers=args.workers)
                summary[scenario][str(img)] = result
            except Exception as exc:
                summary[scenario][str(img)] = {"error": str(exc)}
                print(f"[ERROR] {img}: {exc}")

    with open(out_root / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Done. Summary saved to:", out_root / "run_summary.json")


if __name__ == "__main__":
    main()
