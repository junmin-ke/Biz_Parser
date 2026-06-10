import re

import Levenshtein
import numpy as np
from fuzzywuzzy import fuzz


def calc_box_info(box):
    """
    输入：box 为 4 个顶点 [[x1,y1],…,[x4,y4]]
    返回：min_x, min_y, max_x, max_y, center_x, center_y, width, height
    """
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return (
        min_x, min_y, max_x, max_y,
        (min_x + max_x) / 2, (min_y + max_y) / 2,
        max_x - min_x, max_y - min_y
    )


def convert_ocr_to_dicts(ocr_result):
    ocr_items = []
    for box, (text, score) in ocr_result:
        min_x, min_y, max_x, max_y, cx, cy, w, h = calc_box_info(box)
        ocr_items.append({
            "text": text.strip(),
            "score": score,
            "box": box,
            "min_x": min_x, "min_y": min_y,
            "max_x": max_x, "max_y": max_y,
            "center_x": cx, "center_y": cy,
            "width": w, "height": h,
        })
    return ocr_items


def convert_ser_to_dicts(ser_result):
    ser_items = []
    for res in ser_result:
        min_x, min_y, max_x, max_y, cx, cy, w, h = calc_box_info(res["points"])
        ser_items.append({
            "text": res["transcription"].strip(),
            "bbox": res["bbox"], "box": res["points"], "points": res["points"],
            "min_x": min_x, "min_y": min_y,
            "max_x": max_x, "max_y": max_y,
            "center_x": cx, "center_y": cy,
            "width": w, "height": h,
            "pred": res["pred"], "pred_id": res["pred_id"]
        })
    return ser_items


def determine_layout(lines):
    """
    布局判断，用于营业执照后处理
    """
    min_x = min([l["min_x"] for l in lines])
    max_x = max([l["max_x"] for l in lines])
    min_y = min([l["min_y"] for l in lines])
    max_y = max([l["max_y"] for l in lines])

    width = max_x - min_x
    height = max_y - min_y

    # print("横版" if width > height else "竖版")

    return "横版" if width > height else "竖版"


def get_edges(points):
    top_left, top_right, bottom_right, bottom_left = points

    return {
        'top': [top_left, top_right],
        'right': [top_right, bottom_right],
        'bottom': [bottom_right, bottom_left],
        'left': [bottom_left, top_left]
    }


def compute_x_overlap(edge1, edge2):
    """
    计算两条边界线的X方向重叠比例
    """
    x1_min = min(edge1[0][0], edge1[1][0])
    x1_max = max(edge1[0][0], edge1[1][0])
    x2_min = min(edge2[0][0], edge2[1][0])
    x2_max = max(edge2[0][0], edge2[1][0])

    overlap = min(x1_max, x2_max) - max(x1_min, x2_min)
    if overlap <= 0:
        return 0

    # 用较小边的宽度为分母
    width1 = x1_max - x1_min
    width2 = x2_max - x2_min
    min_width = min(width1, width2)

    return overlap / min_width


def compute_y_overlap(edge1, edge2):
    """
    计算两条边界线的Y方向重叠比例
    """
    y1_min = min(edge1[0][1], edge1[1][1])
    y1_max = max(edge1[0][1], edge1[1][1])
    y2_min = min(edge2[0][1], edge2[1][1])
    y2_max = max(edge2[0][1], edge2[1][1])

    overlap = min(y1_max, y2_max) - max(y1_min, y2_min)
    if overlap <= 0:
        return 0

    # 用较小边的高度为分母
    height1 = y1_max - y1_min
    height2 = y2_max - y2_min
    # height = min(height1, height2)
    height = max(height1, height2)

    return overlap / height


def is_x_overlap(line1, line2, x_overlap_threshold=0.5):
    if line1['center_y'] <= line2['center_y']:
        top_line, bottom_line = line1, line2
    else:
        top_line, bottom_line = line2, line1

    x_overlap_ratio = compute_x_overlap(get_edges(top_line['box'])['bottom'], get_edges(bottom_line['box'])['top'])
    # TODO X 方向重叠的阈值可以调整下，可以大于一个字符的多少比例
    return x_overlap_ratio >= x_overlap_threshold


def is_y_overlap(line1, line2, y_overlap_threshold=0.3):
    if line1['center_x'] <= line2['center_x']:
        left_line, right_line = line1, line2
    else:
        left_line, right_line = line2, line1

    y_overlap_ratio = compute_y_overlap(get_edges(left_line['box'])['right'], get_edges(right_line['box'])['left'])
    return y_overlap_ratio >= y_overlap_threshold


def is_same_line(line1, line2, x_overlap_threshold=0.3, y_overlap_threshold=0.3):
    """判断是否是同一行"""

    if is_x_overlap(line1, line2, x_overlap_threshold):
        return False
    return is_y_overlap(line1, line2, y_overlap_threshold)


def group_items_by_line(ocr_items):
    """
    改进版文本行分组：返回带位置信息的行组
    每行包含：y_center, x_min, x_max, items(text,confidence,bbox)
    """
    if not ocr_items:
        return ocr_items

    lines = []
    for item in ocr_items:
        center_y = item["center_y"]
        min_x = item["min_x"]
        max_x = item["max_x"]

        matched = False
        for line in lines:
            # 允许Y坐标在阈值内且X坐标有重叠视为同一行
            # if (abs(y_center - line['y_center']) <= y_threshold and
            #         not (x_max < line['x_min'] or x_min > line['x_max'])):
            # if abs(center_y - line['center_y']) <= y_threshold:
            # 是否是一行判断逻辑，所有item x不重叠，有一个item y重叠
            if (not any(is_x_overlap(item, item2) for item2 in line['items'])
                    and any(is_y_overlap(item, item2) for item2 in line['items'])):
                line['items'].append(item.copy())
                line['min_x'] = min(line['min_x'], min_x)
                line['max_x'] = max(line['max_x'], max_x)
                # 更新平均Y中心（动态调整）
                line['center_y'] = (line['center_y'] * len(line['items']) + center_y) / (len(line['items']) + 1)
                matched = True
                break

        if not matched:
            lines.append({
                'center_y': center_y,
                'min_x': min_x,
                'max_x': max_x,
                'items': [item.copy()]
            })

    lines.sort(key=lambda ln: ln['center_y'])

    # 每行按X坐标排序
    for line in lines:
        # 住址有多行并列和key匹配到一行的情况
        line['items'].sort(key=lambda x: x['min_x'] + x['min_y'])

    return lines


def fuzzy_match(text, targets, threshold=0.8):
    """
    基于 Levenshtein 编辑距离模糊匹配
    返回：最先匹配到的标准字段名，否则 None
    """
    # targets 为中文，非中文字符替换为空
    text = re.sub(r"[\s\xa0a-zA-Z0-9:：\-_,，]", "", text)
    for tgt in targets:
        # if text.startswith(tgt):
        if text == tgt:
            return tgt, 1.0
    sims = []
    for tgt in targets:
        # sim = fuzz.partial_ratio(text, tgt)
        sim = fuzz.ratio(text[:len(tgt) + 1], tgt)
        sims.append(sim)
    index = np.argmax(sims)
    score = sims[index] / 100
    if score > threshold:
        return targets[index], score
    return None, 0


def get_best_prefix(left_str, right_str):
    max_len = len(left_str)
    if max_len == 0:
        return None

    # 计算所有可能前缀的相似度
    best_ratio = 0
    best_prefix_len = 0
    for i in range(1, max_len + 1):
        current_prefix = left_str[:i]
        ratio = Levenshtein.ratio(current_prefix, right_str)
        if ratio > best_ratio:
            best_ratio = ratio
            best_prefix_len = i

    return left_str[:best_prefix_len]


def match_labels_in_line(line, label_list, threshold=0.8):
    items = line["items"]
    first_text = items[0]['text'].strip()
    matched1, score1 = fuzzy_match(first_text, label_list, threshold=threshold)

    line_text = ''.join([item['text'].strip() for item in items])
    matched2, score2 = fuzzy_match(line_text, label_list, threshold=threshold)
    if score2 > score1:
        return matched2, score2
    else:
        return matched1, score1
