import re
from itertools import chain

import numpy as np

from utils.ppocr_struct_utils import fuzzy_match, get_best_prefix, convert_ser_to_dicts, group_items_by_line, match_labels_in_line


class BizLicenseSerParser:
    def __init__(self, ):
        # self.synonyms = defaultdict(list)

        self.synonyms = {
            '信用代码': ['统一社会信用代码', '社会信用代码', '信用代码', '注册号'],
            '公司名称': ['公司名称', '名称'],
            '地址': ['住所', '经营场所', '营业场所'],
            '成立日期': ['成立日期', '注册日期'],
            '标题': ['标题'],
            '法定代表人': ['法定代表人姓名', '法定代表人', '经营者', '负责人', '执行事务合伙人', '投资人'],
            '注册资本': ['注册资本', '出资额'],
            '类型': ['公司类型', '主体类型', '类型'],
            '经营范围': ['经营范围'],
            '营业期限': ['营业期限', '合伙期限'],
            '实收资本': ['实收资本'],
            '组成形式': ['组成形式'],
            '多证合一': ['多证合一'],
            '证照编号': ['证照编号', '编号'],
        }

        self.all_keys = list(chain(*self.synonyms.values()))

        self.field_name_to_label = {
            'Address': '地址',
            'Business': '经营范围',
            'Capital': '注册资本',
            'Name': '公司名称',
            'Period': '营业期限',
            'Person': '法定代表人',
            'RegNum': '信用代码',
            'SetDate': '成立日期',
            'Title': '标题',
            'Type': '类型',
        }

        self.single_line_fields = [
            '营业期限',
            '成立日期',
        ]

    def filter_item_by_angle(self, item, max_angle=15):
        box = item['points']
        pt1, pt2, pt3, pt4 = box
        vector = np.array(pt2) - np.array(pt1)
        angle = np.degrees(np.arctan2(vector[1], vector[0]))
        if abs(angle) < max_angle:
            return False
        else:
            return True

    def clean_ser_items(self, ser_items):
        """
        清理无关项
        比如，市场监督管理的子串，SCJDGL的子串
        """
        pattern = r'^(?i)[a-z]{3,6}$'
        cleaned_items = []
        for item in ser_items:
            text = item['text']
            if len(text) >= 3 and text in '市场监督管理':
                continue
            if re.fullmatch(pattern, text):
                continue
            if self.filter_item_by_angle(item):
                continue

            cleaned_items.append(item)
        return cleaned_items

    def group_items_by_layout(self, ser_items):
        registration_items = [ser_item for ser_item in ser_items if ser_item['pred'] == 'REGISTRATIONAUTHORITY']

        if registration_items:
            registration_item = registration_items[0]
            registration_min_x, registration_min_y, registration_center_y = registration_item["min_x"], registration_item["min_y"], registration_item["center_y"]

            for ser_item in ser_items:
                cx, cy = ser_item["center_x"], ser_item["center_y"]
                if not (cx >= registration_min_x and cy >= registration_min_y):
                    continue
                ser_item['pred'] = 'REGISTRATIONAUTHORITY'
                ser_item['pred_id'] = 29

        from collections import defaultdict
        grouped_blocks = defaultdict(list)
        for ser_item in ser_items:
            ser_pred = ser_item["pred"]
            if ser_pred in ["O", "REGISTRATIONAUTHORITY", "COMPOSINGFORM_KEY", "COMPOSINGFORM_VALUE", "SERIALNUMBER_KEY", "SERIALNUMBER_VALUE"]:
                continue
            elif ser_pred == "TITLE":
                grouped_blocks[ser_pred].append(ser_item)
            else:
                field_name, key_or_value = ser_pred.split('_')
                grouped_blocks[field_name].append(ser_item)
        return grouped_blocks

    def extract_credit_code(self, lines):
        # 信用代码为15(营业执照注册号)位或者18位(统一社会信用代码)
        # 匹配以数字开头的最长字母数字组合
        for i, ln in enumerate(lines):
            text = ln['text'].strip()
            matches = re.findall(r'[0-9][a-zA-Z0-9]{12,}', text)
            if matches:
                return matches[0]
        return None

    def extract_title(self, lines):
        # 抽取标题
        match_info_list = [fuzzy_match(line['text'], ['企业法人营业执照', '营业执照'], threshold=0.7) for line in lines]
        # match_info_list = [(matched_text, score) for matched_text, score in match_info_list if matched_text]
        if match_info_list:
            return max(match_info_list, key=lambda x: x[1])[0]
        return '营业执照'

    def extract_field(self, field_name, lines, match_threshold=0.6):
        field_labels = self.synonyms.get(field_name)

        field_value = ''
        for i, line in enumerate(lines):
            items = line["items"]
            for item in items:
                if item['pred'].endswith('_KEY'):
                    # 去除key中的非中文字符
                    item['text'] = re.sub(r'[^\u4e00-\u9fa5]', '', item['text'])
            line_text = ''.join([item["text"].strip() for item in items])

            matched_label, score = match_labels_in_line(line, field_labels, threshold=match_threshold)
            if matched_label and score > match_threshold:
                best_prefix = get_best_prefix(line_text, matched_label)
                line_text = line_text[len(best_prefix):]

            if i > 1:
                prev_line_items = lines[i - 1]["items"]
                pre_line_height = prev_line_items[-1]['height']
                current_line_height = items[0]['height']
                interline_distance = items[0]['center_y'] - prev_line_items[-1]['center_y']
                if interline_distance / pre_line_height > 2.5:
                    break
            field_value += line_text

        return field_value

    def format_field_value(self, field_value):
        if field_value is None:
            field_value = ''

        field_value = field_value.replace('：', ':')
        field_value = field_value.replace('；', ';')
        field_value = field_value.replace('，', ',')
        field_value = field_value.replace('（', '(')
        field_value = field_value.replace('）', ')')
        field_value = field_value.replace('。', '.')
        field_value = field_value.replace(' ', '')

        return field_value

    def normalize_period(self, result):
        result_value = result['Period']
        result_value = result_value.strip('止')
        result_value = result_value.strip('自')
        if '长期' in result_value or '年月' in result_value or '' == result_value:
            result_value = f'{result["SetDate"]}至长期'
        elif '至*' in result_value:
            result_value = result_value.split('至')[0] + '至长期'
        elif '至年' in result_value:
            result_value = result_value.split('至')[0] + '至长期'

        result['Period'] = result_value
        return result

    def parse(self, ser_res):
        ser_items = convert_ser_to_dicts(ser_res)
        ser_items = self.clean_ser_items(ser_items)

        groups = self.group_items_by_layout(ser_items)

        grouped_lines = {}
        for field_name, filed_label in self.field_name_to_label.items():
            if filed_label in ['标题', '信用代码']:
                grouped_lines[field_name] = groups[field_name.upper()]
            else:
                grouped_lines[field_name] = group_items_by_line(groups[field_name.upper()])

        result = {}
        for field_name, filed_label in self.field_name_to_label.items():
            lines = grouped_lines[field_name]  # SerPredictor label默认都转了大写
            if filed_label == '标题':
                field_value = self.extract_title(grouped_lines[field_name])
            elif filed_label == '信用代码':
                field_value = self.extract_credit_code(grouped_lines[field_name])
            else:
                field_value = self.extract_field(filed_label, grouped_lines[field_name])

            if field_name in ['Address', 'Business', 'Type', 'Capital']:
                field_value = self.format_field_value(field_value)

            result[field_name] = field_value

        result = self.normalize_period(result)

        return result
