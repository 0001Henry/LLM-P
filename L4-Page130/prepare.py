"""Freeze course excerpts and a separate semantic checklist before inference."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'L4-data/translation_errors.json'


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    rows = json.loads(SOURCE.read_text(encoding='utf-8'))
    specs = [
        (0, 'dev', ['授权', '法院', '政府', '法律.*(笔译|翻译)'], ['资质认证']),
        (2, 'dev', ['维护', '供|用于', '标准化', '数据库'], []),
        (4, 'dev', ['不.*(日期|注明)', '最新', '修改|修订'], []),
        (27, 'dev', ['<usg>', '后文|后面|稍后|随后'], []),
        (6, 'test', ['不连续|非连续', '词元|标记|令牌', '单个|一个', '插入'], []),
        (9, 'test', ['容器', '或', '值', '分类|分类体系', '本体'], []),
        (10, 'test', ['词形.*(没有|无|不具).*表示|(?:没有|无).*表示.*词形', '日期', '序列'], []),
        (11, 'test', ['@lemmaRef', '词条|词汇条目', '词性', '形态', '语法', '特征结构'], []),
        (12, 'test', ['词汇', '结构', '歧义'], []),
        (15, 'test', ['文字|书写', '变体', '字符转写|转字', '一般转写', '语音转写', '规范化'], []),
        (16, 'test', ['语言', '数据类别', '标注内容', 'ISO', '相关'], []),
        (23, 'test', ['只.*(意义|含义)', '直译', '借入语|借用语|借入语言'], []),
        (29, 'test', ['如果|若|当', '源词|词源', '@xml:lang', '<DefRep>', '应|须|必须'], []),
        (31, 'test', ['规范法语|标准法语', '数据库', '记法|表示法|标记法', '转字|转写'], []),
        (33, 'test', ['可选', '不.*句法描述|无需.*句法|没有.*句法', '形态', '语义', '三角'], []),
        (49, 'test', ['并未假定|不假定|未.*假设|不被假定|不认为|不被认为', '话轮单元', '对话行为'], []),
    ]
    data = []
    for n, (index, split, required, forbidden) in enumerate(specs):
        x = rows[index]
        data.append(dict(id=f'T{n+1:02}', split=split, source_index=index,
                         source=x['原始英文句子'], reference=x['正确翻译'],
                         checklist=required, forbidden=forbidden, known_error=x['错误原因']))
    save(ROOT / 'data.json', data)
    save(ROOT / 'provenance.json', dict(source='L4-data/translation_errors.json',
         sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), count=len(rows),
         selection='Fixed purposeful sample: terminology, scope, references, XML and negation; not random.',
         document_identity='Course supplied excerpts; standard number/edition not supplied for every row.'))


if __name__ == '__main__':
    main()
