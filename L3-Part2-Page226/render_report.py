"""Convert the Markdown research report into printable HTML for Chromium."""
from pathlib import Path
import sys

from markdown_it import MarkdownIt


IMAGE_ROOT = 'https://raw.githubusercontent.com/0001Henry/LLM-P/main/L3-Part2-Page226/'

STYLE = """
@page { size: A4; margin: 18mm 20mm 17mm;
  @bottom-center { content: counter(page) " / " counter(pages); font: 9pt sans-serif; color: #52636a; }
}
body { color: #172f3d; font: 10.9pt/1.59 'PingFang SC', 'Noto Sans CJK SC', sans-serif; }
h1 { font-size: 22pt; line-height: 1.28; margin: 4mm 0 4mm; }
h2 { color: #255e65; font-size: 16pt; margin: 5mm 0 3.5mm; break-after: avoid; }
h2 ~ h2 { break-before: page; }
h3 { font-size: 12pt; margin: 4mm 0 2mm; break-after: avoid; }
p { margin: 2.7mm 0; orphans: 3; widows: 3; }
a { color: #155b72; }
img { width: 100%; display: block; margin: 3mm 0 1mm; }
table { width: 100%; border-collapse: collapse; font-size: 9.6pt; margin: 3mm 0; }
th, td { border-bottom: 1px solid #d8e1e5; padding: 2mm; text-align: left; vertical-align: top; }
th { background: #eaf2f4; }
tr { break-inside: avoid; }
code { font: .92em 'Menlo', monospace; overflow-wrap: anywhere; }
"""


def main(source, dest):
    parser = MarkdownIt('commonmark', {'html': True}).enable('table')
    tokens = parser.parse(source.read_text(encoding='utf-8'))
    for token in tokens:
        for part in token.children or ():
            if part.type == 'link_open' and not part.attrs.get('href', '').startswith(('https://', 'http://', '#')):
                part.attrs.pop('href', None)
            elif part.type == 'image':
                src = part.attrs['src']
                if src.startswith(IMAGE_ROOT):
                    local = src.removeprefix(IMAGE_ROOT)
                    if (source.parent / local).is_file():
                        part.attrSet('src', local)
    body = parser.renderer.render(tokens, parser.options, {})
    dest.write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                    f'<title>大语言模型后训练的演进</title><base href="{source.parent.as_uri()}/">'
                    f'<style>{STYLE}</style><body>{body}</body></html>', encoding='utf-8')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
