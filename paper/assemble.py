"""Splice the generated measurement section into the manuscript between markers."""
from pathlib import Path

PAPER = Path(__file__).resolve().parent
BEGIN = '<!-- BEGIN MEASURED'
END = '<!-- END MEASURED -->'


def main():
    manuscript = (PAPER / 'manuscript.md').read_text()
    section = (PAPER / 'measured-results.md').read_text().rstrip() + '\n'
    if manuscript.count(BEGIN) != 1 or manuscript.count(END) != 1:
        raise SystemExit('manuscript.md needs exactly one BEGIN/END pair')
    head, rest = manuscript.split(BEGIN, 1)
    header_line, tail = rest.split('\n', 1)
    _, after = tail.split(END, 1)
    (PAPER / 'manuscript.md').write_text(head + BEGIN + header_line + '\n' + section + END + after)
    print('spliced', len(section.split()), 'words into manuscript.md')


if __name__ == '__main__':
    main()
