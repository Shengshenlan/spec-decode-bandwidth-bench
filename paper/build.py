"""Build the manuscript locally. Never submits or uploads it. See README.md."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
STYLE_URL = 'https://media.mlsys.org/Conferences/MLSYS2025/mlsys2025style.zip'
STYLE_SHA = '04e77090038f78c985154c71f7a57b7fbb2553ddd3e4e62f431ed420ba3768ef'


def style_archive(path):
    if path is None:
        path = Path.home()/'.cache'/'specdecode-paper'/'mlsys2025style.zip'
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            with urllib.request.urlopen(STYLE_URL,timeout=30) as response:
                data=response.read()
            if hashlib.sha256(data).hexdigest()!=STYLE_SHA: raise ValueError('official style archive changed')
            path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=STYLE_SHA: raise ValueError('style SHA mismatch')
    return path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',choices=['mlsys','typst'],default='mlsys')
    p.add_argument('--tectonic',default='tectonic');p.add_argument('--style-zip',type=Path)
    p.add_argument('--out',type=Path,default=PAPER/'paper.pdf')
    p.add_argument('--keep',type=Path,help='copy the TeX intermediates here for inspection')
    args=p.parse_args(); source=PAPER/'manuscript.md'
    text=source.read_text(encoding='utf-8'); common=['pandoc','--from','markdown','--standalone','--number-sections']
    refs=PAPER/'references.bib'
    if refs.exists():
        common += ['--natbib' if args.engine=='mlsys' else '--citeproc','--bibliography','references.bib']
    with tempfile.TemporaryDirectory(prefix='specdecode-build-') as tmp:
        work=Path(tmp); imgs={}
        if refs.exists(): shutil.copyfile(refs,work/'references.bib')
        def local_image(match):
            alt,name=match.groups(); path=(PAPER/name).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file(): raise ValueError(f'invalid local figure: {name}')
            i=len(imgs); ext=path.suffix.lower(); dest=f'figure{i}{ext}'
            if ext=='.svg' and args.engine=='mlsys':
                import typst
                shutil.copy(path,work/dest)
                stub=work/f'figure{i}.typ'; stub.write_text(f'#set page(width: 440pt, height: auto, margin: 0pt)\n#image("{dest}", width: 440pt)',encoding='utf-8')
                dest=f'figure{i}.pdf';typst.compile(str(stub),output=str(work/dest),timestamp=0)
            else: shutil.copy(path,work/dest)
            imgs[name]=dest
            return f'![{alt}]({dest}){{width=100%}}'
        text=re.sub(r'!\[([^\]]*)\]\(([^)\s]+)\)',local_image,text)
        md=work/'manuscript.md';md.write_text(text,encoding='utf-8')
        if args.engine=='mlsys':
            with zipfile.ZipFile(style_archive(args.style_zip)) as bundle:
                for filename in ('mlsys2025.sty','mlsys2025.bst'):
                    (work/filename).write_bytes(bundle.read('mlsys2025style/'+filename))
            subprocess.run(common+['--to','latex','--lua-filter',str(PAPER/'columns.lua'),'--template',str(PAPER/'review-template.tex'),str(md),'-o','paper.tex'],check=True,cwd=work)
            subprocess.run([args.tectonic,'--keep-logs','--keep-intermediates','paper.tex'],check=True,cwd=work)
        else:
            import typst
            subprocess.run(common+['--to','typst','-V','papersize=us-letter','-V','fontsize=10pt','-V','page-numbering=1',str(md),'-o','paper.typ'],check=True,cwd=work)
            typst.compile(str(work/'paper.typ'),output=str(work/'paper.pdf'),timestamp=0)
        if args.keep: shutil.copytree(work,args.keep,dirs_exist_ok=True)
        args.out.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(work/'paper.pdf',args.out)
        print(args.out)


if __name__=='__main__': main()
