#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Audit existing audiobook renders with a shared, text-only UK alignment dictionary."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from inference.frontend.text import WORD
from training.corpus.alignment_io import read_tier


def extend(dictionary,words,folder,run,aliases):
    entries = {}
    for line in dictionary.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if fields:
            entries.setdefault(fields[0].lower(),[]).append(fields[1:])
    missing = sorted(words-entries.keys())
    path = folder/"enriched.dict"
    shutil.copyfile(dictionary,path)
    if not missing:
        return path
    labels = folder/"words.txt"
    labels.write_text("".join(w+"\n" for w in missing))
    extra = folder/"extra.dict"
    run("g2p",labels,"english_uk_mfa",extra,"--num_jobs","1","--quiet")
    covered = set()
    with path.open("a") as output:
        if not dictionary.read_bytes().endswith(b"\n"):
            output.write("\n")
        for line in extra.read_text().splitlines():
            word,*phones = line.split()
            if word not in missing or not phones:
                raise ValueError("Unexpected generated dictionary entry")
            covered.add(word)
            output.write(word+"\t0.99\t0.2\t1.0\t1.0\t"+" ".join(phones)+"\n")
        for word,alias in aliases.items():
            if word in missing:
                for entry in entries[alias]:
                    output.write(word+"\t"+"\t".join(entry[:4])+"\t"+" ".join(entry[4:])+"\n")
                covered.add(word)
    if uncovered:=set(missing)-covered:
        raise ValueError(f"Missing pronunciations for {sorted(uncovered)}")
    print("Extended alignment dictionary for",missing,flush=True)
    return path


def realign(runs,dictionary,output,models,aliases,*,score=True):
    output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(dir=output) as tmp:
        scratch = Path(tmp)
        root = scratch/"mfa"
        root.mkdir()
        (root/"pretrained_models").symlink_to(models.resolve(strict=True))
        def run(*args):
            env = dict(os.environ,MFA_ROOT_DIR=str(root.resolve()),OMP_NUM_THREADS="1")
            env.pop("PYTHONPATH",None)
            subprocess.run(["mfa",*args],check=True,timeout=600,env=env)
        clips = scratch/"input/cori"
        clips.mkdir(parents=True)
        texts = {}
        for folder in runs:
            labels = {p.stem.split("--")[0]:p.read_text() for p in (folder/"synth/cori").glob("*.lab")}
            if not labels or (texts and labels!=texts):
                raise ValueError("Expected the same text inputs across runs")
            texts = labels
            for path in (folder/"clips").glob("*.wav"):
                case,variant = path.stem.split("--")
                dest = clips/path.name
                if dest.exists():
                    if variant!="original" or dest.read_bytes()!=path.read_bytes():
                        raise ValueError(f"Conflicting clip {dest.name}")
                    continue
                shutil.copyfile(path,dest)
                dest.with_suffix(".lab").write_text(texts[case])
        words = set(WORD.findall(" ".join(texts.values()).lower()))
        enriched = extend(dictionary,words,scratch,run,aliases)
        run("align",clips.parent,enriched,"english_mfa",scratch/"aligned","--num_jobs","2",
            "--single_speaker","--clean","--temporary_directory",scratch/"work")
        grids = scratch/"aligned/cori"
        for path in clips.glob("*.wav"):
            grid = grids/path.with_suffix(".TextGrid").name
            if any(p in ("spn","<unk>","unk") for _,_,p in read_tier(grid,"phones")):
                raise ValueError(f"Unresolved phones in {grid.name}")
        if score:
            subprocess.run([sys.executable,"-m","experiments.evaluation.compare_book",
                            clips,grids,output/"result"],check=True)
        shutil.copytree(grids,output/"grids")
        if len(runs)==1 and all((runs[0]/(case+".mid")).exists() for case in texts):
            for case in texts:
                filename = case+".mid"
                target = os.path.relpath((runs[0]/filename).resolve(),output)
                (output/filename).symlink_to(target)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dictionary","models","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--alias",nargs=2,action="append",default=[])
    args = parser.parse_args()
    realign(args.runs,args.dictionary,args.output.resolve(),args.models,dict(args.alias))
