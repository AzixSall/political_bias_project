import re
import random
from pathlib import Path
from collections import defaultdict
import argparse
import json

# Label -> outlet mapping
OUTLET_TO_BIAS = {
    0: "Liberal",
    1: "Liberal",
    2: "Liberal",
    3: "Liberal",
    4: "Liberal",
    5: "Neutral",
    6: "Conservative",
    7: "Conservative",
    8: "Conservative",
    9: "Conservative",
    10: "Conservative"
}

def read_row_file(path):
    """
    Expect each line: <label><TAB><sentence> or <label><SPACE><sentence>.
    Returns list of (int_label, text).
    """
    examples = []
    with open(path, encoding="utf-8") as f:
        for i, raw in enumerate(f):
            line = raw.strip()
            if not line:
                continue
            # split only on first whitespace/tab
            m = re.split(r'\t| +', line, maxsplit=1)
            if len(m) < 2:
                # malformed line — skip
                continue
            lbl_s, text = m[0], m[1].strip()
            try:
                lbl = int(lbl_s)
            except ValueError:
                # sometimes label and sentence not separated properly: try prefix digits
                m2 = re.match(r'^(\d+)\s*(.*)$', line)
                if m2:
                    lbl = int(m2.group(1))
                    text = m2.group(2).strip()
                else:
                    continue
            if text == "":
                continue
            examples.append((lbl, text))
    return examples

def to_bias_label(examples):
    """
    Convert outlet label to bias label string.
    """
    out = []
    for lbl, text in examples:
        if lbl not in OUTLET_TO_BIAS:
            # skip unknown labels
            continue
        bias = OUTLET_TO_BIAS[lbl]
        out.append((lbl, bias, text))
    return out

def dedupe_keep_first(examples):
    seen = set()
    out = []
    for lbl, bias, text in examples:
        key = text.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((lbl, bias, text))
    return out

def write_jsonl(examples, path):
    with open(path, "w", encoding="utf-8") as f:
        for lbl, bias, text in examples:
            f.write(json.dumps({"outlet": lbl, "bias": bias, "text": text}, ensure_ascii=False) + "\n")

def loso_splits(examples):
    """
    Leave-one-source-out splits (by outlet label).
    returns dict[outlet_label] = (train_list, heldout_list) where lists are (lbl,bias,text)
    """
    by_outlet = defaultdict(list)
    for lbl, bias, text in examples:
        by_outlet[lbl].append((lbl, bias, text))
    splits = {}
    for hold_lbl in by_outlet:
        train = []
        for lbl in by_outlet:
            if lbl == hold_lbl: continue
            train.extend(by_outlet[lbl])
        test = list(by_outlet[hold_lbl])
        splits[hold_lbl] = (train, test)
    return splits

def basic_cleanup(text):
    # minimal normalization: collapse excessive whitespace, trim
    t = re.sub(r'\s+', ' ', text).strip()
    return t

def prepare(in_path, out_jsonl="data_prepared.jsonl", dedupe=True, do_cleanup=True):
    ex = read_row_file(in_path)
    ex = to_bias_label(ex)
    if do_cleanup:
        ex = [(lbl,bias,basic_cleanup(text)) for lbl,bias,text in ex]
    if dedupe:
        ex = dedupe_keep_first(ex)
    write_jsonl(ex, out_jsonl)
    print(f"Prepared {len(ex)} examples -> {out_jsonl}")
    return ex

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inpath", required=True, help="input file path")
    parser.add_argument("--out", dest="out", default="data_prepared.jsonl")
    parser.add_argument("--no-dedupe", dest="dedupe", action="store_false")
    args = parser.parse_args()
    prepare(args.inpath, args.out, dedupe=args.dedupe)
