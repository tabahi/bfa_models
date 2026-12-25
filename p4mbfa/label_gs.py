'''
Write the .gs.json label files the collator reads, with ZerZabar.

    python p4mbfa/label_gs.py LibriTTS_all [--workers 4] [--devices cuda:0 cuda:1] [--langs en]
                              [--limit N] [--redo]

Takes a `splits.get_splits` source. For every clip it reads `<clip>.srt.json` ({"segments":
[{"start", "end", "text"}]}) and writes `<clip>.gs.json` next to it: ZerZabar's `phonemize_srt`
format, plus

  - `g2p_version` and `heteronyms_auto` in the header. The collator refuses labels from another
    ZerZabar version than the installed one, and this script rewrites exactly those files, so
    after an upgrade run it again. `--redo` rewrites every file; the version does not change
    then, so train once with `regen_cache: true`.
  - a SIL at every pause mark between two words. The aligner may skip any SIL at no cost
    (`sil_skippable: true`), so it only offers a place for a pause, which would otherwise be
    learned as part of the phone next to it. BFA writes them when it aligns, too.

`heteronyms_auto` (a small language model picks the reading of "read", "lead", "tears" from the
sentence) is on for HETERONYMS_AUTO_LANGS. It needs `transformers`.
'''

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import zerzabar                                         # noqa: E402
from zerzabar import phoneme_features as PF             # noqa: E402
from zerzabar import phoneme_inventory_gold as PI       # noqa: E402
from zerzabar import word_segmentation as WS            # noqa: E402
from zerzabar.srt import LANG_KEYS, SEGMENT_KEYS        # noqa: E402

HETERONYMS_AUTO_LANGS = ('en',)
# ZerZabar 0.1.4 and 0.1.5 read "dr" as "drive". LibriTTS has it ~690 times, always the title.
PINS = (('en', 'dr', 'dˈɑktɝ'),)
CHUNK = 256             # files whose unknown words go through the G2P network in one batch

# A pause: closing punctuation at the end of a word (a quote or bracket may follow it), or a dash.
# The marks of other scripts are never inside a word, so they count anywhere.
_PAUSE = re.compile(r'''[,.;:!?…]+(?=["'”’»)\]}]*(?:\s|$|-))|--+|\s-\s|[—–]'''
                    r'|[，。！？；：、،؛؟۔।॥።፣፤፥፦፧։՝។៕;]+')


def make_g2p(device='auto'):
    '''The `zerzabar.G2P` every label of this repo comes from (training and TIMIT probe).'''
    g2p = zerzabar.G2P(device=device, heteronyms_warn=False)
    for lang, word, ipa in PINS:
        g2p.pin(lang, word, ipa)
    return g2p


def split_words(g2p, text, lang):
    '''Text -> words, with '' for a pause between two of them.'''
    lang = g2p.resolve(lang)
    if lang in ('zh', 'zh-Hant'):
        g2p.model(lang)                                 # registers the segmenter's word list
    out = []
    for piece in _PAUSE.sub('\0', text).split('\0'):
        words = WS.segment(piece, lang, lower=False)
        if words:
            out += ([''] if out else []) + words
    return out


def phonemize(g2p, words, lang, heteronyms_auto=None):
    '''`split_words` output -> ZerZabar's result dict, with a SIL in every layer at each ''.'''
    if heteronyms_auto is None:
        heteronyms_auto = g2p.resolve(lang) in HETERONYMS_AUTO_LANGS
    d = g2p.phonemize_words(words, lang, heteronyms_auto=heteronyms_auto).check().to_dict()
    if '' not in words:
        return d
    layers = ('phonemes', 'tone', 'stress', 'length', 'word_num', 'gold_ph_count')
    out = {k: [] for k in (*layers, 'gold_ph', 'gold_phg')}
    number, spoken = {}, 0                              # item -> its index among the words
    for i, w in enumerate(words):
        if w:
            number[i] = spoken
            spoken += 1
    p = g = 0                                           # next phoneme, next gold token
    for i, w in enumerate(words):
        if not w:
            sil = {'phonemes': PI.SIL, 'tone': 0, 'stress': 0, 'length': 0,
                   'word_num': number[i - 1], 'gold_ph_count': 1,
                   'gold_ph': PI.TOKEN_INDEX[PI.SIL], 'gold_phg': PF.GROUPS.get(PI.SIL, 0)}
            for k, v in sil.items():
                out[k].append(v)
            continue
        while p < len(d['phonemes']) and d['word_num'][p] == i:
            for k in layers:
                out[k].append(number[i] if k == 'word_num' else d[k][p])
            n = d['gold_ph_count'][p]
            out['gold_ph'] += d['gold_ph'][g:g + n]
            out['gold_phg'] += d['gold_phg'][g:g + n]
            p, g = p + 1, g + n
    if p != len(d['phonemes']) or g != len(d['gold_ph']):
        raise ValueError(f"layers do not line up with the words: {words}")
    keep = [i for i, w in enumerate(words) if w]
    d.update(out, **{k: [d[k][i] for i in keep] for k in ('words', 'ipa', 'source')},
             heteronyms=[{**h, 'word_num': number[h['word_num']]} for h in d['heteronyms']])
    return d


def is_current(gs_path, heteronyms_auto):
    '''Was this file written by the installed ZerZabar, with the same settings?'''
    try:
        with open(gs_path, encoding='utf-8') as f:
            old = json.load(f)
    except (OSError, ValueError):
        return False
    return (old.get('g2p_version') == zerzabar.__version__
            and old.get('heteronyms_auto') == heteronyms_auto)


def label_files(g2p, items, redo, stats):
    '''items: [(srt path, gs path, lang, audio path)] of one chunk.'''
    todo = []
    for srt_path, gs_path, lang, audio in items:
        code = g2p.resolve(lang)
        auto = code in HETERONYMS_AUTO_LANGS
        if not redo and is_current(gs_path, auto):
            stats['files: already current'] += 1
            continue
        if not os.path.exists(srt_path):
            stats['files: no .srt.json'] += 1
            continue
        with open(srt_path, encoding='utf-8') as f:
            segments = json.load(f)['segments']
        todo.append((gs_path, code, auto, audio, segments,
                     [split_words(g2p, s['text'], code) for s in segments]))
    for code in {t[1] for t in todo}:
        g2p.prefetch([w for t in todo if t[1] == code for ws in t[5] for w in ws if w], code)
    for gs_path, code, auto, audio, segments, split in todo:
        head = g2p.phonemize_words([], code).to_dict()
        out = {'audio_path': audio, 'g2p_version': zerzabar.__version__, 'heteronyms_auto': auto,
               **{k: head[k] for k in LANG_KEYS}, 'segments': []}
        for seg, words in zip(segments, split):
            d = phonemize(g2p, words, code, auto)
            out['segments'].append({'start': seg['start'], 'end': seg['end'], 'text': seg['text'],
                                    **{k: d[k] for k in SEGMENT_KEYS}})
            stats['words'] += len(d['words'])
            stats['pauses (SIL)'] += words.count('')
            stats['tokens unmapped'] += len(d['gold_unmapped'])
            for s in d['source']:
                stats[f'source: {s or "nothing to read"}'] += 1
            for h in d['heteronyms']:
                stats[f"heteronyms: {h['by']}"] += 1
        tmp = f'{gs_path}.{os.getpid()}.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False)
        os.replace(tmp, gs_path)
        stats['files: written'] += 1


_G2P = None


def _start(devices, counter):
    global _G2P
    import torch
    torch.set_num_threads(1)
    with counter.get_lock():
        k = counter.value
        counter.value += 1
    _G2P = make_g2p(devices[k % len(devices)])


def _work(job):
    stats = Counter()
    label_files(_G2P, job[0], job[1], stats)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('data_src')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--devices', nargs='+', default=['auto'])
    ap.add_argument('--langs', nargs='+', default=None, help='only these paths-list codes')
    ap.add_argument('--limit', type=int, default=None, help='clips per split')
    ap.add_argument('--redo', action='store_true', help='rewrite current files too')
    a = ap.parse_args()

    from local_paths import get_path
    from p4mbfa.SegmentsCollator import gs_path_of, resolve_metadata_path
    sys.path.append(get_path('speech_data_manager_paths_manager'))
    import splits
    train, _, val = splits.get_splits(a.data_src, train_limit=a.limit, val_limit=a.limit)
    clips = {p['srt']: p for p in [*train, *(val[0] if val else [])]}
    items = [(resolve_metadata_path(s), gs_path_of(s), p['lang'], p['audio'])
             for s, p in sorted(clips.items()) if not a.langs or p['lang'] in a.langs]
    if not items:
        raise SystemExit('no clip to label')
    jobs = [(items[i:i + CHUNK], a.redo) for i in range(0, len(items), CHUNK)]
    print(f'{len(items)} clips, ZerZabar {zerzabar.__version__}, {a.workers} workers')

    stats, t0, ctx = Counter(), time.time(), mp.get_context('spawn')
    with ctx.Pool(a.workers, _start, (a.devices, ctx.Value('i', 0))) as pool:
        for n, s in enumerate(pool.imap_unordered(_work, jobs), 1):
            stats.update(s)
            if n % 50 == 0 or n == len(jobs):
                done = min(n * CHUNK, len(items))
                print(f'{done}/{len(items)} clips, {done / (time.time() - t0):.0f}/s', flush=True)
    for k in sorted(stats):
        print(f'  {k:32s} {stats[k]:>10d}')
    if a.redo:
        print('--redo: the version is the same, so train once with regen_cache: true')


if __name__ == '__main__':
    main()
