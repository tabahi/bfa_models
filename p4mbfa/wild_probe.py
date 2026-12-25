'''
The boundary probe: WildPhonemes word starts, scored after every validation epoch.

    export ZERZABAR_MODELS=...                       # the same models that labelled the training data
    python p4mbfa/wild_probe.py build                # once per ZerZabar version (yaml: probe_cache)
    python p4mbfa/wild_probe.py score <checkpoint> --langs ur [--half holdout|tune|all]

WildPhonemes (https://doi.org/10.5281/zenodo.24484757) has 1,203 Common Voice clips in 14 languages,
at least one per language group. It is never trained on. TIMIT, which this replaces, is not used in
training or in choosing checkpoints at all, so it stays a clean English test.

## What is scored

WORD starts only. The set's phone boundaries inside words were placed by a BFA model, so scoring
them would reward agreeing with our own older models; its word edges were checked by people. (They
started from the midpoint of BFA and MFA, so some closeness to BFA remains.)

The set's words are read by ZerZabar, as the training labels are, because its phones come from an
older G2P. Score: the share of word starts placed within 25 ms (10, 50) of the reference. A clip
the aligner cannot fit counts as all missed.

Word ends are not scored: before a pause they need a SIL in the sequence, and only the reference
knows where the pauses are. Offering a skippable SIL between all words is no way out: each SIL
collects the onset bonus, the decoder places ~2.5 times as many as there are pauses, and the
models lose 7-10 points of word starts (measured on ma02a, ma04a and mr01a).

## Which clips choose the checkpoint

Every language's speakers are split in two halves. Logged:

    val_wild_acc_25ms           `probe_langs`, TUNE half, the mean over the languages: `ckpt_monitor`
    val_wild_<lang>_acc_25ms    the same half, one language
    val_wild_nobonus_acc_25ms   as the first, without the log-mel onset bonus: the network's own share
    val_wild_holdout_acc_25ms   `probe_langs`, the other half: the number to report
    val_wild_unseen_acc_25ms    `probe_unseen_langs` (left out of the training), all their clips. They
    val_wild_unseen_<lang>_...  are in none of the keys above, so nothing is chosen by them.
'''

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import lightning as L                                                       # noqa: E402
import torch                                                                # noqa: E402
import torch.nn.functional as F                                             # noqa: E402

import zerzabar                                                             # noqa: E402
from p4mbfa import label_space as LS                                        # noqa: E402
from p4mbfa.loss import SIL_CLASS                                           # noqa: E402

TOLERANCES = (10, 25, 50)


def default_cache():
    return f"tmp/data/wild_probe_zz{zerzabar.__version__}.json"


# ----------------------------------------------------------------------------- building

def _halves(rows):
    '''Clip id -> 'tune' / 'holdout'. Alternates over a language's speakers: no speaker is in both.'''
    speakers = defaultdict(list)
    for r in rows:
        speakers[r['speaker']].append(r['clip_id'])
    return {c: ('tune', 'holdout')[i % 2]
            for i, s in enumerate(sorted(speakers)) for c in speakers[s]}


def build(root, out_path=None, device='auto'):
    from p4mbfa.label_gs import make_g2p, phonemize
    out_path = out_path or default_cache()
    with open(os.path.join(root, 'metadata.csv'), encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['included'] == '1']
    g2p, clips = make_g2p(device), []
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r['bfa_lang']].append(r)
    for lang, rs in sorted(by_lang.items()):
        half = _halves(rs)
        for r in rs:
            with open(os.path.join(root, r['label_json_path']), encoding='utf-8') as f:
                ref = json.load(f)
            words = [w['word'] for w in ref['words']]
            d = phonemize(g2p, words, lang)
            gold, k = [[] for _ in words], 0
            for w, n in zip(d['word_num'], d['gold_ph_count']):
                gold[w] += d['gold_ph'][k:k + n]
                k += n
            silent = [w for w, g in zip(words, gold) if not g]
            if silent:
                raise ValueError(f"{r['clip_id']}: ZerZabar reads nothing for {silent}")
            clips.append({'clip_id': r['clip_id'], 'lang': lang, 'half': half[r['clip_id']],
                          'audio': os.path.join(root, r['audio_path']), 'gold_ph': gold,
                          'words': words, 'starts': [w['start'] for w in ref['words']]})
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'source': root, 'g2p_version': zerzabar.__version__, 'clips': clips}, f,
                  ensure_ascii=False)
    print(f"Wrote {len(clips)} clips, {len(by_lang)} languages to {out_path}")


# ----------------------------------------------------------------------------- loading

def load_cache(path, lang_group, langs):
    '''The clips of `langs`, with `seq`: their words in the local tokens of `lang_group`.'''
    if not os.path.exists(path):
        raise FileNotFoundError(f"no probe cache at {path}. Build it: python p4mbfa/wild_probe.py build")
    with open(path, encoding='utf-8') as f:
        cache = json.load(f)
    if cache['g2p_version'] != zerzabar.__version__:
        raise ValueError(f"{path} was built with ZerZabar {cache['g2p_version']}, installed is "
                         f"{zerzabar.__version__}. Build it again and set probe_cache.")
    have = {c['lang'] for c in cache['clips']}
    for lang in langs:
        if lang not in have:
            raise ValueError(f"probe language {lang!r} is not in WildPhonemes: {sorted(have)}")
        if not LS.is_member(lang, lang_group):
            raise ValueError(f"probe language {lang!r} is not in lang_group {lang_group!r}")
    out = []
    for c in cache['clips']:
        if c['lang'] in langs:
            gold = [t for g in c['gold_ph'] for t in g]
            out.append({**c, 'seq': LS.to_local(gold, c['lang'], lang_group)['local_ph']})
    return out


def _audio(path, sample_rate):
    import soundfile
    wav, sr = soundfile.read(path, dtype='float32')
    if sr != sample_rate or wav.ndim != 1:
        raise ValueError(f"{path}: expected mono {sample_rate} Hz")
    wav = torch.from_numpy(wav)
    rms = wav.pow(2).mean().sqrt()              # exactly `SegmentsCollator._rms_normalize`
    return wav / rms if rms > 0 else wav


# ----------------------------------------------------------------------------- scoring

def start_errors(clip, detail, ms):
    '''|predicted - reference| in ms per word start; inf where the aligner gave nothing.'''
    if not detail:
        return [float('inf')] * len(clip['starts'])
    # The decoder pads the sequence with SIL and may skip any SIL, but never a phone.
    at = [t for p, t in zip(detail['phones'], detail['refined']) if p != SIL_CLASS]
    if len(at) != len(clip['seq']):
        raise ValueError(f"{clip['clip_id']}: {len(at)} aligned phones for {len(clip['seq'])}")
    errors, k = [], 0
    for start, g in zip(clip['starts'], clip['gold_ph']):
        errors.append(abs(at[k] * ms - 1000 * start))
        k += len(g)
    return errors


@torch.no_grad()
def clip_errors(model, clips, batch_size=32, nobonus=True):
    '''Per clip: (word start errors, the same without the onset bonus or None).'''
    device = next(model.parameters()).device
    lf = model.loss_fn
    was_training = model.training
    model.eval()
    order = sorted(range(len(clips)), key=lambda i: len(clips[i]['seq']))   # less padding
    out = [None] * len(clips)
    try:
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            wavs = [_audio(clips[i]['audio'], model.sample_rate) for i in idx]
            seqs = [torch.tensor(clips[i]['seq'], dtype=torch.long) for i in idx]
            pad = torch.nn.utils.rnn.pad_sequence
            lens = torch.tensor([len(q) for q in seqs], device=device)
            spec = model.calc_spec_len(torch.tensor([len(w) for w in wavs], device=device))
            logits, _, _, _, flux = model.encode_clip(
                pad(wavs, batch_first=True).unsqueeze(1).to(device),
                max_frames=int(spec.max()), return_flux=True)
            lp = F.log_softmax(logits.float(), dim=2)
            spec = spec.clamp(max=lp.shape[1])
            seq = pad(seqs, batch_first=True).to(device)
            bonus = lf.bonus_weight
            full = model.align_batch(lp, seq, lens, spec, flux=flux if bonus else None)
            bare = full if nobonus else [None] * len(idx)
            if bonus and nobonus:
                lf.bonus_weight = 0.0
                try:
                    bare = model.align_batch(lp, seq, lens, spec)
                finally:
                    lf.bonus_weight = bonus
            for j, i in enumerate(idx):
                out[i] = tuple(None if d is None else start_errors(clips[i], d, model.ms_per_frame)
                               for d in (full[j], bare[j]))
    finally:
        model.train(was_training)
    return out


def summarise(clips, errors, which=0):
    '''Per language {metric: value}, and their mean over the languages under None.'''
    by_lang = defaultdict(list)
    for c, e in zip(clips, errors):
        by_lang[c['lang']] += e[which]
    out = {}
    for lang, errs in sorted(by_lang.items()):
        errs = sorted(errs)
        out[lang] = {f'acc_{t}ms': 100 * sum(e <= t for e in errs) / len(errs) for t in TOLERANCES}
        out[lang]['median_err'] = min(errs[len(errs) // 2], 1000.0)     # finite if half are missed
    if out:
        out[None] = {k: sum(v[k] for v in out.values()) / len(out) for k in next(iter(out.values()))}
    return out


class WildProbe(L.Callback):
    '''Scores the word starts at the end of every validation epoch.'''

    def __init__(self, cache_path, lang_group, langs, unseen_langs=(), batch_size=32,
                 every_n_epochs=1):
        super().__init__()
        langs, unseen = list(langs), list(unseen_langs or ())
        if not langs:
            raise ValueError("probe_langs is empty")
        if set(langs) & set(unseen):
            raise ValueError(f"in both probe_langs and probe_unseen_langs: {set(langs) & set(unseen)}")
        # Loaded here, so a missing or outdated cache fails before the training starts.
        self.clips = load_cache(cache_path, lang_group, langs + unseen)
        self.unseen = set(unseen)
        self.batch_size = int(batch_size)
        self.every_n_epochs = max(1, int(every_n_epochs))

    def results(self, model):
        errors = clip_errors(model, self.clips, self.batch_size)

        def part(keep, which=0):
            pairs = [(c, e) for c, e in zip(self.clips, errors) if keep(c)]
            return summarise([c for c, _ in pairs], [e for _, e in pairs], which)

        def seen(half):
            return lambda c: c['lang'] not in self.unseen and c['half'] == half

        out = {}
        for prefix, scores in (('', part(seen('tune'))), ('holdout_', part(seen('holdout'))),
                               ('nobonus_', part(seen('tune'), 1)),
                               ('unseen_', part(lambda c: c['lang'] in self.unseen))):
            for lang, metrics in scores.items():
                if lang is None:
                    out.update({prefix + k: v for k, v in metrics.items()})
                elif prefix in ('', 'unseen_'):
                    out[f'{prefix}{lang}_acc_25ms'] = metrics['acc_25ms']
        return out

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or int(trainer.current_epoch) % self.every_n_epochs:
            return
        res = self.results(pl_module)
        # On EVERY rank: a ModelCheckpoint cannot monitor a metric its rank does not have.
        for k, v in res.items():
            pl_module.log(f'val_wild_{k}', float(v), prog_bar=(k == 'acc_25ms'),
                          on_step=False, on_epoch=True, sync_dist=True)
        if getattr(pl_module, 'main_node', True):
            print(f"[probe] epoch {trainer.current_epoch}: word starts within 25 ms: "
                  f"tune {res['acc_25ms']:.2f} (no bonus {res['nobonus_acc_25ms']:.2f}), "
                  f"holdout {res['holdout_acc_25ms']:.2f}"
                  + (f", unseen {res['unseen_acc_25ms']:.2f}" if self.unseen else ""))
            print("[probe]   " + ", ".join(f"{k[:-9]} {v:.1f}" for k, v in res.items()
                                           if k.count('_') >= 2 and k.endswith('_acc_25ms')
                                           and k not in ('nobonus_acc_25ms', 'holdout_acc_25ms',
                                                         'unseen_acc_25ms')))


def score(ckpt_path, cache_path, langs, half, batch_size=32):
    from argparse import Namespace

    from p4mbfa.trainer import ComposedModel
    saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)['hyper_parameters']
    hp = Namespace(**{**saved, 'reset_fine_heads': False})
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ComposedModel.load_from_checkpoint(ckpt_path, hp=hp, map_location=device)
    clips = [c for c in load_cache(cache_path or default_cache(), hp.lang_group, langs)
             if half in ('all', c['half'])]
    errors = clip_errors(model, clips, batch_size)
    for which, name in enumerate(('decoder', 'no onset bonus')):
        print(f"{name}, {half} half, {len(clips)} clips")
        for lang, m in summarise(clips, errors, which).items():
            print(f"  {lang or 'mean':5s}" + "".join(f"  {k} {v:6.2f}" for k, v in m.items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--root', default=None, help='default: wildphonemes in .local_paths.yaml')
    b.add_argument('--out', default=None)
    s = sub.add_parser('score')
    s.add_argument('checkpoint')
    s.add_argument('--langs', nargs='+', required=True)
    s.add_argument('--half', choices=('holdout', 'tune', 'all'), default='holdout')
    s.add_argument('--cache', default=None)
    a = ap.parse_args()
    if a.cmd == 'build':
        from local_paths import get_path
        build(a.root or get_path('wildphonemes'), a.out)
    else:
        score(a.checkpoint, a.cache, a.langs, a.half)
