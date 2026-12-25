'''
The label space of the `ph_head`: one language group's local tokens, or all of gold.

A yaml's `lang_group` is one of ZerZabar's language groups ('latin', 'abjad', ...), or 'fallback':
the 270 gold tokens themselves, for a model of every language. The name is ZerZabar's own: its
fallback model writes gold tokens, too. Every list is read from ZerZabar; none is kept here.
'''

from zerzabar import lang_group_inventory as LGI
from zerzabar import phoneme_inventory_gold as PI

FALLBACK = 'fallback'


def known_groups():
    return [*LGI.list_all_lang_groups, FALLBACK]


def tokens(lang_group):
    '''Token index -> phoneme string.'''
    return list(PI.TOKENS if lang_group == FALLBACK else LGI.tokens(lang_group))


def group_of(lang):
    '''The language's group, or None: only the fallback model reads it (as, mr, ne, te ...).'''
    try:
        return LGI.lang_group_of(lang)
    except KeyError:
        return None


def is_member(lang, lang_group):
    return lang_group == FALLBACK or group_of(lang) == lang_group


def to_local(gold_ph, lang, lang_group, gold_ph_count=None):
    '''
    `LGI.to_local`, or for 'fallback' the same dict with the gold indices unchanged.

    `n_folded` differs: nothing can fold in gold, so there it counts the <unk>s that ZerZabar
    itself wrote (a sound outside gold). `max_fold_frac` then drops clips it could not read.
    '''
    if lang_group != FALLBACK:
        return LGI.to_local(gold_ph, lang, gold_ph_count)
    unk = PI.TOKEN_INDEX[PI.UNK]
    out = {'lang': lang, 'lang_group': FALLBACK, 'local_ph': list(gold_ph),
           'n_local_ph': PI.N_TOKENS, 'n_gold_ph': PI.N_TOKENS, 'unk': unk,
           'n_folded': sum(1 for g in gold_ph if g == unk),
           'gold_fingerprint': LGI.gold_fingerprint()}
    if gold_ph_count is not None:
        if sum(gold_ph_count) != len(gold_ph):
            raise ValueError(f'gold_ph_count sums to {sum(gold_ph_count)} but gold_ph has '
                             f'{len(gold_ph)} entries')
        out['local_ph_count'] = list(gold_ph_count)
    return out
