# SPDX-License-Identifier: GPL-3.0-only
"""Recover phones supported by repeated inventory alignments."""





def restore_glides(lex, changes):
    """Realize dictionary labialization using the reader's supported /w/ phone."""
    from inference.frontend.labial import expand
    for word in lex.rounded:
        phones = changes.get(word, lex[word])
        expanded = expand(word, phones, lex)
        if expanded != phones:
            changes[word] = expanded
    # The singular dictionary entry drops intervocalic /r/ retained by the plural.
    if changes.get("squirrel") == ("s", "k", "w", "ɪ", "ə", "l"):
        changes["squirrel"] = ("s", "k", "w", "ɪ", "ɹ", "ə", "l")
