"""RELIC: revocable entries for language model insertions and corrections.

A network reads a text once and writes a small weight part and the key that opens it
(`relic.hypernetwork`). The ledger keeps the parts of one frozen model (`relic.ledger`).

`names` finds a subject in a text, `relations` compares two prompts about it, `store` holds the
frozen model, `training` trains the part of a fact the network could not write, `adapters` is the
stored form of a part and `metrics` the shared readings. The systems before this one are in
archive/relic/.
"""

__version__ = "0.4.0"
