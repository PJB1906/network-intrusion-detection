"""Regression test for the float32 host-ID bug found on 2026-12-21 (docs/DEVIATIONS.md D20).

src/stump_scan.py combined the four IPv4 source octets in float32, which merged neighbouring addresses into one
"host" (7 instead of 38 January source hosts). store.source_host_id must keep every address distinct."""
import numpy as np

from src import store


def _ids(addresses):
    ids = np.zeros((len(addresses), len(store.ID_ENC)), np.float32)
    j = store.ID_ENC.index("IPV4_SRC_O1")
    for i, a in enumerate(addresses):
        ids[i, j:j + 4] = [int(o) for o in a.split(".")]
    return ids


def test_source_host_id_keeps_neighbouring_addresses_distinct():
    addresses = [f"59.166.0.{k}" for k in range(10)] + [f"175.45.176.{k}" for k in range(4)] + ["10.40.85.1"]
    ids = _ids(addresses)
    h = store.source_host_id(ids)
    assert h.dtype == np.int64
    assert len(np.unique(h)) == len(addresses)
    assert [store.ip_str(x) for x in h] == addresses
    # the old float32 formula merges them (documents why the fix was needed)
    old = (ids[:, 2] * 2 ** 24 + ids[:, 3] * 2 ** 16 + ids[:, 4] * 2 ** 8 + ids[:, 5]).astype(np.int64)
    assert len(np.unique(old)) < len(addresses)
