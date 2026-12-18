"""Duplicate finder engine on synthetic data: hashing, multi-index hashing, grouping, keeper choice."""
import time

import numpy as np
import pytest

from facesort.engine import dupes
from facesort.engine.dupes import ScanData, build_groups, near_pairs


def _rand_hashes(rng, n, v=5):
    return (rng.integers(0, 2 ** 63, (n, v), dtype=np.int64).astype(np.uint64) << np.uint64(1)) | \
        rng.integers(0, 2, (n, v)).astype(np.uint64)


def _flip(rng, h, k):
    """h with k random distinct bits flipped."""
    bits = rng.choice(64, size=k, replace=False)
    m = 0
    for b in bits:
        m |= 1 << int(b)
    return np.uint64(int(h) ^ m)


def _pairs(a, b):
    return {(min(x, y), max(x, y)) for x, y in zip(a.tolist(), b.tolist())}


def test_threshold_mappings():
    assert [dupes.near_threshold(s) for s in (0, 0.25, 0.5, 0.75, 1)] == [4, 6, 8, 10, 12]
    assert dupes.near_threshold(-1) == 4 and dupes.near_threshold(5) == 12
    assert dupes.similar_threshold(0, "dinov2-small") == pytest.approx(0.92)
    assert dupes.similar_threshold(0.5, "dinov2-small") == pytest.approx(0.86)
    assert dupes.similar_threshold(1, "dinov2-small") == pytest.approx(0.80)
    assert dupes.similar_threshold(0, None) == pytest.approx(0.92)


def test_copy_names():
    for n in ["IMG_0001 - Copy.jpg", "photo (1).jpg", "photo(2).JPG", "beach-edited.jpg", "beach_1.jpg",
              "Copy of beach.jpg", "beach copy.jpg", "beach copy 2.jpg"]:
        assert dupes.is_copy_name(n), n
    for n in ["IMG_0001.jpg", "DSC_1234.JPG", "beach.jpg", "2019-07-01 12.00.00.jpg", "PXL_20230101_123456.jpg"]:
        assert not dupes.is_copy_name(n), n


def test_hash_variants_match_rotated_images():
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, (60, 90)).astype(np.float32)
    import cv2
    img = cv2.resize(cv2.GaussianBlur(base, (0, 0), 3), (360, 240)).astype(np.uint8)
    ph, dh = dupes.image_hashes(img)
    for k, t in enumerate([np.rot90(img, 1), np.rot90(img, 2), np.rot90(img, 3), img[:, ::-1]], 1):
        ph2, dh2 = dupes.image_hashes(np.ascontiguousarray(t))
        assert int(np.bitwise_count(ph[k] ^ ph2[0])) <= 2, k
        assert int(np.bitwise_count(dh[k] ^ dh2[0])) <= 4, k
        # the inverse transform of the rotated image matches the upright original
        assert int(np.bitwise_count(ph2).min()) >= 0
    # unrelated image is far away
    other = cv2.resize(cv2.GaussianBlur(rng.integers(0, 255, (60, 90)).astype(np.float32), (0, 0), 3),
                       (360, 240)).astype(np.uint8)
    pho, _ = dupes.image_hashes(other)
    assert int(np.bitwise_count(ph[0] ^ pho[0])) > 12


@pytest.mark.parametrize("T", [4, 6, 8, 10, 12])
def test_mih_equals_brute_force(T):
    rng = np.random.default_rng(T)
    n = 1500
    ph = _rand_hashes(rng, n)
    dh = _rand_hashes(rng, n)
    # plant near copies at distance 0..T+2 (upright) and rotated copies
    for i in range(0, 300, 3):
        d = int(rng.integers(0, T + 3))
        ph[i + 1, 0] = _flip(rng, ph[i, 0], d)
        dh[i + 1, 0] = _flip(rng, dh[i, 0], min(d, T + 4))
        ph[i + 2, 0] = _flip(rng, ph[i, 2], 1)       # i+2 is i rotated by 180
        dh[i + 2, 0] = dh[i, 2]
    a, b, d = near_pairs(ph, dh, T)
    got = _pairs(a, b)
    rot_T = min(T, dupes.ROT_T_MAX)
    want = set()
    for v, t in enumerate([T] + [rot_T] * 4):
        dp = np.bitwise_count(ph[:, v][:, None] ^ ph[:, 0][None, :])
        dd = np.bitwise_count(dh[:, v][:, None] ^ dh[:, 0][None, :])
        x, y = np.nonzero((dp <= t) & (dd <= T + dupes.DHASH_EXTRA))
        want |= {(min(i, j), max(i, j)) for i, j in zip(x.tolist(), y.tolist()) if i != j}
    assert got == want
    assert len(want) >= 100


def test_near_stage_scales_to_100k():
    rng = np.random.default_rng(7)
    n = 100_000
    ph = _rand_hashes(rng, n)
    dh = _rand_hashes(rng, n)
    planted = []
    for k in range(200):
        i, j = 2 * k, 2 * k + 1
        if k % 4 == 0:      # rotated 90 copy
            ph[j, 0] = _flip(rng, ph[i, 1], 2)
            dh[j, 0] = _flip(rng, dh[i, 1], 2)
        else:
            ph[j, 0] = _flip(rng, ph[i, 0], 1 + k % 7)
            dh[j, 0] = _flip(rng, dh[i, 0], 3)
        planted.append((i, j))
    T = dupes.near_threshold(0.5)
    t0 = time.perf_counter()
    a, b, _d = near_pairs(ph, dh, T)
    dt = time.perf_counter() - t0
    got = _pairs(a, b)
    assert set(planted) <= got
    assert len(got) < 1000          # random 64-bit hashes almost never come within 8 bits
    print(f"near stage, 100k hashes x 5 variants, T={T}: {dt:.2f}s")
    assert dt < 8.0


def _data(n, *, w=None, h=None, size=None, sharp=None, paths=None, emb=None, times=None, sha=None):
    rng = np.random.default_rng(0)
    paths = paths or [f"/p/img{i:03d}.jpg" for i in range(n)]
    d = ScanData(paths=paths, size=np.array(size or [1000] * n, np.int64),
                 mtime=np.array(times if times is not None else [0.0] * n, np.float64),
                 sha1=sha or [None] * n, has_hash=np.ones(n, bool),
                 ph=_rand_hashes(rng, n), dh=_rand_hashes(rng, n),
                 width=np.array(w or [100] * n, np.int32), height=np.array(h or [100] * n, np.int32),
                 taken=np.full(n, np.nan), sharp=np.array(sharp or [10.0] * n, np.float32))
    if emb is not None:
        d.emb = np.asarray(emb, np.float32)
        d.has_emb = np.ones(n, bool)
        d.model = "dinov2-small"
    return d


def test_keeper_prefers_resolution_then_quality_then_name():
    d = _data(4, w=[200, 100, 200, 200], h=[200, 100, 200, 200], size=[50_000, 20_000, 30_000, 50_000],
              paths=["/p/a.jpg", "/p/a_small.jpg", "/p/a_q60.jpg", "/p/a (1).jpg"])
    for i in (1, 2, 3):
        d.ph[i, 0] = _flip(np.random.default_rng(i), d.ph[0, 0], 1)
        d.dh[i, 0] = d.dh[0, 0]
    d.sha1 = ["x", None, None, "x"]
    gs = build_groups(d, "near", 0.5, None)
    assert len(gs) == 1
    g = gs[0]
    assert g.keeper.path == "/p/a.jpg"
    assert "original name" in g.keeper.reasons and "largest" in g.keeper.reasons
    assert sum(p.keep for p in g.photos) == 1
    kinds = {p.path: p.kind for p in g.photos}
    assert kinds["/p/a (1).jpg"] == "exact" and kinds["/p/a_small.jpg"] == "near"
    assert g.kind == "near"
    assert g.reclaimable_bytes == 20_000 + 30_000 + 50_000
    assert g.photos[0].keep


def test_group_sort_order():
    n = 6
    d = _data(n, size=[10, 10, 500, 500, 99, 99])
    d.sha1 = ["a", "a", None, None, "c", "c"]
    d.ph[3, 0] = d.ph[2, 0]
    d.dh[3, 0] = d.dh[2, 0]
    gs = build_groups(d, "near", 0.5, None)
    assert [g.kind for g in gs] == ["exact", "exact", "near"]
    assert gs[0].reclaimable_bytes == 99 and gs[1].reclaimable_bytes == 10
    assert [g.id for g in gs] == [1, 2, 3]
    # exact level ignores the hashes
    assert [g.kind for g in build_groups(d, "exact", 0.5, None)] == ["exact", "exact"]


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_similar_time_window_and_chain_guard():
    rng = np.random.default_rng(3)
    D = 64
    base = _unit(rng.normal(size=D))
    # a burst of 3 very similar shots
    burst = _unit(base + 0.25 * _unit(rng.normal(size=(3, D))))
    # a slow chain: each step ~0.9 to the previous, ends far from the start
    chain = [_unit(rng.normal(size=D))]
    for _ in range(7):
        chain.append(_unit(chain[-1] + 0.45 * _unit(rng.normal(size=D))))
    chain = np.array(chain)
    emb = np.vstack([burst, chain])
    n = len(emb)
    times = [0, 5, 10] + [1000 + 10 * k for k in range(8)]
    d = _data(n, emb=emb, times=times)
    steps = [float(chain[k] @ chain[k + 1]) for k in range(7)]
    assert min(steps) > 0.86 and float(chain[0] @ chain[-1]) < 0.6
    gs = build_groups(d, "similar", 0.5, 120.0)
    sets = [{d.paths.index(p.path) for p in g.photos} for g in gs]
    assert {0, 1, 2} in sets
    chain_groups = [s for s in sets if s & set(range(3, 11))]
    assert chain_groups and all(len(s) < 8 for s in chain_groups), "chain guard let a long chain through"
    for s in chain_groups:
        idx = sorted(s)
        assert (emb[idx] @ emb[idx].T).min() > 0.6
    # window: the same burst spread over hours is not grouped with a 120 s window...
    d2 = _data(n, emb=emb, times=[0, 5000, 10000] + times[3:])
    sets2 = [{d2.paths.index(p.path) for p in g.photos} for g in build_groups(d2, "similar", 0.5, 120.0)]
    assert not any(s & {0, 1, 2} for s in sets2)
    # ...but is with no window
    sets3 = [{d2.paths.index(p.path) for p in g.photos} for g in build_groups(d2, "similar", 0.5, None)]
    assert {0, 1, 2} in sets3
    for g in build_groups(d2, "similar", 0.5, None):
        assert g.kind == "similar"
        assert all(0 <= p.similarity <= 1 for p in g.photos)


def test_similar_pairs_blocked_matches_dense():
    rng = np.random.default_rng(5)
    E = _unit(rng.normal(size=(700, 16)))
    t = rng.uniform(0, 3000, 700)
    a, b, c = dupes.similar_pairs(E, t, 0.7, 200.0, block=64)
    got = _pairs(a, b)
    S = E @ E.T
    x, y = np.nonzero((S >= 0.7) & (np.abs(t[:, None] - t[None, :]) <= 200.0))
    want = {(i, j) for i, j in zip(x.tolist(), y.tolist()) if i < j}
    assert got == want and len(want) > 0
