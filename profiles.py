"""Timing and size inputs. Change numbers here, nowhere else.
Sources
  pqm4   : https://github.com/mupq/pqm4/blob/master/benchmarks.md (m4f, cycles)
  P256M4 : https://github.com/Emill/P256-Cortex-M4 (hashing NOT included)
  FIPS204: expected signing repetitions (4.25 for ML-DSA-44, 5.1 for ML-DSA-65)
  FIPS203/204: signature / ciphertext / key sizes
  ASSUMED: not measured. Replace with your own measurement.
"""
CLOCK_HZ = 168e6   # ASSUMED board clock. Cycles / clock = seconds. This is the
                   # biggest lever in the whole study.
DATA_BYTES = 32    # ASSUMED sensor/actuator payload before the signature is added

def mldsa_sign(cmin, cavg, reps):
    """ML-DSA signing retries until a candidate passes, so time is random.
    Model: cycles = cmin + per_retry * (failed attempts).
    reps = mean attempts (FIPS 204), so mean failed attempts = reps - 1.
    Solving cavg = cmin + per_retry*(reps-1) gives per_retry.
    p = chance an attempt succeeds; core.c draws failures from a geometric law."""
    return dict(base=cmin, per_retry=(cavg - cmin) / (reps - 1), p=1 / reps)

def fixed(c):                      # deterministic cost: no retries
    return dict(base=c, per_retry=0.0, p=1.0)

PROFILES = {
  "none":     dict(label="No authentication", sign=fixed(0), verify=0, tag=0),   # baseline
  "ecdsa":    dict(label="ECDSA P-256", sign=fixed(375e3), verify=976e3, tag=64),  # P256M4
  "mldsa44":  dict(label="ML-DSA-44", sign=mldsa_sign(1812557, 3943121, 4.25),
                   verify=1421623, tag=2420),                                       # pqm4
  "mldsa65":  dict(label="ML-DSA-65", sign=mldsa_sign(2918295, 6193171, 5.1),
                   verify=2415944, tag=3309),                                       # pqm4
  # Idea: ML-KEM agrees a session key once, then each message gets a cheap
  # 16-byte HMAC tag. Fast and small, but no per-message proof of who sent it.
  "kem_hmac": dict(label="ML-KEM + HMAC", sign=fixed(8e3), verify=8e3, tag=16),    # ASSUMED
}

# Network models: rate bit/s, payload and header bytes per frame, fixed gap and
# random backoff in seconds. A big signature is split into several frames.
LINKS = {
  "ethernet": dict(label="Ethernet 100M", rate=100e6, payload=1460, over=78, gap=10e-6,  backoff=0.0),
  "wifi":     dict(label="Wi-Fi",         rate=24e6,  payload=1460, over=90, gap=200e-6, backoff=2e-3),
  "canfd":    dict(label="CAN FD",        rate=1.6e6, payload=64,   over=10, gap=20e-6,  backoff=0.0),
  "802154":   dict(label="802.15.4",      rate=250e3, payload=100,  over=33, gap=1e-3,   backoff=2e-3),
}   # ASSUMED link models; no packet loss

# One-time session setup cost for kem_hmac (ML-KEM-768, pqm4 m4fspeed), in cycles.
ML_KEM_768 = dict(keygen=642096, encaps=658754, decaps=707827)