"""Load only the fixed private character model using the previous byte fingerprint.

The numeric file is little-endian and needs no pickle, model repository
code, original examples or untrusted dimension declarations. No arbitrary
weight import. Bootstrapping the artifact still requires the study 61 builder.
"""
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import decoder77 as old
else:
    import decoder77 as old

check,beam,search = old.check,old.beam,old.search
LIMIT = 17140
ROW = 4+8*(search.K-1)


def _local(folder):
    check(folder.resolve()==folder.absolute() and folder.is_dir() and not folder.is_symlink()
          and folder.stat().st_uid==os.getuid() and not folder.stat().st_mode & 0o077
          and not any((p/".git").exists() for p in (folder,*folder.absolute().parents)),
          "Expected private directory outside Git")


def _file(path):
    _local(path.parent)
    check(path.is_file() and not path.is_symlink(),"Expected a direct weight file")
    s = path.stat()
    check(s.st_uid==os.getuid() and not s.st_mode & 0o077 and s.st_nlink==1 and
          s.st_size==ROW*LIMIT, "Unexpected file protection or length")
    raw = path.read_bytes()
    check(len(raw)==s.st_size and sha256(raw).hexdigest()==old.PRIOR,"Unexpected frozen prior")
    return raw


def export(fit,path):
    _local(path.parent)
    old.sources()
    check(sys.byteorder=="little" and not os.path.lexists(path),"Expected a fresh, local weight file")
    lm = beam.fit_lm(fit)
    prior = search.Prior(lm)
    old.fingerprint(prior)
    raw = prior.keys.tobytes()+prior.terms.tobytes()
    check(sha256(raw).hexdigest()==old.PRIOR and 0 < len(raw) <= LIMIT*ROW, "Unexpected weight bytes")
    with open(path,"xb",opener=lambda p,f:os.open(p,f,0o600)) as f:
        f.write(raw)
    check(_file(path)==raw,"Export verification failed")
    return len(raw)


def _views(raw):
    check(sys.byteorder=="little" and type(raw) is bytes and 0 < len(raw) <= ROW*LIMIT
          and len(raw)%ROW==0,"Bad immutable weight bytes")
    n = len(raw)//ROW
    keys = np.frombuffer(raw,"<u4",count=n)
    terms = np.frombuffer(raw,"<f8",offset=n*4).reshape(n,search.K-1)
    check(keys[0]==0 and (keys[1:]>keys[:-1]).all() and keys[-1]<2**24 and
          terms.flags.aligned and np.isfinite(terms).all() and terms.min()>=-1e40 and terms.max()<=1e40,
          "Unexpected key or term")
    for step in (0,8,16):
        shifted = keys>>step
        check(np.logical_or(shifted==0,((shifted&255)>0)&((shifted&255)<search.K)).all(),
              "Unexpected prior history")
    return keys,terms


def _numeric(raw):
    """Reproduce both pinned internal table layouts and recompute all extension maxima."""
    keys,terms = _views(raw)
    table = search.old.Prior.__new__(search.old.Prior)
    table.keys,table.terms = keys,terms
    table.hash = table.fingerprint()
    maxima = np.maximum.reduceat(terms,range(0,search.K-1,search.BLOCK),axis=1)
    bounds = np.column_stack((maxima,maxima.max(axis=1))).tobytes()
    native = search.Prior.__new__(search.Prior)
    for k,v in (("_keys",memoryview(keys).cast("B")),("_terms",memoryview(terms).cast("B")),
                ("_maxima",bounds),("hash",table.hash),("bounds_sha256",sha256(bounds).hexdigest())):
        object.__setattr__(native,k,v)
    return table,native


def _lookup(table,lines,tokens):
    """Reproduce suffix backoff without rerunning training or rounding any FP64 terms."""
    lm = beam.CharacterLM.__new__(beam.CharacterLM)
    lm.classes,lm.lines,lm.tokens = search.K,lines,tokens
    lm._table = {k.to_bytes((k.bit_length()+7)//8,"big"):v
                 for k,v in zip(table.keys.tolist(),table.terms,strict=True)}
    check(len(lm._table)==len(table.keys) and b"" in lm._table and
          all(k[1:] in lm._table for k in lm._table), "Missing suffix")
    return lm


def load(path, *, audit=False):
    """Return a bounded decoder table, or reference, portable and bounded for full review."""
    old.sources()
    table,native = _numeric(_file(Path(path)))
    old.fingerprint(native)
    check(table.hash==native.hash and not any(a.flags.writeable for a in (native.keys,native.terms,native.maxima)),
          "Unexpected table")
    if audit:
        return _lookup(table,11234,474874),table,native
    return native
