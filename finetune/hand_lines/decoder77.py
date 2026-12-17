"""CPU side of the offline triple-reader benchmark. Handles only checked numeric artifacts."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

if __package__:
    from . import mixture75 as cpu
else:
    import mixture75 as cpu

search = cpu.control
beam = search.ref
check = search.check
BINARY = "33730b552821746250e3421611f8d9b01d3bce9db3f5a7f9332578789cd51ae2"
PRIOR = "f1e04dc0970f91ae12280d6de238811735225911047761ffd4b3780811d27c72"
BOUNDS = "16a6205b3c9f3b7045cfe2db288d7bd12ecf8cdde38aa14d295345a8c7b6d0c6"
SOURCES = {cpu:"7a924b2700cb3bd53a6736bc53533aa9059c83c3872ade3905a8463d4fa4d8a5",
           search:"34acfae2f21124465ecb5bf1fa6876d1b33afd82f4a823a387105123266e46f1",
           search.old:"354b6e1ec78cf05555c431d49e0c6d1121bb006f360fcdc32668f711ab85fa86",
           beam:"424d699c057a20008ba8b4cadb8b32c51f6ca9e3089143d5353e21d5e5648a2a"}


def sources():
    check(all(search.old.digest(m.__file__) == pin for m,pin in SOURCES.items())
          and BINARY == search.LIBRARY and all(os.environ.get(name+"_NUM_THREADS") == "1"
          for name in ("OMP","OPENBLAS","MKL")), "Unexpected source or thread plan")
    return {Path(m.__file__).name:pin for m,pin in SOURCES.items()}


def fingerprint(prior):
    check(type(prior) is search.Prior and prior.hash == prior.fingerprint() == PRIOR
          and prior.bounds_sha256 == sha256(prior.maxima).hexdigest() == BOUNDS, "Changed character prior")
    return dict(prior=prior.hash, bounds=prior.bounds_sha256)


def decoder(fit):
    """Load only the pinned binary from the read-only code mount. No dynamic plug-in path."""
    hashes = sources()
    path = Path(__file__).resolve().with_name("ensemble.so")
    check(path.is_file() and not path.is_symlink() and search.old.digest(path) == BINARY,
          "Unexpected bounded-search library")
    lib = ct.CDLL(str(path))
    p,n = ct.c_void_p,ct.c_size_t
    lib.ensemble16.argtypes = [p,n,n,n]+[p,n]*7+[n,n]
    lib.ensemble16.restype = ct.c_int
    prior = search.Prior(beam.fit_lm(fit))
    proof = dict(sources=hashes, binary=BINARY, python=sys.version.split()[0], numpy=np.__version__,
                 libc=list(platform.libc_ver()), fit=beam.FIT_PIN, **fingerprint(prior))
    return lib, prior, proof


def smoke(lib, prior):
    """Synthetic extreme separation to check calling convention and identical ordered outputs."""
    cases = []
    for steps in (128,192,256):
        z = np.full((4,3,steps,165), -75., np.float32)
        z[:,:,:,0] = 5.
        for i in range(len(z)):
            z[i,:,::24,i+5] = 90.
        z.setflags(write=False)
        ids = cpu.decode(lib,z,prior,4)
        check(ids == [[i+5]*((steps+23)//24) for i in range(len(z))], "CPU search smoke mismatch")
        cases.append(len(ids))
    return sum(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("fit",type=Path)
    engine,table,evidence = decoder(parser.parse_args().fit)
    print(json.dumps(dict(evidence, smoke=smoke(engine,table)), sort_keys=True))
