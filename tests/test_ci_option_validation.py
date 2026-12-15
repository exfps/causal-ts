"""String options of CI tests are checked when the test is built."""

import numpy as np
import pytest

from causalts.ci_tests.kci import KCI
from causalts.ci_tests.linsig import LinSig
from causalts.ci_tests.rcot import RCoT

DATA = np.random.default_rng(0).normal(size=(50, 3))

ACCEPTED = {
    KCI: ("hbe", "sw", "perm", "bootstrap"),
    RCoT: ("hbe", "sw", "perm"),
    LinSig: ("hbe", "gamma", "perm"),
}


@pytest.mark.parametrize(
    "cls, bad", [(KCI, "gama"), (KCI, "gamma"), (RCoT, "gamma"), (LinSig, "gama")]
)
def test_unknown_approx_raises(cls, bad):
    with pytest.raises(ValueError, match=f"approx.*{bad!r}"):
        cls(DATA, approx=bad)


@pytest.mark.parametrize(
    "cls, approx", [(cls, a) for cls, values in ACCEPTED.items() for a in values]
)
def test_accepted_approx_constructs(cls, approx):
    assert cls(DATA, approx=approx).approx == approx
