"""The Rust engine, for ``engine="rust"``.

The wheel of this platform can bring its library; otherwise ``engines/rust/build.py`` builds it in
a source checkout.
"""

from pathlib import Path

from jaxgsa._engines._adapters import Kernels
from jaxgsa._engines._loader import library_path, load_library

_LIBRARY = library_path(Path(__file__).parent)
_LIB = load_library(_LIBRARY)
_KERNELS = Kernels(_LIB)

scan = _KERNELS.scan
spread = _KERNELS.spread
draw_rows = _KERNELS.draw_rows
split_seed = _KERNELS.split_seed
classes = _KERNELS.classes
bins = _KERNELS.bins
intervals = _KERNELS.intervals
point = _KERNELS.point
bootstrap = _KERNELS.bootstrap
draws = _KERNELS.draws
borgonovo = _KERNELS.borgonovo
pce = _KERNELS.pce
basis = _KERNELS.basis
pce_fit = _KERNELS.pce_fit
hdmr_basis = _KERNELS.hdmr_basis
hdmr_fit = _KERNELS.hdmr_fit
hdmr = _KERNELS.hdmr
hsic = _KERNELS.hsic
near_ties = _KERNELS.near_ties
vkoga_cv = _KERNELS.vkoga_cv
vkoga_fit = _KERNELS.vkoga_fit
vkoga_eval = _KERNELS.vkoga_eval
ot = _KERNELS.ot
ot1d = _KERNELS.ot1d
rank = _KERNELS.rank
pawn = _KERNELS.pawn
morris = _KERNELS.morris
efast = _KERNELS.efast
dgsm = _KERNELS.dgsm
kucherenko = _KERNELS.kucherenko
