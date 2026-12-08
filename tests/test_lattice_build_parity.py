"""Exact lattice snapshots made before batching the geometry operations."""

import hashlib
import itertools
import json
import warnings
from dataclasses import fields, is_dataclass

import numpy as np
import pytest

from ventorum.core.datatypes import Aircraft, ControlSurface, LiftingSurface, SolverSettings, WingSection
from ventorum.geometry.lattice import build_lattice


def _aircraft(kind, deflected):
    """Return geometry in m and angles in rad, with analytic section polars."""
    if kind == "light":
        wing = LiftingSurface(
            name="wing", semi_span=5.5, position=np.array([0., 0., 1.2]),
            sections=[WingSection(y_frac=y / 5.5, chord=c, twist=np.radians(t),
                                  x_le=(1.63 - c) / 4, z_le=y * np.tan(np.radians(1.7)), shape="2412")
                      for y, c, t in [(0, 1.63, 1.5), (2.6, 1.63, 1.5), (5.5, 1.13, -1.5)]],
            controls=[ControlSurface(name="flap", eta_start=0, eta_end=.55, hinge_x_c=.70),
                      ControlSurface(name="aileron", eta_start=.6, eta_end=1, hinge_x_c=.75, symmetric=False)],
        )
        tc = 3.9 / 3.45
        tail = LiftingSurface(
            name="htail", semi_span=3.45 / 2, incidence=np.radians(-2),
            position=np.array([1.63 / 4 + 4.6 - tc / 4, 0., .1]),
            sections=[WingSection(y_frac=f, chord=tc, shape="0012") for f in [0, 1]],
            controls=[ControlSurface(name="elevator", eta_start=.10 / (3.45 / 2), eta_end=1, hinge_x_c=.60)],
        )
        fin = LiftingSurface(
            name="vtail", semi_span=1.5, is_symmetric=False, dihedral=np.pi / 2, sweep_le=np.radians(35),
            position=np.array([1.63 / 4 + 4.3 - 1.6 / 4, 0., .1]),
            sections=[WingSection(y_frac=f, chord=c, shape="0012") for f, c in [(0, 1.6), (1, 1.07)]],
            controls=[ControlSurface(name="rudder", eta_start=0, eta_end=1, hinge_x_c=.60)],
        )
        surfaces = [wing, tail, fin]
    else:
        wing = LiftingSurface(
            name="wing", semi_span=4., sweep_le=.23, dihedral=.08,
            sections=[WingSection(y_frac=0., chord=1.7, twist=.03, shape="2412"),
                      WingSection(y_frac=.45, chord=1.3, twist=.01, shape="4412"),
                      WingSection(y_frac=1., chord=.7, twist=-.04, shape="2412")],
        )
        surfaces = [wing]
        if kind == "swept":
            surfaces += [LiftingSurface(
                name="tail", semi_span=1.4, position=np.array([4., 0., .3]),
                sections=[WingSection(y_frac=f, chord=c) for f, c in [(0, .8), (1, .4)]],
            ), LiftingSurface(
                name="fin", semi_span=1.2, is_symmetric=False, dihedral=np.pi / 2, sweep_le=.3,
                position=np.array([3.8, 0., .3]),
                sections=[WingSection(y_frac=f, chord=c) for f, c in [(0, 1.), (1, .4)]],
            )]
        elif kind == "touching":
            wing.controls = [ControlSurface(name="inner", eta_start=0., eta_end=.5, hinge_x_c=.7),
                             ControlSurface(name="outer", eta_start=.5, eta_end=1., hinge_x_c=.7,
                                            symmetric=False)]
        else:
            wing.controls = [ControlSurface(name="flap", eta_start=.2, eta_end=.85, hinge_x_c=.713,
                                            symmetric=False)]
    if deflected:
        for si, surface in enumerate(surfaces):
            for ci, control in enumerate(surface.controls):
                control.deflection = np.radians((1 if ci == 0 else -1) * (9 - si))
    return Aircraft(surfaces=surfaces)


CASES = list(itertools.product(("light", "swept", "touching", "off_node"), (1, 4, 16),
                              ("uniform", "cosine"), (False, True)))


def _build(case):
    kind, n_chord, spacing, deflected = case
    settings = SolverSettings(n_panels=12 if kind == "light" else 5, spacing=spacing, use_symmetry=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lattice = build_lattice(_aircraft(kind, deflected), settings, n_chord=n_chord, chord_spacing=spacing)
    return lattice, [str(w.message) for w in caught]


def _arrays(value, path="lattice"):
    """Include nested arrays in surface slices, frames and geometry caches."""
    if isinstance(value, np.ndarray):
        yield path, value
    elif is_dataclass(value):
        for field in fields(value):
            yield from _arrays(getattr(value, field.name), f"{path}.{field.name}")
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _arrays(value[key], f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _arrays(item, f"{path}.{i}")
    elif hasattr(value, "__dict__"):
        yield from _arrays(vars(value), path)


def _checksums(lattice, emitted):
    arrays = hashlib.sha256()
    for name, value in _arrays(lattice):
        arrays.update(name.encode())
        arrays.update(str(value.shape).encode())
        arrays.update(value.dtype.str.encode())
        arrays.update(value.tobytes())
    metadata = {key: getattr(lattice, key) for key in
                ("control_info", "join_warnings", "mesh_notes", "mesh_warnings") if hasattr(lattice, key)}
    metadata["emitted"] = emitted
    return arrays.hexdigest(), hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


# Generated from the scalar implementation. Each digest covers every array,
# including its path, shape and dtype. The second digest covers control data
# and warning text in its original order.
REFERENCE = {
    ('light', 1, 'uniform', False): (
        '884e8d7020de78431a51bb3c349057c33c15f7de8e1c2674f7b2d9c96164c473',
        '479361b0049de0052e4ad4a09782e86f1c8ac4f96fa6c408305c3871d2f8cf55',
    ),
    ('light', 1, 'uniform', True): (
        'b296fcc686de32982d6f2ca7aff5e004264dcea764456c527f712553f218c431',
        '6c0ade05ba5c8d6301b0de06056b8aaea80ad155b842113b362344603d3a50fb',
    ),
    ('light', 1, 'cosine', False): (
        'aef160019b3f125528f87c1774aeb769603625615bc1daa84073bb84dc2798e1',
        '8d5785cb34c2947965b618335026bf1ef654276af878f559b144956238fbaadb',
    ),
    ('light', 1, 'cosine', True): (
        'aea28d32c5cdd33c876564051ef10c170ec278b701e5cfd9a3e8a8e4e0dd1021',
        'cd8235c1c753db521d51c47b2f78e314b22eb89e547caa99fc242c906876d8a4',
    ),
    ('light', 4, 'uniform', False): (
        '6df00ffd98c968b928998ba90118d17409eca336cee69c2ef00cc28ae3a5dc79',
        '48603bf6b08e54153f3ee63994c93ea252fbcd274f79e738f64664ef1ee3469b',
    ),
    ('light', 4, 'uniform', True): (
        '0ef4fedf7494805845a2d9466cda93811ed0cf80225fe8c0c9691754642b5864',
        '51cb596644d523d90d72723fb56dce05d18d8f9a7d81588a4873d9dae65b7593',
    ),
    ('light', 4, 'cosine', False): (
        'caef931e359b4375aab2d0c0b950568c1b89fbf674294d939b4d97b14aa1720a',
        '1366a3f4cd19bc0ef5448fbc0648f90aa3c7abb19275e253aca1d941945185b0',
    ),
    ('light', 4, 'cosine', True): (
        'b2fe28e352602d96a5c72d2d23b068efbdc3aef04c1b9b78fc3fd4a79ae9ce24',
        '53cb03c4b446d6e753b62d82e2bd107083ec96129ea717bed13cec01a15af945',
    ),
    ('light', 16, 'uniform', False): (
        '835b0c30969b7566de78300f52b187ade4a27f263fe15f17cc417860f92362be',
        '71a658a5504339da7be37337cef1efed8f274b645d4fe977e40fbfaf63003f38',
    ),
    ('light', 16, 'uniform', True): (
        '6a52d0ac5a143a3513347bde32551fb7e8ab713a36012d73db194df744a6bd8b',
        '7d16e13e5a349d81c0c916c563527435ae74c68ae001ff2d0c21795f8650f672',
    ),
    ('light', 16, 'cosine', False): (
        '5cb6b7410ed8fc8136715d543ba254735e1dcbbac9d4be76879f632987237f34',
        'b0fac62a2e020f8b829431c4c3b215d5417b838e730a86286c06fc2ac859e313',
    ),
    ('light', 16, 'cosine', True): (
        '6c48813b7a008915a0595ed0245df1b27de9674ab022caf6f9d3ab10a845091a',
        '1c6a6337a7196ba3d75881055e532f4a80c22534a3cff8c5696450cac766d99f',
    ),
    ('swept', 1, 'uniform', False): (
        'c2937e6bdefccdf02592932ddca22793e9d8cb7d4ead04f61a1ca35d6c7bdebc',
        '33aa379391fab521b5d22dcc8b2a28ef974c3fb64139cade24b1509fdd13a5e7',
    ),
    ('swept', 1, 'uniform', True): (
        'c2937e6bdefccdf02592932ddca22793e9d8cb7d4ead04f61a1ca35d6c7bdebc',
        '33aa379391fab521b5d22dcc8b2a28ef974c3fb64139cade24b1509fdd13a5e7',
    ),
    ('swept', 1, 'cosine', False): (
        '9ddb592209398a989285d426ac6942aec165c565b10eaedd89067a049aba0e67',
        '33aa379391fab521b5d22dcc8b2a28ef974c3fb64139cade24b1509fdd13a5e7',
    ),
    ('swept', 1, 'cosine', True): (
        '9ddb592209398a989285d426ac6942aec165c565b10eaedd89067a049aba0e67',
        '33aa379391fab521b5d22dcc8b2a28ef974c3fb64139cade24b1509fdd13a5e7',
    ),
    ('swept', 4, 'uniform', False): (
        'e88df35adafafba9e54d30f7437555d79d2ecf4d8d438328f5c1fba375e54360',
        '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ),
    ('swept', 4, 'uniform', True): (
        'e88df35adafafba9e54d30f7437555d79d2ecf4d8d438328f5c1fba375e54360',
        '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ),
    ('swept', 4, 'cosine', False): (
        'd1a283ce63c01c7639d457f472ca0c83703f74cebc1c57e230e8f325a030c032',
        '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ),
    ('swept', 4, 'cosine', True): (
        'd1a283ce63c01c7639d457f472ca0c83703f74cebc1c57e230e8f325a030c032',
        '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ),
    ('swept', 16, 'uniform', False): (
        '4e3fdfa8db2f3df45d64c0339a291ec105fc7d938f84384b3bc83347bcdf7bef',
        '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ),
    ('swept', 16, 'uniform', True): (
        '4e3fdfa8db2f3df45d64c0339a291ec105fc7d938f84384b3bc83347bcdf7bef',
        '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ),
    ('swept', 16, 'cosine', False): (
        '4e7bbb66c3c416af5604a4628dff41b9e65b88c538d7ac303bfb5982371f0c32',
        '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ),
    ('swept', 16, 'cosine', True): (
        '4e7bbb66c3c416af5604a4628dff41b9e65b88c538d7ac303bfb5982371f0c32',
        '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ),
    ('touching', 1, 'uniform', False): (
        '12d1da715e7bae025e6f3c6cbdcd89c70766afb7c766c661bc402ff1872f5045',
        'e6e3b2644304d95ff94f2c7bae92ad6471e6b5e0614e8f316147796762f445b8',
    ),
    ('touching', 1, 'uniform', True): (
        '929bd37a6b8537e4b50b405d31dc992c2fa9d0d6c0be014c63e97ddebf11262a',
        '453143566ac1075162d161d4d5a397f703fa917701a9ae6fbdefb450dfe22468',
    ),
    ('touching', 1, 'cosine', False): (
        '26fca8438de99a5ac44597703acbfb3d6da46d0e6e21a5f44915bda1f1f13ec0',
        '9c93b14f00fcea3f7d08bc0c1dc7b7e47436b8d4916fd300ab77be041a22abba',
    ),
    ('touching', 1, 'cosine', True): (
        '175a4463befa83816aa107bc8e12734578c7780074c091e3a3a076b115e2deb7',
        'c537c9974148d80f1b2b51e6e96ffac03dd7a6bfb633c880b2c6894447ac1ff9',
    ),
    ('touching', 4, 'uniform', False): (
        '5f1791f0794737d1aca30ed3bafac346a3ec8bbce940215878f19d74eb4c6f4e',
        '8115a5faa4d6dad174ca8898bcdf8fca2a7338009a586e4d23bf7514fa6eb639',
    ),
    ('touching', 4, 'uniform', True): (
        'f685094089fe1b8ceb675ee86bb47665eeaa6a5c44de0fc847a98bfe20d6d8ec',
        'bb07a2f7de7f85e24e313a2053c36f46aac1f6d17495e7b9a516cfb55b65b1b1',
    ),
    ('touching', 4, 'cosine', False): (
        '1170e879e1c4e43870b2738eccc0e33266f409fe9563f10d3a3882508ca0864b',
        '4fe46961471f491a20b2893dbfd75d064517e0460fabf2eef7c6441c12ea5ad1',
    ),
    ('touching', 4, 'cosine', True): (
        '399b056f157c8ccae2b4e36b121a316eb3a6dff4fb4716d35c054762b3b2aad8',
        '8ebc2d174e7143b4b65ca034595f256304481bf69ea57b2a3368e7d8b65f970a',
    ),
    ('touching', 16, 'uniform', False): (
        'ded3c3be120e6dba4872bae8c2eff9408a62bf2a5f21265bb599d041924c9a97',
        'b387650ee862377320778a5ad1c996efa5d36b58e4018c09dec5d35b61d3f392',
    ),
    ('touching', 16, 'uniform', True): (
        'a8f47837a7c7f8aa7b973b6fff88d359083365e4f88f7ffd5cd65cfadc51b666',
        'bb48967b373c1171c04a97d6cef7a4fe7df39ca4d3e9aa9cf143ba129ab00922',
    ),
    ('touching', 16, 'cosine', False): (
        'c3a00d0b71bfba7c39181dfae48faa5c82a7af4f9517ce5a84a0b132b5a8fdfe',
        '339f01d7cc8158d99da7d09cb7bc33454ca3dda9c59a4cbbb75304763e51e102',
    ),
    ('touching', 16, 'cosine', True): (
        'fffa46a16c5a02aa3e09fdb966cbf6e88698c36698b2078c8396be1405e5cb4e',
        'd62acec162426dffd539e988bb562d42cd917d79fce60b7d923a3b245b112e3c',
    ),
    ('off_node', 1, 'uniform', False): (
        'dcadf6e4d442d397d2e8984dd45b73156de05181bf03d399cb0f2632549c348a',
        '8d85186580c73c33100e8a6f26a476caf735dfa9581e688699b30104e01aa39c',
    ),
    ('off_node', 1, 'uniform', True): (
        'f174a97f9ef552d807cfc4fe9317da834df060dd5a87de8d9f9f86448df3310b',
        'c7941f99b7b73004e93a6dd4966b569831b85fb9df105bb996e41fb4b7bf7e44',
    ),
    ('off_node', 1, 'cosine', False): (
        '263c3ea0dda7d2e99a14151712f35df584bb90af8512599a4bf69be2fa8ccfae',
        '8d85186580c73c33100e8a6f26a476caf735dfa9581e688699b30104e01aa39c',
    ),
    ('off_node', 1, 'cosine', True): (
        '498a826276151404153b467242306fd00dc4ad13d5b1de180456e6cfd4f3995a',
        'c7941f99b7b73004e93a6dd4966b569831b85fb9df105bb996e41fb4b7bf7e44',
    ),
    ('off_node', 4, 'uniform', False): (
        '27c9655aec4a35c0ab8dd19241e006db97ac7a30e9a512aa4ff1129e0b84dc97',
        '6d33d29a6e36a9017621ab07e223282174745ff639ed816655ef9e5d145c3d80',
    ),
    ('off_node', 4, 'uniform', True): (
        'cd98eb7bd4673d68765719bd32cabff500c6f2e216c283da68b2cd03484002b8',
        '4f7265410febdb18586841b2e6c825ab376b61ee277b683312a1d52ec9a8d8c6',
    ),
    ('off_node', 4, 'cosine', False): (
        'c03494fdb1beb59dd96e970b3dc238ed56959c42d53b66ccaa1c69bd0c4031b1',
        'eb487c11fd4a2ec73635d30d3ee9616ee77b09f42333798a745f632bbe2b1d99',
    ),
    ('off_node', 4, 'cosine', True): (
        '6b3f83873d23af687ab62792a3870bd656f424074bf3d9f4855673fc52589889',
        'fcaa76d9050c45004a59c717c8862fd26fc3c847903f91af422ada6c0063dd0c',
    ),
    ('off_node', 16, 'uniform', False): (
        '8c84693d0abaf3e055bfcbb569cd10498ab35e62804b1534d521fd52aac07856',
        '5fe68d0266fb650b12ddb2de1551effdb2a2eaab921a5de2cb5592ce32a12622',
    ),
    ('off_node', 16, 'uniform', True): (
        '8eb9c149094de7732de17310f1f65345c8009ef4c0b5d8c6f3bd55986b175b76',
        '12c67dcc538459ac1306739e74af647b9bf2013d541a5cd5d8d26f476dc2b61d',
    ),
    ('off_node', 16, 'cosine', False): (
        '70df9088106f2b469cda5b2fbb349edafdfdbb7dac043e20dd82e1c7b3094ac4',
        '9661f38ff362266579045516ea54decb7a17598458cbf8d94d5542f9c0a9efe8',
    ),
    ('off_node', 16, 'cosine', True): (
        'fa5a575ebb400d155906cc9914fbdaa5bf14e5556eeca9c47dd977ff98b0bf87',
        '019c7daa9ec0a6ceed82750bebb05143272cfda913400f49116012eb9a430bad',
    ),
}


@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(map(str, c)))
def test_lattice_build_exact_parity(case):
    lattice, emitted = _build(case)
    assert _checksums(lattice, emitted) == REFERENCE[case]
