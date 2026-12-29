"""Tests for the Jones (amplitude-level) polarization calculus.

Anchors: the Jones matrix must be consistent with the existing Mueller matrix
(via the shared Jones->Mueller bridge), reproduce the reflectance |r|^2 the field
machinery already validates, and behave correctly for textbook optical elements
(crossed polarizers extinguish; a QWP turns 45 deg linear into circular).
"""

import numpy as np
import pytest

from hyperbolic_optics.fields import FieldProfile
from hyperbolic_optics.jones import Jones, compose_jones
from hyperbolic_optics.mueller import Mueller
from hyperbolic_optics.structure import Structure

_CALCITE = {"type": "Semi Infinite Anisotropic Layer", "material": "Calcite", "rotationY": 90}


def _simple(extra, eps_prism=25.0, angle=30.0):
    structure = Structure()
    structure.execute(
        {
            "ScenarioData": {
                "type": "Simple",
                "incidentAngle": angle,
                "azimuthal_angle": 0.0,
                "frequency": 1460.0,
            },
            "Layers": [{"type": "Ambient Incident Layer", "permittivity": eps_prism}, *extra],
        }
    )
    return structure


def _converting():
    # azimuthally rotated calcite film -> genuine p<->s conversion
    return _simple(
        [
            {
                "type": "Crystal Layer",
                "material": "Calcite",
                "thickness": 1.0,
                "rotationY": 90,
                "rotationZ": 30,
            },
            {"type": "Semi Infinite Isotropic Layer", "permittivity": 1.0},
        ]
    )


class TestJonesMatrix:
    def test_matrix_shape_and_entries(self):
        structure = _converting()
        j = Jones(structure).calculate_jones_matrix()
        assert j.shape == (2, 2)
        # rows = output (p, s), cols = input (p, s); r_ps is p in -> s out
        assert j[0, 0] == complex(structure.r_pp)
        assert j[1, 0] == complex(structure.r_ps)
        assert j[0, 1] == complex(structure.r_sp)
        assert j[1, 1] == complex(structure.r_ss)

    def test_incident_p_intensity_is_reflectance(self):
        """|J @ [1, 0]|² must be the power FieldProfile computes from the fields."""
        structure = _converting()
        jones = Jones(structure)
        jones.set_incident_polarization("linear", angle=0)
        jones.add_optical_component("sample")
        expected = float(FieldProfile(structure).reflectance("p"))
        assert float(jones.get_intensity()) == pytest.approx(expected, abs=1e-12)


class TestCrossPolarizedChannels:
    """Jones and Mueller must put the converted power in the right output channel.

    The package names coefficients input first (r_ps: p in, s out). Swapping the
    off-diagonal Jones elements exchanges the two cross-polarized channels, which
    only shows where p→s and s→p conversion differ -- so the stack is chosen
    to make them differ, and the field solver supplies the truth.
    """

    @staticmethod
    def _stack():
        return _simple(
            [
                {"type": "Isotropic Middle-Stack Layer", "thickness": 1.0, "permittivity": 1.0},
                {"type": "Crystal Layer", "material": "Calcite", "thickness": 1.0,
                 "rotationY": 60, "rotationZ": 35},
                {"type": "Semi Infinite Isotropic Layer", "permittivity": 2.0},
            ]
        )  # fmt: skip

    def test_p_to_s_and_s_to_p_differ_here(self):
        structure = self._stack()
        a, b = abs(complex(structure.r_ps)) ** 2, abs(complex(structure.r_sp)) ** 2
        # 4% apart here; a swap would miss the 1e-9 tolerances below by far more
        assert max(a, b) > 1e-6, "the test needs appreciable conversion"
        assert abs(a - b) > 0.01 * max(a, b), "the test needs unequal conversion"

    @pytest.mark.parametrize("polarization,vector,cross", [("p", [1, 0], 1), ("s", [0, 1], 0)])
    def test_jones_cross_channel_matches_the_fields(self, polarization, vector, cross):
        structure = self._stack()
        jones_matrix = Jones(structure).calculate_jones_matrix()
        out = jones_matrix @ np.asarray(vector, dtype=complex)
        truth = float(FieldProfile(structure).polarization_resolved(polarization)["R_cross"])
        assert abs(out[cross]) ** 2 == pytest.approx(truth, rel=1e-9)

    def test_mueller_cross_channel_matches_the_fields(self):
        structure = self._stack()
        mueller = Mueller(structure)
        mueller.calculate_mueller_matrix()
        fields = FieldProfile(structure)
        for polarization, stokes in (("p", [1.0, 1.0, 0, 0]), ("s", [1.0, -1.0, 0, 0])):
            out = mueller.mueller_matrix @ np.asarray(stokes)
            converted = (out[0] - out[1]) / 2 if polarization == "p" else (out[0] + out[1]) / 2
            truth = float(fields.polarization_resolved(polarization)["R_cross"])
            assert converted == pytest.approx(truth, rel=1e-9)


class TestJonesMuellerBridge:
    def test_bridge_matches_mueller(self):
        structure = _converting()
        mueller = Mueller(structure)
        mueller.calculate_mueller_matrix()
        bridged = Jones(structure).to_mueller()
        assert np.allclose(bridged, mueller.mueller_matrix, atol=1e-12)

    def test_bridge_matches_across_incident_scenario(self):
        structure = Structure()
        structure.execute(
            {
                "ScenarioData": {"type": "Incident"},
                "Layers": [{"type": "Ambient Incident Layer", "permittivity": 12.5}, _CALCITE],
            }
        )
        mueller = Mueller(structure)
        mueller.calculate_mueller_matrix()
        bridged = Jones(structure).to_mueller()
        assert bridged.shape == mueller.mueller_matrix.shape
        assert np.allclose(bridged, mueller.mueller_matrix, atol=1e-10)


class TestOpticalComponents:
    @pytest.mark.parametrize("solver", [Jones, Mueller])
    def test_output_updates_after_changing_polarization(self, solver):
        optics = solver(Structure())
        optics.set_incident_polarization("linear", angle=0)
        optics.add_optical_component("linear_polarizer", 0)
        assert optics.get_stokes_parameters()["S0"] == pytest.approx(1.0)

        optics.set_incident_polarization("linear", angle=45)
        assert optics.get_stokes_parameters()["S0"] == pytest.approx(0.5)

    @pytest.mark.parametrize("solver", [Jones, Mueller])
    def test_output_updates_after_adding_component(self, solver):
        optics = solver(Structure())
        optics.set_incident_polarization("linear", angle=0)
        optics.add_optical_component("linear_polarizer", 0)
        assert optics.get_stokes_parameters()["S0"] == pytest.approx(1.0)

        optics.add_optical_component("linear_polarizer", 90)
        assert optics.get_stokes_parameters()["S0"] == pytest.approx(0.0, abs=1e-12)

    def test_crossed_polarizers_extinguish(self):
        # polarizer(0) then polarizer(90) -> zero transmission
        jones = Jones(_simple([_CALCITE]))
        jones.set_incident_polarization("linear", angle=0)
        jones.add_optical_component("linear_polarizer", 0)
        jones.add_optical_component("linear_polarizer", 90)
        assert float(jones.get_intensity()) == pytest.approx(0.0, abs=1e-12)

    def test_qwp_turns_linear45_into_circular(self):
        # 45 deg linear through a QWP at 0 deg -> circular (|S3| = S0, S1=S2=0)
        jones = Jones(_simple([_CALCITE]))
        jones.set_incident_polarization("linear", angle=45)
        jones.add_optical_component("quarter_wave_plate", 0)
        stokes = jones.get_stokes_parameters()
        assert abs(stokes["S3"]) == pytest.approx(stokes["S0"], abs=1e-9)
        assert stokes["S1"] == pytest.approx(0.0, abs=1e-9)
        assert stokes["S2"] == pytest.approx(0.0, abs=1e-9)

    def test_unknown_component_raises(self):
        with pytest.raises(ValueError):
            Jones(_simple([_CALCITE])).add_optical_component("bogus")

    def test_unknown_polarization_raises(self):
        with pytest.raises(ValueError):
            Jones(_simple([_CALCITE])).set_incident_polarization("diagonal")


class TestIncidentStates:
    def test_circular_handedness(self):
        jones = Jones(_simple([_CALCITE]))
        jones.set_incident_polarization("circular", handedness="right")
        # right-circular -> S3 = +S0 with this convention (matches Mueller)
        e_p, e_s = jones.incident_jones
        s3 = -2.0 * np.imag(e_p * np.conj(e_s))
        assert s3 == pytest.approx(1.0, abs=1e-12)


class TestEigenpolarizations:
    """Eigenpolarizations = states with no conversion; EP diagnostics."""

    def test_eigenpolarizations_undergo_no_conversion(self):
        structure = _converting()
        jones = Jones(structure)
        result = jones.eigenpolarizations()
        j = jones.calculate_jones_matrix()
        eigenvalues = result["eigenvalues"]
        vectors = result["eigenpolarizations"]
        for i in range(2):
            v = vectors[:, i]
            # J @ v == lambda * v  (output state == input state, no conversion)
            assert np.allclose(j @ v, eigenvalues[i] * v, atol=1e-10)

    def test_discriminant_matches_eigenvalue_split(self):
        # lambda+/- = tr/2 +/- sqrt(D)  ->  (lambda+ - lambda-)^2 / 4 == D
        result = Jones(_converting()).eigenpolarizations()
        lam0, lam1 = result["eigenvalues"]
        assert (lam0 - lam1) ** 2 / 4.0 == pytest.approx(complex(result["discriminant"]), abs=1e-10)

    def test_overlap_in_unit_interval(self):
        # non-orthogonality of the two eigenpolarizations is in [0, 1]
        overlap = float(Jones(_converting()).eigenpolarizations()["eigenvector_overlap"])
        assert 0.0 - 1e-12 <= overlap <= 1.0 + 1e-12

    def test_batched_shapes(self):
        structure = Structure()
        structure.execute(
            {
                "ScenarioData": {"type": "Incident"},
                "Layers": [{"type": "Ambient Incident Layer", "permittivity": 12.5}, _CALCITE],
            }
        )
        result = Jones(structure).eigenpolarizations()
        assert result["eigenvalues"].shape == (410, 360, 2)
        assert result["eigenpolarizations"].shape == (410, 360, 2, 2)
        assert result["discriminant"].shape == (410, 360)


class TestEllipsometry:
    def test_psi_delta_reconstruct_rho(self):
        structure = _converting()
        params = Jones(structure).ellipsometric_parameters()
        # tan(Psi) e^{i Delta} == r_pp / r_ss
        rho = np.tan(np.radians(params["Psi"])) * np.exp(1j * np.radians(params["Delta"]))
        assert complex(rho) == pytest.approx(
            complex(structure.r_pp) / complex(structure.r_ss), abs=1e-9
        )
        assert 0.0 <= float(params["Psi"]) <= 90.0
        assert -180.0 < float(params["Delta"]) <= 180.0

    def test_cross_terms_vanish_without_conversion(self):
        # optic axis in the plane of incidence (rotationZ=0) -> no p<->s conversion
        structure = _simple([_CALCITE])
        params = Jones(structure).ellipsometric_parameters()
        assert float(params["Psi_ps"]) == pytest.approx(0.0, abs=1e-6)
        assert float(params["Psi_sp"]) == pytest.approx(0.0, abs=1e-6)


class TestExceptionalPoints:
    def test_find_returns_maps_and_candidate(self):
        structure = Structure()
        structure.execute(
            {
                "ScenarioData": {"type": "Incident"},
                "Layers": [{"type": "Ambient Incident Layer", "permittivity": 12.5}, _CALCITE],
            }
        )
        result = Jones(structure).find_exceptional_points(overlap_threshold=0.99)
        assert result["overlap"].shape == structure.r_pp.shape
        assert result["near_ep"].dtype == bool
        # ep_index points at the global minimum of |discriminant|
        disc = np.abs(result["discriminant"])
        assert disc[result["ep_index"]] == pytest.approx(np.min(disc))


class TestBroadcastingCompose:
    """A kx-free ideal component composes with a swept sample by broadcasting."""

    def test_ideal_component_broadcasts_over_azimuthal_sweep(self):
        structure = Structure()
        structure.execute(
            {
                "ScenarioData": {"type": "Azimuthal", "incidentAngle": 40},
                "Layers": [{"type": "Ambient Incident Layer", "permittivity": 12.5}, _CALCITE],
            }
        )
        jones = Jones(structure)
        jones.set_incident_polarization("linear", angle=0)
        jones.add_optical_component("sample")  # [F, B, 2, 2] batched
        jones.add_optical_component("linear_polarizer", 90)  # [2, 2] broadcasts
        intensity = jones.get_intensity()
        assert intensity.shape == structure.r_pp.shape  # (410, 360)
        assert np.all(np.isfinite(intensity))


class TestComposeJones:
    """compose_jones: multiple elements in series with a kx/omega physics guard."""

    def test_crossed_ideal_polarizers_give_zero(self):
        helper = Jones(_simple([_CALCITE]))
        composed = compose_jones(helper.linear_polarizer(0), helper.linear_polarizer(90))
        assert np.allclose(composed, 0.0, atol=1e-12)

    def test_beam_order_and_structure_plus_component(self):
        # compose(structure, polarizer) == J_polarizer @ J_sample (last element left)
        structure = _converting()
        polarizer = Jones(structure).linear_polarizer(90)
        composed = compose_jones(structure, polarizer)
        expected = polarizer @ Jones(structure).calculate_jones_matrix()
        assert np.allclose(composed, expected)

    def test_two_structures_same_grid(self):
        # same scenario (angle/freq/prism) -> shared kx & omega -> composes
        a, b = _simple([_CALCITE]), _converting()
        composed = compose_jones(a, b)
        expected = Jones(b).calculate_jones_matrix() @ Jones(a).calculate_jones_matrix()
        assert np.allclose(composed, expected)

    def test_mismatched_kx_raises(self):
        a = _simple([_CALCITE], angle=30)
        b = _simple([_CALCITE], angle=55)  # different incident angle -> different kx
        with pytest.raises(ValueError, match="kx"):
            compose_jones(a, b)

    def test_ideal_broadcasts_over_swept_structure(self):
        structure = Structure()
        structure.execute(
            {
                "ScenarioData": {"type": "Azimuthal", "incidentAngle": 40},
                "Layers": [{"type": "Ambient Incident Layer", "permittivity": 12.5}, _CALCITE],
            }
        )
        polarizer = Jones(structure).linear_polarizer(90)
        composed = compose_jones(structure, polarizer)  # [F, B, 2, 2]
        assert composed.shape == structure.r_pp.shape + (2, 2)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            compose_jones()


class TestEigenpolarizationLabelling:
    """The two eigenpolarizations are labelled by polarization character."""

    @staticmethod
    def _dispersion_jones():
        payload = {
            "ScenarioData": {"type": "Dispersion", "frequency": 1460.0, "polar_points": 60},
            "Layers": [
                {"type": "Ambient Incident Layer", "permittivity": 25.0},
                {"type": "Isotropic Middle-Stack Layer", "thickness": 10.0, "permittivity": 1.0},
                {
                    "type": "Semi Infinite Anisotropic Layer",
                    "material": "Calcite",
                    "rotationY": 90,
                    "rotationZ": 0,
                },
            ],
        }
        structure = Structure()
        structure.execute(payload)
        return Jones(structure)

    @staticmethod
    def _seam_count(vectors, axis, margin=0.05):
        """Edges where swapping the two labels would track the eigenvectors better.

        A seam is where the labelling is locally wrong, so fewer is better. Some
        are unavoidable: encircling an exceptional point genuinely exchanges the
        two sheets, so no labelling is globally continuous.
        """
        moved = np.moveaxis(vectors, axis, 0)
        v0, v1 = moved[..., :, 0], moved[..., :, 1]
        overlap = lambda a, b: np.abs(np.sum(np.conj(a) * b, axis=-1))  # noqa: E731
        keep = overlap(v0[:-1], v0[1:]) + overlap(v1[:-1], v1[1:])
        swap = overlap(v0[:-1], v1[1:]) + overlap(v1[:-1], v0[1:])
        return int(((swap - keep) > margin).sum())

    def test_index_zero_is_the_p_like_state(self):
        data = self._dispersion_jones().eigenpolarizations()
        vectors = np.asarray(data["eigenpolarizations"])

        p_weight = np.abs(vectors[..., 0, :]) ** 2
        s_weight = np.abs(vectors[..., 1, :]) ** 2
        total = p_weight + s_weight
        fraction = np.divide(p_weight, total, out=np.zeros_like(p_weight), where=total > 0)

        assert np.all(fraction[..., 0] >= fraction[..., 1])

    def test_beats_magnitude_ordering_on_seams(self):
        """Ordering by |lambda| seams along every |l0| = |l1| contour."""
        jones = self._dispersion_jones()
        vectors = np.asarray(jones.eigenpolarizations()["eigenpolarizations"])

        raw = np.linalg.eig(jones.calculate_jones_matrix())
        by_magnitude = np.argsort(-np.abs(raw[0]), axis=-1)
        magnitude_vectors = np.take_along_axis(raw[1], by_magnitude[..., np.newaxis, :], axis=-1)

        ours = sum(self._seam_count(vectors, ax) for ax in (0, 1))
        theirs = sum(self._seam_count(magnitude_vectors, ax) for ax in (0, 1))

        assert ours * 10 < theirs, (
            f"p-character gave {ours} seams against {theirs} for |lambda| ordering; "
            "the gap should be an order of magnitude"
        )

    def test_labelling_is_deterministic(self):
        """Pointwise, so it cannot depend on scan order or neighbouring points."""
        first = np.asarray(self._dispersion_jones().eigenpolarizations()["eigenvalues"])
        second = np.asarray(self._dispersion_jones().eigenpolarizations()["eigenvalues"])
        assert np.array_equal(first, second)
