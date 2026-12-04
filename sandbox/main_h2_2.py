import autoray
import numpy as np
import quimb.tensor as qtn
from config import RPEConfig
from estimation import run_rmpe_lcu
from lcu import LCU
from pyscf_driver import PySCFDriver, get_interaction_operator, get_quimb_hamiltonian

from qpe_toolbox.hamiltonian import Hamiltonian

# ---------------------------------------------------------------------------
# Number operators
# ---------------------------------------------------------------------------
def get_orbital_number_operator(i, n_qubits):
    """Single-orbital number operator n_i."""
    terms = [
        (-0.5, "z", [i]),
        (0.5, "I" * n_qubits, list(range(n_qubits))),
    ]
    return Hamiltonian(terms, n_qubits)


def get_number_operator(n_qubits):
    """Total particle-number operator N = sum_i a_i^† a_i in quimb format."""
    terms = [(-0.5, "z", [i]) for i in range(n_qubits)]
    terms.append((n_qubits / 2.0, "I" * n_qubits, list(range(n_qubits))))
    return Hamiltonian(terms, n_qubits)


def get_number_operator_squared(n_qubits):
    """
    Total particle-number-squared operator N^2 = (sum_i a_i^† a_i)^2
    in quimb Hamiltonian format, using the same JW convention as
    get_quimb_hamiltonian (Z strings, e_const stored separately).
    """
    terms = []

    # - (n_qubits / 2) * sum_i Z_i
    for i in range(n_qubits):
        terms.append((-0.5 * n_qubits, "z", [i]))

    # + (1/2) * sum_{i<j} Z_i Z_j
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            terms.append((0.5, "zz", [i, j]))

    terms.append(
        (n_qubits * (n_qubits + 1) / 4.0, "I" * n_qubits, list(range(n_qubits)))
    )
    return Hamiltonian(terms, n_qubits)


def get_number_minus_target_squared_terms(n_qubits, n_target):
    """
    Terms for (N - n_target)^2 in quimb SparseOperatorBuilder format:
        (coeff, pauli_string, qubit_indices)
    with the scalar piece carried by an explicit identity term.
    """
    terms = []

    # Linear: (n - n_q/2) * sum_i Z_i
    c1 = n_target - 0.5 * n_qubits
    if abs(c1) > 1e-15:
        for i in range(n_qubits):
            terms.append((c1, "z", [i]))

    # Two-body: (1/2) * sum_{i<j} Z_i Z_j
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            terms.append((0.5, "zz", [i, j]))

    # Constant
    c0 = n_qubits * (n_qubits + 1) / 4.0 - n_target * n_qubits + n_target**2
    terms.append((c0, "I" * n_qubits, list(range(n_qubits))))
    return Hamiltonian(terms, n_qubits)


# ---------------------------------------------------------------------------
# Problem construction and DMRG
# ---------------------------------------------------------------------------
def expectation(mps, mpo):
    """
    Real expectation value <mps| mpo |mps>.
    """
    bra = mps.H
    mps.align_(mpo, bra)
    return autoray.do("real", (bra & mpo & mps).contract(all))


def build_problem(geometry, basis):
    driver = PySCFDriver(geometry, basis, charge=0, multiplicity=1, verbose=1)
    #driver.apply_symmetry_shift(method="L-BFGS-B", tol=1e-10)
    molecule = driver.get_molecular_data()
    op = get_interaction_operator(
        molecule, n_active_electrons=None, n_active_orbitals=None
    )
    n_qubits = molecule.n_qubits
    H = get_quimb_hamiltonian(op, n_qubits, cutoff=1e-6)
    return n_qubits, H


def solve_dmrg(mpo, **kw):
    dmrg = qtn.DMRG2(mpo)
    dmrg.solve(**kw)
    return dmrg.state


def prepare_initial_state(psi_gs, psi_es, n_qubits, noise):
    """( |gs> + |es> ) / sqrt(2) + small random perturbation, normalised."""
    psi = (psi_gs + psi_es) / np.sqrt(2)
    psi = psi + noise * qtn.MPS_rand_state(n_qubits, 1)
    return psi / psi.norm()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    geometry = [("H", (0, 0, 0)), ("H", (0, 0, 0.7414))]
    basis = "sto-3g"
    n_target = 2
    penalty = 10.0
    noise = 0.1
    k_state = 2
    dmrg_kw = {"max_sweeps": 16, "tol": 1e-8, "bond_dims": 100, "verbosity": 0}

    n_qubits, mat_H = build_problem(geometry, basis)
    mpo_H = mat_H.to_mpo()
    mpo_N = get_number_operator(n_qubits).to_mpo()
    mpo_pen = (
        mpo_H
        + penalty * get_number_minus_target_squared_terms(n_qubits, n_target).to_mpo()
    )

    e_const = np.real(mat_H.e_const)

    # --- Ground state in the N = N_TARGET sector ---------------------------
    psi_gs = solve_dmrg(mpo_pen, **dmrg_kw)
    e0 = expectation(psi_gs, mpo_H)
    print(f"DMRG0 energy = {e0:.12f} (with nuclear repulsion {e0 + e_const:.12f})")
    print(f"<N> = {expectation(psi_gs, mpo_N):.6f}\n")

    # --- First excited state: orthogonalise against the ground state ------
    mpo_gs = psi_gs.partial_trace_to_mpo(keep=list(range(n_qubits)))
    psi_es = solve_dmrg(mpo_pen + penalty * mpo_gs, **dmrg_kw)
    e1 = expectation(psi_es, mpo_H)
    print(f"DMRG1 energy = {e1:.12f} (with nuclear repulsion {e1 + e_const:.12f})")
    print(f"<N> = {expectation(psi_es, mpo_N):.6f}\n")

    # --- LCU ---
    lcu = LCU.from_hamiltonian(mat_H)
    print(
        f"norm1 = {lcu.norm1}, nbit_aux = {lcu.nbit_aux}, "
        f"nbit_sys = {lcu.nbit_sys}, n_term = {lcu.n_term}"
    )

    # --- RPE on prepared state ---
    psi_0 = prepare_initial_state(psi_gs, psi_es, n_qubits, noise)
    print("Overlap <GS|psi_0> =", (psi_gs.H & psi_0).contract())

    rpe_config = RPEConfig(n_repetitions=5, n_shots=0, verbosity=1)
    theta_rpe = run_rmpe_lcu(lcu, rpe_config, psi_0, k_state=k_state)
    energy_rpe = np.sort(lcu.norm1 * np.cos(theta_rpe), axis=1)
    print(energy_rpe)

if __name__ == "__main__":
    main()
