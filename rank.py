import numpy as np
import sympy as sp


def analyze_linear_system(A_list, b_list):
    """
    Determines the augmented matrix, ranks of coefficient and augmented matrices,
    consistency, nature of solution, and engineering interpretation for a system of linear equations.
    """
    # Convert input lists to NumPy arrays
    A = np.array(A_list, dtype=float)
    b = np.array(b_list, dtype=float).reshape(-1, 1)

    # a) Form the Augmented Matrix [A | b]
    aug = np.hstack((A, b))
    print("a) Augmented Matrix [A | b]:")
    print(aug)

    # Compute Row Reduced Echelon Form (RREF) using SymPy for exact verification
    rref_matrix, _ = sp.Matrix(aug).rref()
    print("\nRow Reduced Echelon Form (RREF):")
    sp.pprint(rref_matrix)

    # b) Calculate Rank of Coefficient Matrix (A) and Augmented Matrix ([A | b])
    rank_A = np.linalg.matrix_rank(A)
    rank_aug = np.linalg.matrix_rank(aug)
    num_vars = A.shape[1]

    print(f"\nb) Rank of Coefficient Matrix A: {rank_A}")
    print(f"   Rank of Augmented Matrix [A | b]: {rank_aug}")

    # c) Determine System Consistency and Nature of Solution (Rouché–Capelli Theorem)
    print("\nc) System Consistency & Solution Nature:")
    if rank_A != rank_aug:
        print("   Result: INCONSISTENT SYSTEM -> NO SOLUTION.")
        print("\nd) Engineering Interpretation:")
        print("   The measured production conditions contradict each other (Eq1 + Eq2 = 18 != 17).")
        print("   This indicates sensor calibration drift, recording error, or incompatible process constraints.")
    elif rank_A == num_vars:
        sol = np.linalg.solve(A, b)
        print("   Result: CONSISTENT SYSTEM -> UNIQUE SOLUTION.")
        print(f"   Values: x = {sol[0][0]:.2f}, y = {sol[1][0]:.2f}, z = {sol[2][0]:.2f}")
        print("\nd) Engineering Interpretation:")
        print("   All production parameters are uniquely determined and consistent.")
    else:
        print("   Result: CONSISTENT SYSTEM -> INFINITELY MANY SOLUTIONS.")
        print("\nd) Engineering Interpretation:")
        print("   The recorded conditions are linearly dependent (redundant parameters).")


if __name__ == "__main__":
    # Given system of linear equations:
    # x + y + z = 7
    # 2x + 3y + z = 11
    # 3x + 4y + 2z = 17
    coeff_matrix = [
        [1, 1, 1],
        [2, 3, 1],
        [3, 4, 2]
    ]
    constants = [7, 11, 17]

    analyze_linear_system(coeff_matrix, constants)