# MPGSA and EMPGSA experiments

## Mathematical models

The model numbers follow Section 7 of *Proximal methods for structured nonsmooth optimization over Riemannian submanifolds*. In all three models, $X\in\mathbb R^{n\times p}$, $\lVert X\rVert_1$ is the sum of the absolute entries of $X$, and $\lVert X\rVert_{(K)}$ is the sum of its $K$ largest absolute entries.

**Model (77).** $\ell_1$-regularized trace ratio

$$
\min_{X^\top X=I_p}
\left(\lambda\lVert X\rVert_1
-\frac{\mathrm{tr}(X^\top A_b X)}{\mathrm{tr}(X^\top A_w X)}\right).
$$

**Model (78).** Partial $\ell_1$-regularized trace ratio

$$
\min_{X^\top X=I_p}
\left(\lambda\bigl(\lVert X\rVert_1-\lVert X\rVert_{(K)}\bigr)
-\frac{\mathrm{tr}(X^\top A_b X)}{\mathrm{tr}(X^\top A_w X)}\right).
$$

**Model (79).** Partial $\ell_1$ regularization with a nonsmooth numerator

$$
\min_{X^\top X=I_p}
\left(\lambda\bigl(\lVert X\rVert_1-\lVert X\rVert_{(K)}\bigr)
-\frac{\lVert A_b^{1/2}X\rVert_1^2}{\mathrm{tr}(X^\top A_w X)}\right).
$$

## Experiment scripts

- [entrance__4_classification_Experiment4.m](entrance__4_classification_Experiment4.m) runs the four-class classification tests for models (77) and (78) in Experiment 1 (Table 1).
- [entrance_compare_Experiment2.m](entrance_compare_Experiment2.m) runs Experiment 2 (Table 2), which uses constructed instances of model (78) with $p=1$.
- [entrance_nonsmooth_f_Experiment3.m](entrance_nonsmooth_f_Experiment3.m) runs the four-class classification test for model (79) in Experiment 1 (Table 1).

The scripts for models (77) and (78) and for model (79) use identical training data, test data, and initial points in each corresponding trial.

## Requirements and execution

Run the experiment scripts from the repository root in MATLAB. The classification experiments use `mvnrnd` from Statistics and Machine Learning Toolbox. The constructed-instance experiment uses `quadprog` from Optimization Toolbox. The relevant Manopt, OptM, and LIBSVM sources are included in the repository.

The included LIBSVM MEX binaries have the Windows `.mexw64` extension. On another platform, build the MATLAB interface by following [LIBSVM's MATLAB instructions](libsvm-3.33/matlab/README), and check that `which svmtrain` and `which svmpredict` resolve to LIBSVM. The experiment scripts add the required library directories.

For example, from the repository root:

```matlab
entrance_compare_Experiment2
% Or:
entrance__4_classification_Experiment4
entrance_nonsmooth_f_Experiment3
```

The two smooth experiment scripts use `eta = 1e-8`, and the nonsmooth experiment script uses `eta = 1e-7`.

## Results

MPGSA and EMPGSA return the last accepted iterate, its objective value, and the objective history. `flag_succ` indicates whether the solver met its stopping criterion. On failure, `stop_reason` explains why the run stopped. Sparsity counts entries with magnitude at most `1e-5` without changing the returned matrix.

Experiment summaries report convergence counts and average results over successful runs for all compared solvers. The classification scripts also report the number of valid SVM results used for accuracy.

## Citation

If you use this code in academic work, please cite the accompanying paper.

> Qia Li, Na Zhang, Junyu Feng, and Hanwei Yan. *Proximal methods for structured nonsmooth optimization over Riemannian submanifolds*. arXiv preprint [arXiv:2411.15776](https://arxiv.org/abs/2411.15776).

## Acknowledgments

The semismooth Newton (SSN) implementation in [SSN_subproblem](SSN_subproblem) and [misc/proximal_l1.m](misc/proximal_l1.m) are adapted from [ManPG](https://github.com/chenshixiang/ManPG), accompanying the work of Shixiang Chen, Shiqian Ma, Anthony Man-Cho So, and Tong Zhang. We thank the authors for making their code available.

The ALMSN comparison solver in [algorithm/normal/ALMSN.m](algorithm/normal/ALMSN.m) is adapted from the [ALMSSN implementation by Zhou et al.](https://github.com/miskcoo/almssn) for the sparse trace-ratio problem. The implementation accompanies their [Mathematical Programming paper](https://doi.org/10.1007/s10107-022-01898-1).

The repository also uses QETLAB's `kpNorm` by Nathaniel Johnston, triangular-indexing utilities by Bruno Luong, and the bundled Manopt, OptM, and LIBSVM packages. Their source attributions and license locations are recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

The original MPGSA and EMPGSA code is available under the [MIT License](LICENSE). The adapted ALMSN solver is distributed under the [GNU General Public License, version 3](licenses/ALMSN_LICENSE.txt). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the licenses of the bundled dependencies.
